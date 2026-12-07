"""The per-object morphometry, from ~1,700 workbooks into three tables.

Both sites ship the SAME artifact: one Excel workbook per structure per slide,
five sheets wide. Measured on 2026-08-12, uf and iu agree on every sheet name
and every column name -- Distance Transform 28, Color 19, Texture 13,
Morphological 16, Bounding Boxes 5, each carrying `compartment_ids` as its key.
So there is one reader here and no per-site schema, and the feature vocabulary
is whatever `data.pathology.sheets` names rather than whatever two schemas
happen to have in common.

    objects.csv.gz  one row per segmented object, both sites, all four kept
                    sheets joined side by side, plus the keys.
    slides.csv      one row per slide: per structure, the count and the
                    distribution of each column.
    patients.csv    the same, per patient. What a model actually reads.

**A sheet is a feature family, and the arm is a choice of families.** Dropping
each sheet's key leaves 27 + 15 + 18 + 12 = 72 features. Distance Transform and
Morphological alone are 42. Column names are `<structure>__<sheet>__<column>__
<stat>`, so an arm selects families by prefix rather than by carrying a list of
column names that can drift out of step with the table.

Bounding boxes are never read. They are where an object sits on the slide, not
a measurement of it.

**Two things this file exists to prevent, both of which already happened.**

`pd.read_excel(p)` with no `sheet_name` returns the FIRST sheet and says
nothing. Every table this module wrote before 2026-08-12 was sheet 1 alone --
27 of 42 features, the entire Morphological sheet missing -- and three
documents restated its width as a fact about the data. The sheets are named
explicitly and a missing one is an error.

Structure is declared by (tree, filename) and never inferred. In the uf
delivery all 237 files under `sclerotic_gloms/` are named
`arteriesarterioles_Features.xlsx` and hold the arteries result, identical cell
for cell to `arteries_arterioles/` on 25 of 25 slides. Keying on the filename
would have loaded arteries twice; keying on the tree would have loaded arteries
as sclerotic glomeruli. An undeclared (tree, filename) pair aborts.

Aggregation pools objects and then computes, rather than averaging per-slide
statistics up to the patient. Those differ, and the second one is wrong: a
slide with 3 glomeruli and a slide with 40 are not equal evidence. Pooling
first means the count-weighting is not something anyone has to remember.

Per structure it writes `n` and, for each column, mean / sd / p10 / p50 / p90.
The quantiles are there because sclerosis is a tail phenomenon -- a mean over
15 glomeruli dilutes exactly the few that carry the signal.

The two sites do not join the same way, and that is a fact about the data:

  uf   exact. The slide directory is named for the manifest's `tiff_path`
       basename, so every slide resolves to a scan_id, ckd_n and patient.
  iu   patient level only. What resolves is the leading `IU<number>`, to a
       clapp id and from there to a patient, so iu features cannot be aligned
       to an iu embedding slide-by-slide.

That asymmetry is why `patients.csv` is the model-ready table: it is the level
both sites can honestly reach.
"""

import argparse
import csv
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from spie.config import BASE, ROOT, data_root

MAPPING = ROOT / "data" / "iu_pathology_slides.csv"
BAD_OBJECTS = ROOT / "data" / "pathology_excluded_objects.csv"

# The extractor divides by a compartment's area. When that area is zero the
# result overflows float32 rather than raising, so a bad cell is either inf or
# sitting exactly at the float32 ceiling. Both are poison: one such object
# destroys the mean of every slide and patient it lands in.
F32_MAX = float(np.finfo(np.float32).max)

KEYS = ["site", "slide", "structure", "clapp_id", "patient_deiden_id",
        "scan_id", "ckd_n"]
STATS = ["mean", "sd", "p10", "p50", "p90"]

PATH = BASE.data.pathology
SHEETS = dict(PATH.sheets)          # short name -> sheet name in the workbook
SHEET_KEY = PATH.key                # the column every sheet carries
WIDTHS = dict(PATH.features)        # short name -> how many features it holds

# Every sheet was exported with `to_excel` and its index left on, so each one
# opens with a nameless column of 0, 1, 2, ... pandas calls `Unnamed: 0`. It is
# a row number, not a measurement.
UNNAMED = re.compile(r"^Unnamed: \d+$")


class Abort(SystemExit):
    def __init__(self, msg):
        super().__init__(f"REFUSING TO WRITE: {msg}")


def clapp_of(name):
    """`IU001;S7;CLR_000000.svs` -> `IU001`. Zero-padding is not consistent
    between the two trees, so both sides normalise through int()."""
    m = re.match(r"IU\s*0*(\d+)", name)
    return f"IU{int(m.group(1)):02d}" if m else None


def manifests(root):
    """site -> rows of the slide manifest."""
    out = {}
    for site in ("uf", "iu"):
        with (root / BASE.data.sources[site].manifest).open() as f:
            out[site] = list(csv.DictReader(f))
    return out


def declared_mapping():
    """slide dir -> clapp id, for iu slides the naming rule cannot resolve."""
    if not MAPPING.exists():
        return {}
    with MAPPING.open() as f:
        return {r["slide"]: r["clapp_id"] for r in csv.DictReader(f)}


def read_workbook(path):
    """The kept sheets of one workbook, joined side by side, one row per object.

    Sheets are named explicitly -- `sheet_name` defaulting to 0 is the bug this
    module was built on -- and every one of them is required. Each sheet
    carries `compartment_ids`, and the sheets are aligned ON that column rather
    than on row order: the ordering is almost certainly stable, but "almost
    certainly" is not a thing to put under a feature matrix, and the check is
    free.
    """
    try:
        book = pd.read_excel(path, sheet_name=list(SHEETS.values()))
    except ValueError as e:                       # a named sheet is absent
        raise Abort(f"{path.name} in {path.parent.name}: {e}. Every sheet in "
                    f"data.pathology.sheets is required; a workbook missing "
                    f"one is a different export and must not be pooled with "
                    f"the rest.")

    frames, ids = [], None
    for short, name in SHEETS.items():
        d = book[name]
        if SHEET_KEY not in d.columns:
            raise Abort(f"sheet {name!r} of {path} has no {SHEET_KEY!r} "
                        f"column, so its rows cannot be aligned to the others")
        here = d[SHEET_KEY].tolist()
        if ids is None:
            ids = here
        elif here != ids:
            raise Abort(f"sheet {name!r} of {path} lists different objects "
                        f"than the first sheet does. The sheets of one "
                        f"workbook must describe the same objects in the same "
                        f"order or a row is a chimera of two of them.")
        d = d.drop(columns=[SHEET_KEY])
        d = d.drop(columns=[c for c in d.columns if UNNAMED.match(str(c))])
        if len(d.columns) != WIDTHS[short]:
            raise Abort(
                f"sheet {name!r} of {path} holds {len(d.columns)} features and "
                f"data.pathology.features says {WIDTHS[short]}: "
                f"{sorted(d.columns)}. The arm widths the table reports (42, "
                f"72) are sums of those counts, so a workbook of a different "
                f"width is a different extractor vintage and must not be "
                f"pooled with the rest.")
        frames.append(d.rename(columns={c: f"{short}__{c}" for c in d.columns}))
    out = pd.concat(frames, axis=1)
    out[SHEET_KEY] = ids
    return out


def slide_dirs(root, tree, depth):
    """The slide directories under one structure tree.

    `depth` is declared per site rather than discovered, because a glob that
    finds nothing and a glob one level off both return an empty list, and only
    one of those should be survivable.
    """
    base = root / tree
    if not base.exists():
        raise Abort(f"no structure tree at {base}")
    return sorted(p for p in base.glob("/".join(["*"] * depth)) if p.is_dir())


def read_site(site, man, declared):
    """Every declared workbook for one site, as frames carrying their keys."""
    cfg = PATH[site]
    root = Path(cfg.root)
    if not root.exists():
        raise Abort(f"no {site} delivery at {root}")

    if site == "uf":
        lookup = {}
        for r in man:
            lookup.setdefault(Path(r["tiff_path"]).name, r)
        resolve = lambda name: lookup.get(name)
    else:
        lookup = {}
        for r in man:
            lookup.setdefault(r["clapp_id"], r)
        resolve = lambda name: lookup.get(declared.get(name, clapp_of(name)))

    # A filename can be declared as READ (trees) or as deliberately SKIPPED
    # (ignored). Both are declarations; what is forbidden is a file nobody has
    # said anything about. Silence and "we looked at it and decided against it"
    # are not the same state, and only one of them should survive a re-delivery.
    skip = {tree: set(names) for tree, names in dict(cfg.get("ignored", {})).items()}

    frames, unresolved, undeclared = [], [], set()
    for tree, files in cfg.trees.items():
        want = dict(files)
        for d in slide_dirs(root, tree, cfg.depth):
            books = sorted(p for p in d.glob("*.xlsx"))
            for p in books:
                if p.name in skip.get(tree, ()):
                    continue
                if p.name not in want:
                    undeclared.add(f"{tree}/{p.name}")
                    continue
                r = resolve(d.name)
                if r is None:
                    unresolved.append(f"{tree}/{d.name}")
                    continue
                f = read_workbook(p)
                f["site"] = site
                f["slide"] = d.name
                f["structure"] = want[p.name]
                f["scan_id"] = r["scan_id"] if site == "uf" else ""
                f["ckd_n"] = r["ckd_n"]
                f["clapp_id"] = r["clapp_id"]
                f["patient_deiden_id"] = r["patient_deiden_id"]
                frames.append(f)

    if undeclared:
        raise Abort(
            f"{len(undeclared)} (tree, filename) pairs at {site} are not in "
            f"data.pathology.{site}.trees: {sorted(undeclared)[:5]}. Declare "
            f"each one or the file is silently dropped -- and in this delivery "
            f"a filename is not evidence of what a file contains.")
    if site == "iu" and unresolved:
        print(f"iu: {len(unresolved)} slide directories resolve to no cohort "
              f"patient and are skipped, e.g. {unresolved[:3]}")
    elif unresolved:
        raise Abort(
            f"{len(unresolved)} uf slide directories match no manifest "
            f"tiff_path: {unresolved[:5]}. The uf join is meant to be exact; a "
            f"near-match is not good enough.")
    return frames


def drop_unusable(objects, cols):
    """Remove objects with a non-finite or float32-saturated cell.

    Declared per (site, slide, structure) in `pathology_excluded_objects.csv`
    as a count, not a row index -- indices move when the extractor re-runs, and
    a stale index silently excludes the wrong glomerulus. A count that does not
    match is a hard stop: either the upstream data changed or the declaration
    is wrong, and neither should be resolved by averaging.
    """
    v = objects[cols].to_numpy(float)
    bad = ~np.isfinite(v) | (np.abs(v) >= F32_MAX)
    rows = bad.any(axis=1)
    found = (objects[rows].groupby(["site", "slide", "structure"]).size()
             .rename("n").reset_index())

    declared = pd.DataFrame(columns=["site", "slide", "structure", "n"])
    if BAD_OBJECTS.exists():
        with BAD_OBJECTS.open() as f:
            d = [dict(site=r["site"], slide=r["slide"],
                      structure=r["structure"], n=int(r["n_objects"]))
                 for r in csv.DictReader(f)]
        declared = pd.DataFrame(d, columns=["site", "slide", "structure", "n"])

    merged = found.merge(declared, on=["site", "slide", "structure"],
                         how="outer", suffixes=("_found", "_declared")).fillna(0)
    off = merged[merged.n_found != merged.n_declared]
    if len(off):
        raise Abort(
            "unusable objects do not match "
            f"{BAD_OBJECTS.name}:\n" +
            off.to_string(index=False) +
            "\n\nA cell that is inf or at the float32 ceiling is a divide-by-zero "
            "upstream, not a measurement. Look at it, then declare it with a "
            "reason -- do not let it into a mean.")
    if rows.any():
        print(f"dropped {int(rows.sum())} declared unusable objects "
              f"across {found.slide.nunique()} slides")
    return objects[~rows].reset_index(drop=True)


def aggregate(objects, by, cols):
    """Count plus the distribution of every column, per structure, per group.

    Pools the objects in the group and then computes -- never averages a
    per-slide statistic upward.
    """
    out = []
    for keys, g in objects.groupby(by, sort=True):
        row = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        for structure, s in g.groupby("structure"):
            v = s[cols].astype(float)
            row[f"{structure}__n"] = len(s)
            if not len(s):
                continue
            q = v.quantile([0.1, 0.5, 0.9])
            for c in cols:
                row[f"{structure}__{c}__mean"] = v[c].mean()
                row[f"{structure}__{c}__sd"] = v[c].std()
                row[f"{structure}__{c}__p10"] = q.loc[0.1, c]
                row[f"{structure}__{c}__p50"] = q.loc[0.5, c]
                row[f"{structure}__{c}__p90"] = q.loc[0.9, c]
        out.append(row)
    d = pd.DataFrame(out)
    for structure in sorted(set(objects.structure)):
        d[f"{structure}__n"] = d.get(f"{structure}__n", 0).fillna(0).astype(int)
    return d


def convert(root, out):
    man = manifests(root)
    declared = declared_mapping()
    frames = (read_site("uf", man["uf"], declared)
              + read_site("iu", man["iu"], declared))
    if not frames:
        raise Abort("no pathology workbooks found")

    # The vocabulary is the sheets, and it is checked rather than intersected:
    # every workbook is the same five sheets, so every frame is the same width,
    # and a frame that is not is a delivery that changed under us.
    cols = [c for c in frames[0].columns if "__" in c]
    for f in frames:
        wrong = set(cols) ^ {c for c in f.columns if "__" in c}
        if wrong:
            raise Abort(f"a workbook for {f.slide.iloc[0]} has a different "
                        f"column set: {sorted(wrong)[:5]}")
    print(f"{len(cols)} features per object, from {len(SHEETS)} sheets")

    objects = drop_unusable(pd.concat([f[KEYS + cols] for f in frames],
                                      ignore_index=True), cols)
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "objects.csv.gz", "wt", newline="") as f:
        objects.to_csv(f, index=False)

    slides = aggregate(objects, ["site", "slide", "clapp_id",
                                 "patient_deiden_id", "ckd_n"], cols)
    patients = aggregate(objects, ["site", "patient_deiden_id"], cols)
    slides.to_csv(out / "slides.csv", index=False)
    patients.to_csv(out / "patients.csv", index=False)

    for site in ("uf", "iu"):
        o = objects[objects.site == site]
        cohort = {r["patient_deiden_id"] for r in man[site]}
        have = set(o.patient_deiden_id)
        print(f"{site}: {len(o):>7} objects, {o.slide.nunique():>4} slides, "
              f"{len(have):>4}/{len(cohort)} cohort patients covered")
    for structure, g in objects.groupby("structure"):
        print(f"  {structure:<34} {len(g):>7} objects, "
              f"{g.patient_deiden_id.nunique():>4} patients")
    print(f"\nobjects.csv.gz  {len(objects)} rows")
    print(f"slides.csv      {len(slides)} rows x {slides.shape[1]} cols")
    print(f"patients.csv    {len(patients)} rows x {patients.shape[1]} cols")
    print(f"written to      {out}")
    return objects, slides, patients


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    root = a.data_root or data_root()
    out = a.out or root / PATH.records
    if not root.exists():
        raise Abort(f"no data root at {root}")
    convert(root, out)


if __name__ == "__main__":
    sys.exit(main())
