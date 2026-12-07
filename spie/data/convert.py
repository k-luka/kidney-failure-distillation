"""The GigaPath `.pt` files, once, into the two blocks a run actually reads.

The extraction runs left the embeddings in a shape that suits the extractor,
not the reader: one small file per scan for uf slides, one large file per scan
for uf tiles, and one file per scan holding both for iu. Reading a split that
way is 753 `torch.load` calls, which `dataloader.py` already calls the slow
part of a run, and on the iu side every 3 KB slide vector drags ~3 MB of tiles
behind it.

So this writes two things, split by size class rather than by site:

  slides.npy   (n, 768) float32 -- the whole corpus, both sites, ~2.3 MB. Small
               enough that a run loads it once and never thinks about it again.
  tiles/       ArrayRecord, one record per scan, ~2.2 GB. Random access per
               scan is what grain and ArrayRecord are for, and it is only paid
               for by an arm that asks for tiles.

`slides.csv` is row-aligned with `slides.npy`; `tiles_index.csv` maps a scan to
its record number. Both carry `scan_id`, which is the join key everywhere.

The `.pt` files are left alone -- they are extraction output, and this is a
one-way derivation from them. Re-running is how you pick up a new extraction.

A scan that failed extraction gets no record: no zero row, no NaN row. The
exclusions are declared in `data/excluded_scans.csv` and reconciled here, so a
gap is a listed fact rather than something a later stage discovers: a scan
that failed extraction is absent, never zero-filled.
"""

import argparse
import csv
import io
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from spie.config import BASE, ROOT, data_root

EXCLUSIONS = ROOT / "data" / "excluded_scans.csv"
ALIASES = ROOT / "data" / "scan_aliases.csv"

# every column both site manifests share, so one table describes both
COMMON = ["scan_id", "clapp_id", "ckd_n", "patient_deiden_id",
          "encounter_deiden_id", "biopsy_date", "biopsy_date_count",
          "date_ambiguous", "physical_scan_count_for_ckd"]
# iu-only columns, empty for uf rows -- except `stain`, which is filled for
# every row by stain_of() below.
EXTRA = ["cohort", "stain", "stain_source", "source_format"]
STAINS = ("PAS", "HE", "UNKNOWN")
# Stain tokens as they actually appear in iu slide filenames. `H_E` and an `HE`
# in the middle of a name are both here because both occur and the upstream
# labeller missed them -- see stain_of.
NAME_TOKENS = ((("pas",), "PAS"), (("h_e", "h&e", "he", "hande"), "HE"))
OUT_COLS = ["row", "site", *COMMON, *EXTRA, "n_tiles", "tile_record"]


def stain_from_name(scan_id):
    """A stain token in the slide's own filename, or None.

    Harrison asked on 2026-08-09 whether the 52 unlabelled iu slides could just
    be classified by looking at them. Looking at their NAMES first turned out
    to answer part of it: four of the 52 say what they are.

        IU_0001__DN__IU01_slide_1_HE_left_side_center_up_...__UNKNOWN__...
        IU_0002__DN__IU02_H_E__UNKNOWN__...
        IU_0002__DN__IU02_H_E_2__UNKNOWN__...
        IU_0002__DN__IU02_H_E_3__UNKNOWN__...

    The upstream labeller (`stain_inferred.csv`, built outside this repo) reads
    a stain from the filename and predicts one otherwise. It missed these: it
    does not know the `H_E` spelling, and does not find `HE` in the middle of a
    long name. So they arrived as UNKNOWN despite being labelled by whoever
    scanned them.

    Splitting on separators rather than substring-matching is deliberate. `he`
    appears inside ordinary words, and a naive `"he" in name` would relabel
    slides on the strength of a coincidence.
    """
    parts = re.split(r"[^a-z0-9&]+", scan_id.lower())
    for tokens, stain in NAME_TOKENS:
        if any(p in tokens for p in parts):
            return stain
    # `H_E` splits into `h` and `e`; catch that pairing explicitly.
    for a, b in zip(parts, parts[1:]):
        if a == "h" and b == "e":
            return "HE"
    return None


def stain_of(site, row):
    """The slide's stain, never empty.

    Decided 2026-08-09 by Kirill: BOTH stains are kept, and the requirement is
    only that they can be told apart. That makes an empty cell the one thing
    this column must not contain -- a filter written against it would silently
    keep or drop the whole uf delivery depending on which way the author
    guessed.

    uf carries no per-slide stain because the uf delivery is PAS throughout, so
    there was never one to record. That is a fact about the delivery, written
    down rather than inferred from the files -- no uf filename carries a stain
    token either. So uf is filled in as PAS here rather than left blank
    meaning-PAS.

    iu is mixed and labels its own slides. An iu slide with no label is
    UNKNOWN, which is a third value and deliberately not folded into HE: the
    unlabelled block sits in a tree that is 97.5% HE where it is labelled, but
    "probably HE" and "HE" are different claims and only one of them is ours.
    """
    if site == "uf":
        return "PAS"
    value = (row.get("stain") or "").strip().upper()
    if value in ("PAS", "HE"):
        return value
    return stain_from_name(row.get("scan_id", "")) or "UNKNOWN"


def stain_source_of(site, row):
    """Where that stain came from, so no claim in the column is unattributed.

    uf-delivery   the delivery is PAS throughout, not per-slide
    filename      the scanner named it and the upstream labeller read it
    inferred      the upstream stain classifier predicted it
    upstream      the iu manifest gave a stain but did not say which of those
                  two it was -- NOT collapsed into "filename", because the
                  measured model-vs-filename disagreement is 8% and a guessed
                  provenance would hide exactly the rows worth re-checking
    slide-name    OUR fallback: a token in the filename the upstream missed
    none          nothing said, and the value is UNKNOWN
    """
    if site == "uf":
        return "uf-delivery"
    if (row.get("stain") or "").strip().upper() in ("PAS", "HE"):
        return row.get("stain_source") or "upstream"
    return "slide-name" if stain_from_name(row.get("scan_id", "")) else "none"


class Abort(SystemExit):
    """A reconciliation failure. Nothing is written after one of these."""

    def __init__(self, msg):
        super().__init__(f"REFUSING TO WRITE: {msg}")


def declared_exclusions():
    """site -> {scan_id: reason}, from the checked-in exclusions file."""
    if not EXCLUSIONS.exists():
        raise Abort(f"no exclusions file at {EXCLUSIONS}. An empty one is fine, "
                    f"a missing one is ambiguous.")
    out = {}
    with EXCLUSIONS.open() as f:
        for r in csv.DictReader(f):
            out.setdefault(r["site"], {})[r["scan_id"]] = r["reason"]
    return out


def declared_aliases():
    """(site, side, scan_id) -> file stem, for scans whose file is named oddly.

    Four uf scans have their slide file under an older name: the source tiff was
    moved into a `Poor_Quality_Scans` subfolder between the slide run and the
    tile run, and each run named the scan after wherever it read the image. The
    manifest name wins because it is the one whose tiff still exists. Without
    this, a join by scan_id drops those four silently.
    """
    if not ALIASES.exists():
        return {}
    with ALIASES.open() as f:
        return {(r["site"], r["side"], r["scan_id"]): r["file_stem"]
                for r in csv.DictReader(f)}


def manifest_rows(root, site):
    """The manifest for one site, as a list of dicts."""
    p = root / BASE.data.sources[site].manifest
    if not p.exists():
        raise Abort(f"no manifest for {site} at {p}")
    with p.open() as f:
        return list(csv.DictReader(f))


def read_scan(root, site, scan_id, aliases):
    """(slide, tiles, coords) for one scan, or None when its file is absent.

    uf keeps slides and tiles in two files, iu in one. The config names both
    directories per site -- equal for iu -- so this reads either the same way.
    """
    import torch  # only this module and the dataloader touch the .pt files

    src = BASE.data.sources[site]
    stem = lambda side: aliases.get((site, side, scan_id), scan_id)
    sp = root / src.slides / f"{stem('slides')}.pt"
    tp = root / src.tiles / f"{stem('tiles')}.pt"
    if not sp.exists():
        return None

    slide_d = torch.load(sp, map_location="cpu", weights_only=False)
    slide = np.asarray(slide_d["slide_embedding"], dtype=np.float32)

    d = slide_d
    if tp != sp:
        if not tp.exists():
            raise Abort(f"{site}/{scan_id} has a slide vector but no tile file "
                        f"at {tp}. A half-present scan is not an exclusion.")
        d = torch.load(tp, map_location="cpu", weights_only=False)
        # Two files claiming to be one scan. An alias is the only reason their
        # names differ, so this is where a wrong alias would pair the slide
        # vector of one biopsy with the tiles of another -- check, do not trust.
        if (slide_d["n_tiles"], slide_d["source_plan"]) != (d["n_tiles"], d["source_plan"]):
            raise Abort(
                f"{site}/{scan_id}: {sp.name} and {tp.name} disagree about the "
                f"scan they came from ({slide_d['n_tiles']} vs {d['n_tiles']} "
                f"tiles). They are not the same forward pass; do not pair them.")

    tiles = np.asarray(d["tile_embeddings"], dtype=np.float16)
    coords = np.asarray(d["tile_coordinates"], dtype=np.float32)
    if len(tiles) != len(coords):
        raise Abort(f"{site}/{scan_id}: {len(tiles)} tiles but {len(coords)} "
                    f"coordinates")
    return slide, tiles, coords


def reconcile(site, rows, present, excluded):
    """Every manifest scan is either written or declared missing. No third case.

    Two directions, because each catches a different silent failure: an
    undeclared gap is data quietly vanishing, and a declared scan that is
    actually present means the exclusions file is stale and describing a
    problem that no longer exists.
    """
    ids = {r["scan_id"] for r in rows}
    missing = ids - present
    undeclared = sorted(missing - set(excluded))
    if undeclared:
        raise Abort(
            f"{len(undeclared)} {site} scans have no embedding and are not in "
            f"{EXCLUSIONS.name}:\n  " + "\n  ".join(undeclared[:10]) +
            (f"\n  ... and {len(undeclared) - 10} more" if len(undeclared) > 10 else "") +
            "\n\nA new extraction failure is a decision, not a default. Look at "
            "it, then add it to the exclusions file with a reason.")
    phantom = sorted(set(excluded) & present)
    if phantom:
        raise Abort(f"{len(phantom)} {site} scans are listed as excluded but "
                    f"their embeddings exist: {phantom[:5]}. Re-extraction "
                    f"fixed these -- drop them from {EXCLUSIONS.name}.")
    stale = sorted(set(excluded) - ids)
    if stale:
        raise Abort(f"{len(stale)} {site} scans are excluded but are not in the "
                    f"manifest at all: {stale[:5]}. The exclusions file is "
                    f"describing a manifest that no longer exists.")
    if len(present) + len(excluded) != len(ids):
        raise Abort(f"{site}: {len(present)} written + {len(excluded)} excluded "
                    f"!= {len(ids)} manifest rows")


def pack(scan_id, tiles, coords):
    """One tile record: an uncompressed npz, so it is self-describing on read."""
    buf = io.BytesIO()
    np.savez(buf, scan_id=np.array(scan_id), tile_embeddings=tiles,
             tile_coordinates=coords)
    return buf.getvalue()


def convert(root, out):
    from array_record.python.array_record_module import ArrayRecordWriter

    excluded = declared_exclusions()
    aliases = declared_aliases()
    sites = sorted(BASE.data.sources)
    out.mkdir(parents=True, exist_ok=True)

    # pass one: read everything, reconcile per site, and only then write. A
    # half-written record set that fails on the last site is worse than none.
    kept = []
    for site in sites:
        rows = manifest_rows(root, site)
        ex = excluded.get(site, {})
        present = set()
        for r in rows:
            got = read_scan(root, site, r["scan_id"], aliases)
            if got is None:
                continue
            present.add(r["scan_id"])
            kept.append((site, r, got))
        reconcile(site, rows, present, ex)
        n_alias = sum(1 for s, _, _ in aliases if s == site)
        print(f"{site}: {len(present)} scans, {len(ex)} excluded, "
              f"{n_alias} aliased, {len(rows)} in manifest")

    kept.sort(key=lambda k: (k[0], k[1]["scan_id"]))

    slides = np.stack([g[0] for _, _, g in kept])
    np.save(out / "slides.npy", slides)

    writer = ArrayRecordWriter(str(out / "tiles.array_record"), "group_size:1")
    with (out / "slides.csv").open("w", newline="") as sf, \
         (out / "tiles_index.csv").open("w", newline="") as tf:
        sw = csv.DictWriter(sf, OUT_COLS)
        sw.writeheader()
        tw = csv.DictWriter(tf, ["tile_record", "site", "scan_id", "n_tiles"])
        tw.writeheader()
        for i, (site, r, (_, tiles, coords)) in enumerate(kept):
            writer.write(pack(r["scan_id"], tiles, coords))
            row = {c: r.get(c, "") for c in COMMON + EXTRA}
            row.update(row=i, site=site, n_tiles=len(tiles), tile_record=i,
                       stain=stain_of(site, r),
                       stain_source=stain_source_of(site, r))
            sw.writerow(row)
            tw.writerow({"tile_record": i, "site": site,
                         "scan_id": r["scan_id"], "n_tiles": len(tiles)})
    writer.close()

    counts = Counter(stain_of(site, r) for site, r, _ in kept)
    by_site = Counter((site, stain_of(site, r)) for site, r, _ in kept)
    if unset := [k for k in counts if not k]:
        raise Abort(f"slides written with an empty stain: {unset}")

    n_tiles = sum(len(g[1]) for _, _, g in kept)
    sources = Counter((site, stain_of(site, r), stain_source_of(site, r))
                      for site, r, _ in kept)
    print("\nstain, filled for every slide so an arm can select on it:")
    for (site, stain), n in sorted(by_site.items()):
        print(f"  {site:<4}{stain:<10}{n:>6}")
    print("\n  and where each came from:")
    for (site, stain, src), n in sorted(sources.items()):
        print(f"  {site:<4}{stain:<10}{src:<14}{n:>6}")
    print(f"\nslides.npy      {slides.shape} {slides.dtype}")
    print(f"tiles           {len(kept)} records, {n_tiles} tiles")
    print(f"written to      {out}")
    return slides, kept


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=None,
                    help="the mounted SPIE data (default: config/$SPIE_DATA)")
    ap.add_argument("--out", type=Path, default=None,
                    help="where to write the record set (default: "
                         "<data-root>/" + BASE.data.records + ")")
    a = ap.parse_args(argv)
    root = a.data_root or data_root()
    out = a.out or root / BASE.data.records
    if not root.exists():
        raise Abort(f"no data root at {root}")
    convert(root, out)


if __name__ == "__main__":
    sys.exit(main())
