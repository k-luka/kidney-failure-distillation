"""The converted record set to arrays: the data side of a run.

`load(features)` returns one `Cohort` per split. Every constant it needs is
fitted on development and applied to validation -- the image mean and standard
deviation, the clinical mean and standard deviation. Nothing about validation
reaches the model.

Reads `records/`, written by `spie.data.convert`, not the per-scan `.pt` files.
The slide side is one 2.3 MB array for both sites, so it is a single `np.load`
rather than 473 `torch.load` calls -- what used to be the slow part of a run is
now not a pipeline at all. Grain is left where it earns its keep:

  tile_source()  one record per scan, ~2.2 GB total. Random access and grain's
                 thread pool are the point, and only an arm that asks for tiles
                 pays for them.
  load_split()   one example per patient, pooled and stacked. 182 patients fit
                 in memory at once, so this batches the whole split and takes
                 the single batch.

`batches()` is the minibatch iterator, and nothing calls it yet: eval_mlp.py
fits full batch. It is here because that is the shape grain is actually for,
and a model that outgrows full batch should not have to invent it.

`ckd_n` is unique only within a site -- 132 of the 133 iu box numbers are also
uf box numbers -- so everything here takes a site and filters on it. See
`slide_vectors`.
"""

import csv
import io
from typing import NamedTuple

import grain
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jaxtyping import Array

from spie.config import BASE, LABELS, YEAR, data_root
from spie.models.kfre import load_labels

KFRE8 = tuple(BASE.cohort.kfre8)
RECORDS = data_root() / BASE.data.records

# The three input blocks, in the order every multi-modal arm concatenates them.
# An arm is any non-empty subset, named by joining its members with "_" in this
# order, so there are seven of them.
MODALITIES = ("image", "pathology_features", "clinical")

# The morphometry sheets, in the order convert_pathology wrote them. A
# morphometry arm is a choice among these, not a choice of columns: the
# workbook's sheets ARE the feature families, and naming them here means the
# 42-feature and 72-feature arms differ by one config value rather than by two
# hand-maintained column lists that can drift apart.
#
#   dt + morph                    27 + 15 = 42
#   dt + morph + color + texture  + 18 + 12 = 72, everything bar bounding boxes
#
# Per structure, and every arm also gets that structure's object count.
MORPH_SHEETS = tuple(BASE.data.pathology.sheets)
MORPH_DEFAULT = "dt,morph"

# Every structure the converter was told to compile, and the subset any arm
# actually reads as features.
#
# **The sheet choice is per arm and the structure choice is NOT, because only
# one of them moves the denominator.** 42 features and 72 features are read off
# the same workbooks, so the two morphometry arms cover the same patients and
# can sit in a table beside arms that read no morphometry at all. Adding a
# structure is different: a patient with glomeruli but no tubules stops being
# scoreable, `common_rows` shrinks, and EVERY row of the table -- the tissue
# arms and kfre included -- has to be rescored on the smaller population. That
# is a decision about the whole study, so it is one project-level value here
# rather than something an arm can set on its way past.
MORPH_STRUCTURES = tuple(sorted({
    s for site in ("uf", "iu")
    for files in BASE.data.pathology[site].trees.values()
    for s in files.values()}))
FEATURE_STRUCTURES = tuple(BASE.data.pathology.structures)
if set(FEATURE_STRUCTURES) - set(MORPH_STRUCTURES):
    raise SystemExit(
        f"REJECTED: data.pathology.structures names "
        f"{sorted(set(FEATURE_STRUCTURES) - set(MORPH_STRUCTURES))}, which no "
        f"site declares a tree for. The features would be empty and every "
        f"patient would look uncovered.")


class Cohort(NamedTuple):
    """One split: its label rows, plus whichever blocks `features` asked for.

    `image` is (n, 768) standardised GigaPath, `clinical` is (n, 16) -- eight
    standardised KFRE-8 values then eight measured/not-measured flags -- and
    `pathology_features` is standardised morphometry, whose width is the arm's
    `morphometry_sheets` times five statistics per structure plus one count.
    Each is None when that arm does not use it.
    """

    frame: pd.DataFrame
    image: Array | None
    clinical: Array | None
    pathology_features: Array | None = None

    def blocks(self, features):
        """The requested blocks, in a fixed order, for a model that takes any
        subset. Ordering is by MODALITIES rather than by however the caller
        spelled `features`, so `image_clinical` and `clinical_image` cannot
        become two different models."""
        return [getattr(self, m) for m in MODALITIES if m in features]

    @property
    def time(self):
        return self.frame["time_days"].to_numpy(float)

    @property
    def event(self):
        return self.frame["event"].to_numpy(bool)

    @property
    def n(self):
        return len(self.frame)


def boxes(cell) -> list[int]:
    """The ckd box numbers in one `all_ckd_n` cell."""
    return [int(c) for c in str(cell).split(",") if c.strip().isdigit()]


def records():
    """The record set: (slides array, its metadata rows), row-aligned.

    One `np.load` for the whole corpus. A missing record set is a hard stop
    with the command that builds it, not a fallback to the `.pt` trees -- two
    silently different sources of the same numbers is how a run becomes
    unreproducible.
    """
    npy, meta = RECORDS / "slides.npy", RECORDS / "slides.csv"
    if not npy.exists() or not meta.exists():
        raise SystemExit(
            f"no record set at {RECORDS}. Build it with\n"
            f"    python -m spie.data.convert\n"
            f"or point ${BASE.data.env_var} at a root that has one.")
    with meta.open() as f:
        rows = list(csv.DictReader(f))
    slides = np.load(npy)
    if len(rows) != len(slides):
        raise SystemExit(f"{meta.name} has {len(rows)} rows but {npy.name} has "
                         f"{len(slides)}; the record set is inconsistent.")
    return slides, rows


def slide_vectors(site=None):
    """(site, ckd box number) -> every slide vector taken from that box.

    **The key is a pair, and that is the whole point.** `ckd_n` numbers the
    boxes WITHIN a site, and 132 of the 133 iu numbers are also uf numbers.
    Keyed on the number alone, pooling two sites would average an Indiana
    biopsy into a Florida patient and every count would still look right --
    which is the failure this signature exists to make impossible.

    Changed 2026-08-10. This used to take `site="uf"` and return a bare
    `ckd_n -> vectors` map, and `load()` never passed anything else, so every
    MLP image number ever produced was uf-only by default argument rather than
    by decision. `site` now selects a subset and defaults to all of them.
    """
    slides, rows = records()
    want = set(BASE.data.sources) if site is None else {site}
    unknown = want - set(BASE.data.sources)
    if unknown:
        raise SystemExit(
            f"unknown site {sorted(unknown)}; have {sorted(BASE.data.sources)}")
    out = {}
    for i, r in enumerate(rows):
        if r["site"] in want:
            out.setdefault((r["site"], int(r["ckd_n"])), []).append(slides[i])
    if not out:
        raise SystemExit(f"no {sorted(want)} slide vectors in {RECORDS}")
    return out


def tile_source(site=None):
    """(grain source over tile records, scan_id -> index).

    The records hold every scan from both sites; the index is what selects.
    Reading index `i` gives back a dict with `tile_embeddings` (n, 1536) f16
    and `tile_coordinates` (n, 2) f32, as written by `spie.data.convert`.
    """
    path = RECORDS / "tiles.array_record"
    if not path.exists():
        raise SystemExit(f"no tile records at {path}; run python -m spie.data.convert")
    with (RECORDS / "tiles_index.csv").open() as f:
        idx = {r["scan_id"]: int(r["tile_record"]) for r in csv.DictReader(f)
               if site is None or r["site"] == site}
    return grain.sources.ArrayRecordDataSource(str(path)), idx


def read_tiles(source, index, scan_id):
    """The tiles for one scan. An unknown scan_id raises rather than returning
    nothing -- a silently empty tile set is a scan that vanished from a run."""
    if scan_id not in index:
        raise KeyError(
            f"{scan_id} is not in the tile index. If it failed extraction it "
            f"is in data/excluded_scans.csv and has no tiles by decision; if "
            f"it is not there either, the record set is stale -- rebuild with "
            f"python -m spie.data.convert.")
    return np.load(io.BytesIO(source[index[scan_id]]))


class Patients(grain.sources.RandomAccessDataSource):
    """One patient per index: the mean of every slide vector they hold.

    Takes the box lists rather than the frame, so an example is an array and
    grain can stack a batch of them without touching pandas.
    """

    def __init__(self, patient_boxes, vectors):
        self.patient_boxes = patient_boxes
        self.vectors = vectors

    def __len__(self):
        return len(self.patient_boxes)

    def __getitem__(self, i):
        # keys are (site, ckd_n) pairs -- see `slide_vectors`. A bare box
        # number would collide across sites for 132 of 133 iu boxes.
        v = [e for k in self.patient_boxes[i] for e in self.vectors.get(k, [])]
        return np.stack(v).mean(0)


def site_column(lab):
    """Per-row site, lowercased. labels.csv calls it `cohort`."""
    return lab["cohort"].astype(str).str.lower()


def slide_keys(lab):
    """The (site, ckd_n) keys each row's slides live under.

    Built here rather than in `boxes` because the pairing is what makes the
    lookup safe, and a bare box list is exactly the shape that used to be
    passed around before 2026-08-10.
    """
    site = site_column(lab)
    return [[(s, c) for c in boxes(cell)]
            for s, cell in zip(site, lab["all_ckd_n"])]


def load_split(split, vectors, site=None, rows=None):
    """The rows of one split, one mean-pooled slide vector each.

    `site` restricts to one hospital; `rows` restricts to a set of
    patient_ids, which is how every arm is held to one row set (see
    `common_rows`). Both default to no restriction.

    Returns the rows kept, their image matrix, and the patient ids dropped for
    having no slide vector at all.
    """
    lab = load_labels(LABELS)
    lab = lab[lab["split"] == split]
    if site is not None:
        lab = lab[site_column(lab) == site]
    if rows is not None:
        lab = lab[lab["patient_id"].astype(str).isin(set(rows))]
    lab = lab.reset_index(drop=True)
    if lab.empty:
        raise SystemExit(
            f"REJECTED: no {split} rows left for site={site!r}. A cohort with "
            f"an empty split cannot be fitted or scored.")

    keys = slide_keys(lab)
    has = pd.Series([any(k in vectors for k in ks) for ks in keys],
                    index=lab.index)

    missing = lab.loc[~has, "patient_id"].tolist()
    kept = lab[has].reset_index(drop=True)
    # one batch: the whole split is at most a few hundred rows of 768 floats
    ds = grain.MapDataset.source(
        Patients([k for k, h in zip(keys, has) if h], vectors)
    ).batch(len(kept))
    x = next(iter(ds.to_iter_dataset()))
    return kept, x, missing


def batches(cohort, batch_size, seed, epochs=1):
    """Shuffled minibatches of (image, clinical, y, known), reshuffled each epoch.

    Nothing calls this: train.py is full batch on 136 patients. It is the hook
    for a model that needs one.
    """
    y, known = targets(cohort)
    cols = [c for c in (cohort.image, cohort.clinical, y, known) if c is not None]
    ds = (grain.MapDataset.source(list(zip(*(np.asarray(c) for c in cols))))
          .shuffle(seed=seed)
          .repeat(epochs)
          .batch(batch_size))
    return ds.to_iter_dataset()


def clinical_block(d, stats=None):
    """8 standardised KFRE-8 values + 8 measured/not-measured flags.

    `stats` is (mu, sd) from development. Pass None only for the development
    call, then hand the result to the validation call.
    """
    v = np.column_stack([pd.to_numeric(d[c], errors="coerce").to_numpy(float)
                         for c in KFRE8])
    v[:, KFRE8.index("uacr")] = np.log(np.clip(v[:, KFRE8.index("uacr")], 1, None))
    present = np.isfinite(v)
    if stats is None:
        # over measured values only; +1e-8 keeps a never-measured column finite
        mu = np.where(present.any(0), np.nanmean(np.where(present, v, np.nan), 0), 0.0)
        sd = np.where(present.any(0), np.nanstd(np.where(present, v, np.nan), 0), 1.0) + 1e-8
        stats = (mu, sd)
    mu, sd = stats
    z = np.where(present, (v - mu) / sd, 0.0)
    # flags stay raw 0/1: age and sex are measured for everyone, so sd would be 0
    return np.column_stack([z, present.astype(float)]), stats


def parse_sheets(spec):
    """"dt,morph" -> ("dt", "morph"), in MORPH_SHEETS order, or raise.

    A sequence is accepted as well as a string, because a YAML list is a
    reasonable way to write this in a config file. `merge_with_dotlist` does
    NOT split on commas -- `morphometry_sheets=dt,morph` arrives as one string,
    checked in tests/test_convert_pathology.py rather than assumed here.

    An unknown name is an error rather than an empty selection, because a
    typo'd sheet would otherwise produce a narrower feature matrix and a run
    that looks fine right up until its number is compared against one that read
    a different set of columns.
    """
    if isinstance(spec, str):
        parts = spec.split(",")
    else:
        try:
            parts = [str(s) for s in spec]
        except TypeError:
            parts = [str(spec)]
    want = {s.strip() for s in parts if str(s).strip()}
    unknown = want - set(MORPH_SHEETS)
    if unknown or not want:
        raise SystemExit(
            f"REJECTED: morphometry_sheets={spec!r}. Give a non-empty subset "
            f"of {MORPH_SHEETS}, comma separated.")
    return tuple(s for s in MORPH_SHEETS if s in want)


def sheet_of(column):
    """The sheet a compiled column came from, or None for a count column.

    Columns are `<structure>__<sheet>__<name>__<stat>`, and `<structure>__n`
    is the count. The count belongs to every arm: it is how many objects the
    statistics were computed over, which is a fact about the biopsy rather
    than a member of any feature family.
    """
    parts = column.split("__")
    return parts[1] if len(parts) >= 4 else None


def structure_of(column):
    """The structure a compiled column describes, count columns included."""
    return column.split("__")[0]


def morph_covered(mor, structures=FEATURE_STRUCTURES):
    """The patient_ids whose biopsy really has every feature structure.

    **Being a row in the table is not coverage, and the difference is a silent
    training bug.** The converter compiles every structure it is given, so a
    patient with tubules and no glomerulus workbook gets a row -- with
    `non_globally_sclerotic_glomeruli__n` filled to 0 by `aggregate` and every
    glomerular statistic left NaN. `morph_block` then maps those NaNs to the
    development mean, so the arm fits on a patient whose feature vector is
    entirely zeroes and whose outcome is entirely real, reports its n as though
    that patient were evidence, and looks fine.

    So coverage is asked of the count columns of the structures the arm reads,
    and every one of them has to be there. `n == 0` is indistinguishable from
    "never extracted" in this table -- that ambiguity is the reason the check
    is conservative rather than the reason to skip it.
    """
    have = pd.Series(True, index=mor.index)
    for s in structures:
        col = f"{s}__n"
        if col not in mor.columns:
            raise SystemExit(
                f"REJECTED: the morphometry table has no {col!r}, so coverage "
                f"of {s!r} cannot be established. It was compiled by a "
                f"converter that was not given this structure.")
        have &= pd.to_numeric(mor[col], errors="coerce").fillna(0) > 0
    return set(mor.loc[have, "patient_id"].astype(str))


def morphometry_table(sheets=MORPH_DEFAULT):
    """The per-patient morphometry table, keyed on `patient_id`.

    Same file `eval_tabular` reads, and the same `sheets` selection applies
    there: two readers of the same table that disagree about which columns are
    features would make the MLP arm and the RSF arm incomparable while both
    looked fine.
    """
    path = data_root() / BASE.data.pathology.records / "patients.csv"
    if not path.exists():
        raise SystemExit(
            f"no morphometry table at {path}. Run `convert-pathology` first, "
            f"or point ${BASE.data.env_var} at a root that has one.")
    keep = parse_sheets(sheets)
    mor = pd.read_csv(path, dtype={"patient_deiden_id": str}, low_memory=False)
    feats = [c for c in mor.columns
             if c not in ("site", "patient_deiden_id")
             and structure_of(c) in FEATURE_STRUCTURES
             and sheet_of(c) in (None, *keep)]
    if not feats:
        raise SystemExit(
            f"no morphometry columns in {path} belong to sheets {keep}. The "
            f"table was written by a different converter than this reader "
            f"expects.")
    mor = mor.drop(columns=["site"]).rename(
        columns={"patient_deiden_id": "patient_id"})
    return mor, feats


def morph_block(d, table=None, stats=None):
    """Standardised morphometry, one row per label row.

    **No presence flags here, unlike `clinical_block`, and the asymmetry is
    deliberate.** A NaN in the labs means nobody ordered that test, which is
    information about the patient and needs its own flag. A NaN in the
    morphometry means the patient's slides held no objects of that structure --
    and the count of that structure is ALREADY a column in the table, so the
    presence information is carried by a feature the model can see. A flag per
    column would duplicate the count columns and double the input width for
    nothing. This is the same reading `eval_tabular` works from.

    Missing values become the development mean after standardisation, which is
    zero. `stats` is (mu, sd) from development; pass None for the development
    call and hand the result to every later one.
    """
    mor, feats = morphometry_table() if table is None else table
    j = d[["patient_id"]].astype({"patient_id": str}).merge(
        mor, on="patient_id", how="left")
    v = np.column_stack([pd.to_numeric(j[c], errors="coerce").to_numpy(float)
                         for c in feats])
    present = np.isfinite(v)
    if stats is None:
        seen = present.any(0)
        # computed over the seen columns only, so a column no patient in this
        # split has is not a warning from inside numpy about an empty slice.
        # It is said out loud instead: a structure absent from a whole site is
        # a fact about the site, not a rounding detail
        mu = np.zeros(v.shape[1])
        sd = np.ones(v.shape[1])
        if seen.any():
            obs = np.where(present[:, seen], v[:, seen], np.nan)
            mu[seen] = np.nanmean(obs, 0)
            sd[seen] = np.nanstd(obs, 0)
        empty = int((~seen).sum())
        if empty:
            names = [f for f, s in zip(feats, seen) if not s]
            print(f"{empty} of {len(feats)} morphometry columns are absent from "
                  f"every row of this split and enter as a constant zero: "
                  f"{names[:6]}{' ...' if empty > 6 else ''}")
        stats = (mu, sd + 1e-8)
    mu, sd = stats
    return np.where(present, (v - mu) / sd, 0.0), stats


G3_EGFR = 60.0


def g3_rows(site=None):
    """The patient_ids with a demonstrated eGFR below 60 at a biopsy.

    A COHORT restriction, not a scoring one -- the opposite of `common_rows`
    below. It filters both splits, because the question it answers is what the
    experiments look like on the population KFRE was derived for, and an
    experiment fitted on patients the comparator was never meant to score is
    not that. The frozen split is filtered and never redrawn, so a difference
    against the main table is the cohort and not a new partition.

    `demonstrated` is doing work. 56 of the 296 biopsies carry no eGFR at all,
    and they are excluded here because the rule cannot be shown to hold for
    them -- not because they are known to be above the threshold. That is the
    honest reading and it is also the expensive one: those 56 are all in the
    coverage gap this study is about, so this restriction removes 78 of the
    140 biopsies with no computable KFRE-4. It belongs in a sensitivity
    analysis and not in the main cohort.

    Keyed on patient_id, matching `common_rows` and the AKI exclusion, so a
    patient with any qualifying biopsy is kept whole. The cohort's one
    twice-biopsied patient is the only row where per-biopsy and per-patient
    disagree -- eGFR 77.5 at the 2022 biopsy and 41.0 at the 2023 one -- and
    it keeps 192 rows rather than 191. Both are development rows, so no
    held-out number can move either way.
    """
    lab = load_labels(LABELS)
    if site is not None:
        lab = lab[site_column(lab) == site]
    egfr = pd.to_numeric(lab["egfr"], errors="coerce")
    return set(lab.loc[egfr < G3_EGFR, "patient_id"].astype(str))


def modality_rows(features, site=None):
    """The patient_ids for which every one of `features` is a real row.

    What an experiment can honestly be FITTED on, which is not the same set for
    every experiment and is why this takes `features`. `common_rows` below is
    the special case of all of them, and it is the right SCORING set precisely
    because it is the strictest.

    The distinction matters because a missing block is imputed rather than
    excluded. `morph_block` maps an absent patient to the development mean, so
    fitting a morphometry experiment on a biopsy with no morphometry trains it
    on an all-zero feature vector carrying a real outcome. That is worse than
    dropping the row, and it is invisible: the arm still reports the larger n.

    Morphometry coverage is `morph_covered`, not membership of the table. A
    patient can have a row because some OTHER structure was extracted for
    them, and that row is all-zero in exactly the way described above.

    `clinical` constrains nothing. Its missingness is carried by eight
    measured/not-measured flags that the model sees, which is exactly the
    asymmetry `morph_block`'s docstring sets out -- a missing lab is
    information about the patient, a missing structure count is already a
    column.
    """
    features = parse_features(features)
    lab = load_labels(LABELS)
    if site is not None:
        lab = lab[site_column(lab) == site]
    keep = np.ones(len(lab), bool)
    if "image" in features:
        vectors = slide_vectors(site)
        keep &= np.asarray([any(k in vectors for k in ks)
                            for ks in slide_keys(lab)], bool)
    if "pathology_features" in features:
        mor, _ = morphometry_table()
        keep &= lab["patient_id"].astype(str).isin(
            morph_covered(mor)).to_numpy()
    return set(lab.loc[keep, "patient_id"].astype(str))


def common_rows(site=None):
    """The patient_ids every modality can produce a row for.

    Every arm is SCORED on these, so that a seven-arm table is a comparison
    rather than seven different populations printed together -- the rule
    `eval_tabular` already states for its three arms. Image coverage is
    complete, so what this costs is whatever morphometry does not reach -- a
    number that moves with `data.pathology.structures` and is printed by the
    run rather than asserted here.

    Every arm is not fitted on these, and the docstring used to say it was.
    Fitting is `modality_rows(features)` above, which is this set only for an
    arm that reads everything. The difference is 12 development rows, and it
    is Clinical's alone: it needs neither block, so holding it here cost it
    training data to buy a symmetry it already had.
    """
    return modality_rows(("image", "pathology_features"), site)


def hold_to_g3(lab, keep=None, label="cohort"):
    """Hold a row set to the patients with a demonstrated eGFR below 60.

    The mirror image of `hold_to_common` below, and the difference is the whole
    point of having two functions: that one restricts SCORING so the arms share
    a denominator, this one restricts the COHORT so every experiment is fitted
    and scored on the population KFRE was derived for. An experiment fitted on
    patients its comparator was never meant to see is not the comparison the
    sensitivity analysis is asking for.

    `keep` defaults to `g3_rows()`, which reads only labels.csv and so does
    NOT need the mount -- unlike `common_rows`, which has to load the
    morphometry table. Pass `keep` explicitly to restrict to a row set decided
    elsewhere, and so that this is testable without labels.csv at all.
    """
    keep = g3_rows() if keep is None else keep
    out = lab[lab["patient_id"].astype(str).isin(set(keep))]
    out = out.reset_index(drop=True)
    if out.empty:
        raise SystemExit(
            f"REJECTED: no {label} rows have a demonstrated eGFR below "
            f"{G3_EGFR:g} at biopsy. labels.csv carries an `egfr` column and "
            f"56 of 296 biopsies have it empty, so an empty result here means "
            f"the column was not read, not that the cohort is above stage 3.")
    print(f"  {label} restricted to demonstrated G3a+: {len(out)} rows, "
          f"{len(lab) - len(out)} dropped for eGFR at or above {G3_EGFR:g} "
          f"or absent")
    return out


def hold_to_common(lab, keep=None, label="scored"):
    """Hold a row set to the patients every modality can produce a row for.

    This restricts SCORING and not fitting. The two are different questions:
    a table whose rows sit on different populations is not a comparison, so
    every arm has to be scored on one row set; but making the arms that have
    all 296 biopsies throw 13 of them away at fit time buys that symmetry with
    an accuracy cost, and no reader is helped by an arm being worse than it is.
    So each arm still fits on everything it can reach, and reports on the 75.

    `keep` defaults to `common_rows()`, which needs the mount. Pass it
    explicitly to restrict to a row set decided elsewhere -- and so that this
    is testable without the compiled tables.
    """
    keep = common_rows() if keep is None else keep
    out = lab[lab["patient_id"].astype(str).isin(set(keep))]
    out = out.reset_index(drop=True)
    if out.empty:
        raise SystemExit(
            f"REJECTED: no {label} rows survive the common-row restriction. "
            f"That means the morphometry table and the labels disagree about "
            f"patient_id, not that the cohort is empty -- check both before "
            f"turning common_rows off to get past it.")
    print(f"  {label} on the common row set: {len(out)} rows, "
          f"{len(lab) - len(out)} dropped for having no morphometry")
    return out


def horizon_targets(time, event, years):
    h = years * YEAR
    failed = event & (time <= h)
    known = failed | (time >= h)
    return failed.astype(float), known.astype(float)


def targets(cohort):
    """(y, known) at 2 and 5 years, for the split the model is fitted on."""
    y2, k2 = horizon_targets(cohort.time, cohort.event, 2)
    y5, k5 = horizon_targets(cohort.time, cohort.event, 5)
    return (jnp.asarray(np.stack([y2, y5], 1), dtype=jnp.float32),
            jnp.asarray(np.stack([k2, k5], 1), dtype=jnp.float32))


def parse_features(features):
    """`"image_clinical"` -> `("image", "clinical")`, validated.

    Accepts a string or an iterable. The returned tuple is always in
    `MODALITIES` order, so an arm cannot be named two ways.
    """
    if isinstance(features, str):
        # longest names first, so "pathology_features" is not read as
        # "pathology" + a stray "features"
        rest, want = features, []
        for m in sorted(MODALITIES, key=len, reverse=True):
            if m in rest:
                want.append(m)
                rest = rest.replace(m, "", 1)
        if rest.strip("_"):
            raise SystemExit(
                f"REJECTED: features={features!r} has {rest.strip('_')!r} left "
                f"over. Join any subset of {MODALITIES} with '_'.")
    else:
        want = list(features)
    bad = [m for m in want if m not in MODALITIES]
    if bad or not want:
        raise SystemExit(
            f"REJECTED: features={features!r}. Give a non-empty subset of "
            f"{MODALITIES}, joined with '_'.")
    return tuple(m for m in MODALITIES if m in want)


def load(features, site=None, rows=None, score_rows=None,
         sheets=MORPH_DEFAULT):
    """Both splits, ready to fit on: (development, validation).

    `features` is any subset of MODALITIES; `site` restricts to one hospital.

    **Two row restrictions, and conflating them is a real defect rather than a
    tidiness question.** `rows` is the COHORT and applies to both splits;
    `score_rows` is the shared denominator and applies to VALIDATION only.
    This used to be one parameter defaulting to `"common"`, which meant every
    arm was fitted on the scoring set -- so Clinical, which reads neither
    slides nor morphometry, threw away 12 development biopsies to buy a
    symmetry that only affects what it reports.

    The fix is not "restrict validation only" either: pass
    `rows=modality_rows(features)` so an arm fits on what it can actually
    read. A morphometry arm handed a biopsy with no morphometry does not skip
    it, it imputes the development mean, so lifting the restriction entirely
    would train it on all-zero rows carrying real outcomes.

    A validation patient with no slide vector is a hard stop rather than a line
    of output: the scorer rejects a submission missing any eligible patient.
    """
    features = parse_features(features)
    val_keep = rows if score_rows is None else (
        set(score_rows) if rows is None else set(rows) & set(score_rows))

    vectors = slide_vectors(site)
    dev, xdev, dev_missing = load_split("development", vectors, site, rows)
    val, xval, val_missing = load_split("validation", vectors, site, val_keep)

    if val_missing:
        raise SystemExit(f"REJECTED before writing: {len(val_missing)} of "
                         f"{len(val_missing) + len(val)} validation patients have no "
                         f"slide vector ({val_missing[:5]}). A submission without them "
                         f"cannot be scored.")
    if dev_missing:
        print(f"{len(dev_missing)} development patients have no slide vector "
              f"and are not trained on: {dev_missing}")

    # blocks stay separate arrays: each goes through its own encoder before
    # anything is concatenated, so neither enters at the other's scale
    b = {"development": {}, "validation": {}}
    if "image" in features:
        mu, sd = xdev.mean(0), xdev.std(0) + 1e-6
        b["development"]["image"] = (xdev - mu) / sd
        b["validation"]["image"] = (xval - mu) / sd
    if "clinical" in features:
        bdev, stats = clinical_block(dev)
        b["development"]["clinical"] = bdev
        b["validation"]["clinical"] = clinical_block(val, stats)[0]
    if "pathology_features" in features:
        table = morphometry_table(sheets)
        mdev, stats = morph_block(dev, table)
        b["development"]["pathology_features"] = mdev
        b["validation"]["pathology_features"] = morph_block(val, table, stats)[0]

    def cohort(frame, blocks):
        get = lambda m: (jnp.asarray(blocks[m], dtype=jnp.float32)
                         if m in blocks else None)
        return Cohort(frame, get("image"), get("clinical"),
                      get("pathology_features"))

    return (cohort(dev, b["development"]), cohort(val, b["validation"]))
