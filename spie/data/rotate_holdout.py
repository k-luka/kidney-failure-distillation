"""Rotate the held-out set over the biopsies no KFRE-4 can score.

WHY THIS EXISTS

`assign_split` draws validation only from KFRE-computable patients, deliberately
-- the held-out side is where KFRE and the image model are compared, and a
patient with no computable KFRE cannot take part in that comparison. The
consequence is that the 140 biopsies with no computable KFRE-4 are ALL in
development, every biopsy-side arm trained on them, and no arm has a held-out
number there. They are 47% of the cohort and the group the coverage argument is
about, so "we cannot say anything about them" is a real gap.

WHY NOT JUST HOLD OUT 30 OF THEM

Measured, 2026-08-15: subsampling the paper's own held-out 76 down to 30 at the
140's event rate, the distillation interval clears zero **40% of the time** on an
effect we have already published, at a width of 0.42 against an effect of 0.15.
An appendix built that way would most likely print a null and read as a failed
replication of our own headline result. So all 139 of them are scored instead
(see `rotating_patients` for the one biopsy that is not), each by a model that
did not train on it, and the estimate is pooled once. 3,063 usable pairs against
the published 76's 1,363, so the projected interval width is 0.134 against the
paper's 0.201 -- see WORK_LOGS/2026-08-15_HOLDOUT_FROM_THE_140_POWER.md.

WHAT THIS IS NOT

It is not cross-validation and no fold's number is reported on its own. It is
five separate runs of the existing pipeline, each with a different `split`
column, whose out-of-fold predictions are pooled into ONE held-out estimate on
the 140. `test_nothing_cross_validates_any_more` still holds: nothing here fits
an inner loop or selects anything on a fold.

THE FOLD SEED IS NOT `cohort.seed`

`cohort.seed` decides WHO is scored and moving it invalidates every number in the
paper. This seed decides only which fold scores whom: all 140 are scored under
any seed, exactly once each. So the pooled estimate is far less sensitive to it
than a single small holdout would be to its draw, which is the other half of the
argument for rotating rather than carving off 30.

THE PAPER'S 76 ARE HELD OUT IN EVERY FOLD

They start as validation and stay validation, so no fold's model ever trains on
the set Tables 1-3 are built on. Development is 192 biopsies rather than the
published 220 -- a 13% shrink, against 29% for a train-on-the-computable-only
design. They are also scored by every fold, which is not reported but is the
diagnostic that says the shrink did not break the arms.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from spie.config import COHORT_LABELS, YEAR

# Which fold a patient lands in, and nothing else. See the module docstring for
# why this is not `cohort.seed` and why the pooled estimate barely depends on it.
FOLD_SEED = 20260815
FOLDS = 5


def two_year_status(d: pd.DataFrame) -> np.ndarray:
    """The stratum `assign_split` uses, computed the same way.

    Duplicated from build_cohort rather than imported because importing it would
    pull in `data_root()` and the mounted extracts, and this module has to run
    on a laptop against the committed labels.csv.
    """
    return np.where(d["event"].to_numpy(bool) & (d["time_days"].to_numpy(float) <= 2 * YEAR),
                    "fail",
                    np.where(d["time_days"].to_numpy(float) >= 2 * YEAR, "ok", "unknown"))


def rotating_patients(d: pd.DataFrame) -> pd.Index:
    """Patients KFRE-4 can NEVER score: not one of their biopsies is computable.

    `~any` and not `~all`, for one reason of definition and one of plumbing.

    The definition: this appendix is about the patients the KFRE cannot reach at
    all. Someone with a computable KFRE-4 on one biopsy is reachable, and putting
    their other biopsy in a table headed "no computable KFRE-4" would describe
    the biopsy correctly and the patient wrongly.

    The plumbing: `~all` would put the cohort's one repeat-biopsy patient into a
    fold, and `eval_student.write_figure_inputs` REFUSES to write a per-patient
    prediction file when a validation patient carries two biopsies -- rightly, it
    would have to average across two pieces of tissue. That refusal lands after
    the fits, so the fold would burn its GPU time and then die at write.

    Costs one biopsy of the 140: 139 patients, one biopsy each, 37 events.
    """
    return (d.groupby("patient_id")["kfre4"].any()
             .pipe(lambda s: s[~s]).index)


def assign_folds(d: pd.DataFrame, folds: int = FOLDS, seed: int = FOLD_SEED) -> pd.Series:
    """patient_id -> fold in 0..folds-1, for the rotating patients only.

    Stratified on site and 2-year status off the patient's FIRST biopsy, which is
    what those strata mean everywhere else in this cohort, and dealt round-robin
    within each stratum from a single running offset -- so the folds stay even in
    size AND in composition. Restarting the deal at 0 in each stratum would pile
    every stratum's first patient into fold 0.
    """
    first = (d.sort_values("biopsy_date")
              .groupby("patient_id")
              .agg(cohort=("cohort", "first"),
                   event=("event", "first"),
                   time_days=("time_days", "first")))
    first["_s2"] = two_year_status(first)
    first = first.loc[rotating_patients(d)]

    rng = np.random.default_rng(seed)
    out: dict[str, int] = {}
    at = 0
    for _, g in first.groupby(["cohort", "_s2"], sort=True):
        for pid in rng.permutation(g.index.to_numpy()):
            out[str(pid)] = at % folds
            at += 1
    return pd.Series(out, name="fold").sort_index()


def rotate(d: pd.DataFrame, fold: int, folds: int = FOLDS,
           seed: int = FOLD_SEED) -> pd.DataFrame:
    """`d` with fold `fold`'s patients moved into validation, and nothing else.

    Everything already in validation stays there, which is what keeps the paper's
    76 out of every fold's training set.
    """
    if not 0 <= fold < folds:
        raise SystemExit(f"fold must be in 0..{folds - 1}, not {fold}")
    f = assign_folds(d, folds, seed)
    held = set(f[f == fold].index)

    out = d.copy()
    moving = out["patient_id"].astype(str).isin(held)
    if not moving.any():
        raise SystemExit(
            f"REFUSING: fold {fold} moves no biopsy into validation. An empty "
            f"fold means the rotation is not covering the patients it is for, "
            f"not that the fold is small.")
    out.loc[moving, "split"] = "validation"

    # A patient on both sides of a split is the leakage the per-patient draw
    # exists to prevent, and it is the one mistake here that would look like a
    # result. Same check, same wording, as assign_split.
    straddle = out.groupby("patient_id")["split"].nunique()
    if (straddle > 1).any():
        raise SystemExit(
            f"{int((straddle > 1).sum())} patient(s) have biopsies on both "
            f"sides of the split; refusing to write.")

    # Nothing but `split` may differ from the cohort file. If any other column
    # moved, the fold run is on a different cohort than the paper and its
    # numbers are not comparable to anything.
    other = [c for c in d.columns if c != "split"]
    if not out[other].equals(d[other]):
        moved = [c for c in other if not out[c].equals(d[c])]
        raise SystemExit(f"REFUSING: the rotation changed {moved}, not just split.")
    return out


def split_hash(d: pd.DataFrame) -> str:
    """Same fingerprint build_cohort prints, so the two are comparable by eye."""
    pairs = ",".join(sorted(f"{k}:{s}" for k, s in zip(d["bkey"], d["split"])))
    return hashlib.sha256(pairs.encode()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--seed", type=int, default=FOLD_SEED)
    # Explicitly the COHORT file and never `LABELS`, which $SPIE_LABELS may
    # already be pointing at a fold -- rotating a rotated file would hold out a
    # fold of a fold and every count below would still look reasonable.
    ap.add_argument("--source", type=Path, default=COHORT_LABELS)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    d = pd.read_csv(a.source, dtype={"patient_id": str, "bkey": str})
    if d["kfre4"].dtype != bool:
        raise SystemExit(
            f"kfre4 read as {d['kfre4'].dtype}, not bool. Every count here "
            f"turns on that column and a string column is all-True under "
            f"astype(bool), which would silently rotate nobody.")
    if set(d["split"].unique()) != {"development", "validation"}:
        raise SystemExit(
            f"--source is not a cohort split file: splits are "
            f"{sorted(d['split'].unique())}. Point it at data/labels.csv.")

    print(f"source: {a.source}  ({len(d)} biopsies, "
          f"{d['patient_id'].nunique()} patients, split {split_hash(d)})")
    nc = ~d["kfre4"].to_numpy(bool)
    print(f"  {int(nc.sum())} biopsies with no computable KFRE-4, "
          f"{int(d.loc[nc, 'event'].sum())} events, over "
          f"{len(rotating_patients(d))} patients the rotation covers")

    out = rotate(d, a.fold, a.folds, a.seed)
    held = (out["split"] == "validation") & nc
    print(f"\nfold {a.fold} of {a.folds}:")
    print(f"  development {int((out['split'] == 'development').sum())} biopsies, "
          f"validation {int((out['split'] == 'validation').sum())} "
          f"({int(held.sum())} of them the fold's, "
          f"{int(((out['split'] == 'validation') & ~nc).sum())} the paper's)")
    print(f"  events in the fold's held-out rows: {int(out.loc[held, 'event'].sum())}")
    print(f"  split fingerprint: {split_hash(out)}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
