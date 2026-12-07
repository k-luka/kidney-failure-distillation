"""One held-out estimate on the biopsies no KFRE-4 can score, pooled over folds.

`scripts/run_rotation.sh` runs the pipeline five times, each holding out a fifth
of those patients. This is the only place their numbers are read, and it reads
them ONCE, pooled: each of the 139 biopsies contributes exactly one prediction,
from the fold whose model did not train on it. No fold's C-index is reported --
each is 28 biopsies and 6-9 events, which is the regime the whole design exists
to avoid.

THE ESTIMATOR IS THE PAPER'S, NOT A NEW ONE

`score_arm`, `per_fit_draws`, `per_draw_arm`, `draw_indices` and
`draw_seed_indices` are imported from `paired_bootstrap` rather than
reimplemented, so the appendix row is the mean of the per-seed C-indices under a
two-level resample of patients and fits -- the same statistic and the same
interval definition as Table 2. A second implementation of the same estimator is
how two tables in one paper come to disagree by a hundredth and nobody can say
which is right.

THREE METRICS, AND EACH ON ITS OWN DENOMINATOR

C-index, AUROC at two years and AUROC at five, the three the paper reports.
They do not rest on the same patients: every biopsy contributes to the C-index,
but an AUROC at a horizon is computed only over those whose status at it is
known, so the five-year row here rests on 59 of the 139 and the two-year on 85.
Each row carries its own `n_used`, `cases` and `controls` for that reason -- a
table that printed 139 three times would be true about the row set and wrong
about every interval under it.

WHY POOLING PREDICTIONS AND SCORING ONCE, RATHER THAN AVERAGING FOLD C-INDICES

A C-index is a rank statistic over PAIRS. The mean of five fold C-indices only
counts pairs whose members share a fold -- about a fifth of them -- and it is not
an estimate of the C-index on the 139. Pooling the predictions and scoring once
uses all 3,063 usable pairs, which is where the design's resolution comes from.

The cost, stated: pooled predictions come from five different fits, so a pair
drawn from two folds is ranked by two models. That is a real approximation and it
is the one this design makes. It is why the paper's held-out 76 are also scored
by every fold and reported here as a diagnostic -- if the five fits disagreed
badly about who is high risk, their numbers on that shared set would scatter.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from spie.config import COHORT_LABELS
from spie.data.rotate_holdout import FOLDS, rotating_patients
from spie.evaluate import harness as H
from spie.evaluate.paired_bootstrap import (draw_indices, draw_seed_indices,
                                            interval, n_used, risk_column,
                                            per_draw_arm, per_fit_draws,
                                            score_arm)

REPS = ("tiles", "wsi")
ARMS = ("student_distil", "student_direct")
# The three the paper reports. Each is ranked on the column `risk_column`
# gives it -- `auc_2yr` on `rank_2yr`, `auc_5yr` and `c_index` on `risk_5yr` --
# and that function is imported rather than a mapping written here, because the
# defect it exists to prevent is exactly the one this module invited: it read
# `risk_5yr` unconditionally, which is right for C and wrong by about 0.04 for a
# two-year AUROC. One binding, in `paired_bootstrap`, for both tables.
METRICS = ("c_index", "auc_2yr", "auc_5yr")
DRAWS = 10_000
SEED = 0


def fold_rows(base: Path, fold: int, rep: str, rotating: set) -> pd.DataFrame:
    """Fold `fold`'s per-seed validation rows for the biopsies IT held out.

    The fold's own labels.csv decides which those are, not a set computed here:
    the file the run fitted against is the only thing that knows what that run
    held out. Recomputing it would be a second opinion about the split, and the
    two would agree right up until a seed or a fold count changed.

    `rotating` is a set of BKEYS, matched against bkey. It was matched against
    patient_id in the first draft, which selected nothing, and every guard below
    passed on the empty result -- an empty fold agrees with an empty expectation.
    The pooled table would have been built from zero rows.
    """
    d = base / f"fold{fold}"
    lab = pd.read_csv(d / "labels.csv", dtype={"patient_id": str, "bkey": str})
    held = set(lab.loc[(lab.split == "validation") & lab.bkey.isin(rotating),
                       "bkey"])
    if not held:
        raise SystemExit(
            f"fold {fold} held out none of the rotation's biopsies. Its "
            f"labels.csv is not a fold file, or `rotating` is keyed on "
            f"something other than bkey.")

    path = d / f"student_predictions_{rep}.csv"
    if not path.exists():
        raise SystemExit(
            f"REFUSING: no {path}. Fold {fold} has not run, or ran without the "
            f"student stage. A pooled estimate missing a fold is an estimate on "
            f"a subset of the cohort wearing the whole cohort's label.")
    per = pd.read_csv(path, dtype={"bkey": str, "patient_id": str})
    out = per[per.bkey.isin(held)].copy()

    got = set(out.bkey)
    if got != held:
        raise SystemExit(
            f"fold {fold} {rep}: {len(held)} biopsies were held out but "
            f"{len(got)} appear in {path.name}. Missing: "
            f"{sorted(held - got)[:5]}")
    out["fold"] = fold
    return out


def pool(base: Path, rep: str, rotating: set, folds: int) -> pd.DataFrame:
    """Every fold's held-out rows, stacked. One row per (arm, seed, biopsy)."""
    parts = [fold_rows(base, j, rep, rotating) for j in range(folds)]
    per = pd.concat(parts, ignore_index=True)

    # Exactly once each, and all of them. Both halves matter: a biopsy scored
    # twice is a patient counted twice in the interval, and a biopsy scored by
    # nobody makes this an estimate on a population nobody named.
    one_seed = per[(per.arm == ARMS[0]) & (per.seed == per.seed.min())]
    if len(one_seed) != len(rotating) or set(one_seed.bkey) != rotating:
        raise SystemExit(
            f"{rep}: pooled {len(one_seed)} biopsies at one seed, expected "
            f"{len(rotating)}. Duplicated: "
            f"{one_seed.bkey.value_counts().pipe(lambda s: s[s > 1]).index.tolist()[:5]}")
    seeds = per.groupby("arm").seed.nunique()
    if seeds.nunique() != 1:
        raise SystemExit(f"{rep}: arms carry different fit counts: {seeds.to_dict()}")
    return per


def matrices(per: pd.DataFrame, column: str):
    """(bkeys, time, event, {arm: [score per seed]}) aligned on one row order.

    `column` is the ordering the metric reads, and it is passed in rather than
    fixed here so that the two-year AUROC cannot be computed off the five-year
    risk. Callers get it from `risk_column`.
    """
    if column not in per.columns:
        raise SystemExit(
            f"no {column!r} column in the pooled predictions. The folds were "
            f"written by a student that does not emit every reported horizon, "
            f"so an AUROC at that horizon has no ordering of its own here.")
    order = sorted(per.bkey.unique())
    pos = {k: i for i, k in enumerate(order)}
    t = np.empty(len(order))
    e = np.empty(len(order), bool)
    risk = {}
    for arm in ARMS:
        g = per[per.arm == arm]
        rows = []
        for seed, gs in sorted(g.groupby("seed")):
            r = np.empty(len(order))
            r[:] = np.nan
            for k, v, tt, ee in zip(gs.bkey, gs[column], gs.time_days, gs.event):
                r[pos[k]] = v
                t[pos[k]] = tt
                e[pos[k]] = bool(ee)
            if np.isnan(r).any():
                raise SystemExit(f"{arm} seed {seed} is missing a biopsy's risk")
            rows.append(r)
        risk[arm] = rows
    return order, t, e, risk


def diagnostic(base: Path, rep: str, folds: int) -> pd.DataFrame:
    """Each fold's C on the paper's held-out 76, which every fold also scored.

    NOT a reported number. It is the check that fitting on 192 biopsies rather
    than the published 220 did not break the arms, and that the five fits agree
    about the same patients -- the assumption pooling across folds rests on.
    """
    base_lab = pd.read_csv(COHORT_LABELS, dtype={"patient_id": str, "bkey": str})
    papers = set(base_lab.loc[base_lab.split == "validation", "bkey"])
    rows = []
    for j in range(folds):
        per = pd.read_csv(base / f"fold{j}" / f"student_predictions_{rep}.csv",
                          dtype={"bkey": str})
        per = per[per.bkey.isin(papers)]
        for arm in ARMS:
            g = per[per.arm == arm]
            cs = [H.c_index(gs.risk_5yr.to_numpy(float),
                            gs.time_days.to_numpy(float),
                            gs.event.to_numpy(bool))
                  for _, gs in g.groupby("seed")]
            rows.append(dict(fold=j, representation=rep, arm=arm,
                             n=int(g.bkey.nunique()), c_mean=float(np.mean(cs))))
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, required=True,
                    help="the rotation directory holding fold0..foldN")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=FOLDS)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)

    base_lab = pd.read_csv(COHORT_LABELS, dtype={"patient_id": str, "bkey": str})
    rot_pat = set(rotating_patients(base_lab))
    rotating = set(base_lab.loc[base_lab.patient_id.isin(rot_pat), "bkey"])
    print(f"cohort: {len(base_lab)} biopsies; the rotation covers "
          f"{len(rotating)} of them over {len(rot_pat)} patients "
          f"({int(base_lab[base_lab.bkey.isin(rotating)].event.sum())} events)")

    rows, diag = [], []
    for rep in REPS:
        per = pool(a.base, rep, rotating, a.folds)

        for metric in METRICS:
            column = risk_column(metric)
            order, t, e, risk = matrices(per, column)
            # the resolution of the row, and it is NOT the same number for the
            # three metrics: a C-index runs over comparable pairs, an AUROC over
            # cases x controls among those whose status at the horizon is known.
            # Printing `n` alone would give 139 three times, which is true of
            # the row set and wrong about every interval below it.
            used = n_used(metric, t, e)
            if metric == "c_index":
                pairs = int((e[:, None] & (t[None, :] > t[:, None])).sum())
                cases = controls = None
                width = f"{pairs} usable pairs"
            else:
                # blank, NOT the C-index's 3,063. An AUROC does not run over
                # comparable pairs, and a pair count printed beside a two-year
                # interval is a denominator the row does not have.
                pairs = None
                cm, km = H.cases_controls(t, e, int(metric[4:-2]))
                cases, controls = int(cm.sum()), int(km.sum())
                width = (f"{cases} cases x {controls} controls, "
                         f"{len(order) - used} censored before the horizon")
            print(f"\n=== {rep} {metric}: ranks on {column}; {len(order)} "
                  f"biopsies, {int(e.sum())} events, {width}, "
                  f"{len(risk[ARMS[0]])} fits per arm")

            idx = draw_indices(len(order), a.draws, a.seed)
            sidx = draw_seed_indices(len(risk[ARMS[0]]), a.draws, a.seed)
            mats = {arm: per_fit_draws(risk[arm], t, e, idx, metric)
                    for arm in ARMS}

            common = dict(representation=rep, arm=None, metric=metric,
                          risk_column=column, population="rotation",
                          n=len(order), events=int(e.sum()), n_used=used,
                          cases=cases, controls=controls, pairs=pairs)
            for arm in ARMS:
                point = score_arm(risk[arm], t, e, metric)
                ci = interval(per_draw_arm(mats[arm], sidx))
                rows.append({**common, "arm": arm, "point": point,
                             "lo": ci["lo"], "hi": ci["hi"],
                             "draws": ci["draws"], "undefined": ci["undefined"]})
                print(f"  {arm:<16s} {point:.3f}  [{ci['lo']:.3f}, {ci['hi']:.3f}]")

            # the paper's comparison, on this population: distilled minus
            # direct, paired -- one draw of patients and one of fits, shared by
            # both arms.
            d = per_draw_arm(mats["student_distil"], sidx) - per_draw_arm(mats["student_direct"], sidx)
            ci = interval(d)
            fixed = interval(per_draw_arm(mats["student_distil"]) - per_draw_arm(mats["student_direct"]))
            point = (score_arm(risk["student_distil"], t, e, metric)
                     - score_arm(risk["student_direct"], t, e, metric))
            rows.append({**common, "arm": "distilled - direct", "point": point,
                         "lo": ci["lo"], "hi": ci["hi"], "draws": ci["draws"],
                         "undefined": ci["undefined"],
                         "lo_fixedfits": fixed["lo"], "hi_fixedfits": fixed["hi"],
                         "p_le_zero": ci["p_le_zero"]})
            print(f"  distilled - direct  {point:+.3f}  [{ci['lo']:+.3f}, "
                  f"{ci['hi']:+.3f}]   (fits held: [{fixed['lo']:+.3f}, "
                  f"{fixed['hi']:+.3f}])")
        diag.append(diagnostic(a.base, rep, a.folds))

    a.out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(a.out / "rotation_pooled.csv", index=False)
    dg = pd.concat(diag, ignore_index=True)
    dg.to_csv(a.out / "rotation_diagnostic_on_the_76.csv", index=False)

    print("\nDIAGNOSTIC, not a reported number -- each fold's C on the paper's "
          "76,\nwhich no fold trained on. Scatter here is the five fits "
          "disagreeing,\nwhich is the assumption pooling across folds rests on.")
    for rep in REPS:
        for arm in ARMS:
            v = dg[(dg.representation == rep) & (dg.arm == arm)].c_mean
            print(f"  {rep:<6s} {arm:<16s} {v.min():.3f}-{v.max():.3f} "
                  f"(spread {v.max() - v.min():.3f})")
    print(f"\nwrote {a.out / 'rotation_pooled.csv'}")


if __name__ == "__main__":
    main()
