"""Step 4.3 -- the tabular baselines on morphometry.

The plan's argument: deep survival models routinely fail to beat RSF and
penalized Cox on tabular data, and we would rather find that out than a
reviewer would. Three arms, all fitted and judged on the SAME patients:

    morph_rsf   random survival forest on the morphometry (spie.models.rsf)
    morph_cox   ridge Cox on the same design matrix, ridge by CV
    kfre4       published KFRE, as the reference, on the same rows

**Why the reference is recomputed here rather than quoted from stage 3.** The
stage 3 imaged number is over 155 patients; morphometry covers a different 283.
An arm scored on one population set beside a reference scored on another is not
a comparison, and the difference would be read as a modelling result. So every
number in this file comes from one row set, and the rows where KFRE cannot
produce a number are reported separately rather than quietly dropped from one
arm and not the other.

**Coverage is much better than the UF cohort figure suggests.** Half the UF
CKD cohort has no morphometry, which is true of that whole cohort and NOT of
the imaged one: 283 of 296 biopsies and 93 of 97 events have
features (job 38979304). The binding constraint here is events, not coverage.

**Hyperparameters are fixed, not tuned, for the forest.** 300 trees, mtry =
sqrt(p), min_leaf 5, depth 8 -- Ishwaran's defaults. With 66 development events
a hyperparameter search would be fitting the fold noise, and the resulting
"best" forest would be a number with no held-out meaning. The Cox ridge IS
tuned, by the same CV the refit arms use, because a linear model at p >> n has
no defensible untuned default.

**Missingness is a count of zero and is treated as one.** The morphometry table
is NaN exactly where a patient's slides held no objects of a structure, and the
count of that structure is its own column. The forest splits on the counts
directly and sends NaN rows to the majority child; the Cox arm cannot take NaN
at all, so it median-imputes and leans on the count columns to carry the
information the imputation destroys. That asymmetry is a real advantage to the
forest here and is worth saying out loud rather than hiding in a preprocessing
step.

**NO REPEATED CROSS-VALIDATION, since 2026-08-12.** This file ran one -- 5
folds x 20 repeats x 3 arms, unconditionally, on every invocation of the
`naive` stage -- and wrote `tabular_cv_intervals.csv`, which went on no table.
Only held-out numbers are reported (DECIDED 2026-08-11). The ridge selection a
few lines below is a different thing and stays: it is how the reported Cox arm
picks its penalty, not how it is scored.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from spie.config import BASE, LABELS, ROOT, YEAR, data_root, load_config
from spie.data import dataloader
from spie.evaluate import harness as H
from spie.evaluate.eval_kfre import (choose_ridge, cox_risks, fit_model,
                                     kfre_columns, score)
from spie.models import checkpoint as ckpt
from spie.models.kfre import kfre4_from, load_labels
from spie.models.rsf import RandomSurvivalForest

# Whatever the converter was told to compile, and not a second list of it. A
# structure declared there and missing here would have its missingness counted
# as unexplained, which is the diagnostic this module uses to decide whether
# the missing-is-a-zero-count design holds at all. Every compiled structure,
# not just the feature ones: the diagnostic is about the table as written.
STRUCTURES = dataloader.MORPH_STRUCTURES
# The reported horizons, from `harness` and not a second list. This module
# used to carry its own (2.0, 5.0), which was the same two the table wanted
# until 2026-08-12 and then quietly was not.
HORIZONS = H.RISK_HORIZONS


def morphometry(root):
    path = root / BASE.data.pathology.records / "patients.csv"
    if not path.exists():
        raise SystemExit(
            f"REJECTED: no morphometry table at {path}. Run "
            f"`convert-pathology` first, or set ${BASE.data.env_var}.")
    return pd.read_csv(path, dtype={"patient_deiden_id": str}, low_memory=False)


def check_missing_is_zero_count(mor, feats):
    """The claim the whole missing-value design rests on, checked not assumed.

    If a NaN in `<structure>__Something__mean` does not coincide with
    `<structure>__n == 0`, then it is missing data rather than an absent
    structure, and both the forest's majority-child rule and the Cox arm's
    median imputation are papering over something real.

    The second explanation is `n == 1`: one object has no standard deviation,
    so `<structure>__<column>__sd` is legitimately undefined while every other
    statistic for it is fine. That is also an absent quantity rather than a
    missing measurement, and it is separated out here because "5% unexplained"
    and "5% are standard deviations of a single object" are very different
    facts about the table.

    Reports rather than aborts: a handful of exceptions is a data note, and
    stopping the whole arm over them would be the wrong trade. The counts are
    printed so nothing is left as nothing-in-particular.
    """
    zero_count = one_object = other = 0
    for s in STRUCTURES:
        n_col = f"{s}__n"
        if n_col not in mor.columns:
            continue
        cols = [c for c in feats if c.startswith(s + "__") and c != n_col]
        if not cols:
            continue
        n = mor[n_col].fillna(0)
        nan = mor[cols].isna().to_numpy()
        absent = (n == 0).to_numpy()[:, None]
        single = (n == 1).to_numpy()[:, None]
        is_sd = np.array([c.endswith("__sd") for c in cols])[None, :]

        zero_count += int((nan & absent).sum())
        one_object += int((nan & ~absent & single & is_sd).sum())
        other += int((nan & ~absent & ~(single & is_sd)).sum())

    total = zero_count + one_object + other
    print(f"  missing cells {total:,}: {zero_count:,} are a zero count "
          f"({zero_count / max(total, 1):.1%}), {one_object:,} are the sd of a "
          f"single object ({one_object / max(total, 1):.1%}), "
          f"{other:,} are unexplained ({other / max(total, 1):.1%})")
    return other, total


def rows(cfg):
    """One frame: labels, morphometry and the frozen split, on shared rows."""
    root = data_root()
    lab = load_labels(LABELS)
    lab["patient_id"] = lab.patient_id.astype(str)

    # The sheet selection is dataloader's, not a second implementation of it.
    # The forest and the MLP are put beside each other in one table, and two
    # readers that disagree about which columns are features would make that
    # comparison meaningless while both arms looked fine.
    mor = morphometry(root)
    keep = dataloader.parse_sheets(cfg.morphometry_sheets)
    feats = [c for c in mor.columns
             if c not in ("site", "patient_deiden_id")
             and dataloader.structure_of(c) in dataloader.FEATURE_STRUCTURES
             and dataloader.sheet_of(c) in (None, *keep)]
    print(f"\nmorphometry: {len(mor):,} patients x {len(feats)} features "
          f"from sheets {','.join(keep)} on "
          f"{','.join(dataloader.FEATURE_STRUCTURES)}")
    check_missing_is_zero_count(mor, feats)

    mor = mor.drop(columns=["site"]).rename(
        columns={"patient_deiden_id": "patient_id"})

    # A ROW IN THE TABLE IS NOT COVERAGE. The converter compiles every
    # structure it is given, so a patient whose biopsy produced tubules and no
    # glomeruli has a row here whose glomerular columns are all NaN --
    # `design_impute` would fill them with the reference medians and the forest
    # would fit a real outcome to a patient-shaped average. Same rule and same
    # function as the dataloader's, so the forest and the MLP are fitted on one
    # population.
    covered = dataloader.morph_covered(mor)
    dropped = len(mor) - len(covered)
    if dropped:
        print(f"{dropped} of {len(mor)} morphometry rows have no "
              f"{'/'.join(dataloader.FEATURE_STRUCTURES)} and are dropped")
    mor = mor[mor.patient_id.isin(covered)]

    n0 = len(lab)
    d = lab.merge(mor, on="patient_id", how="inner")
    print(f"\nlabels: {n0} biopsies -> {len(d)} with morphometry "
          f"({d.patient_id.nunique()} patients, {int(d.event.sum())} events)")
    if len(d) < 0.5 * n0:
        raise SystemExit(
            f"REJECTED: only {len(d)} of {n0} biopsies join to morphometry. "
            f"That is a join failure, not a coverage fact -- check "
            f"patient_id dtypes before believing any number below.")

    d = d[d.time_days >= 0].reset_index(drop=True)
    d["kfre4_risk_2y"] = kfre4_from(d, 2)
    d["kfre4_risk_5y"] = kfre4_from(d, 5)
    return d, feats


def design_impute(X, reference):
    """Fill NaN with the REFERENCE rows' medians, never the held-out rows'.

    A median taken over the whole set is a small leak, and small leaks at 66
    events are exactly the ones that survive into a result. A column that is
    missing everywhere in the reference falls back to 0, which after
    standardisation is a constant column and contributes nothing.
    """
    med = np.nanmedian(reference, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return np.where(np.isnan(X), med, X)


def fit_rsf(Xtr, ttr, etr, Xte, cfg):
    """({horizon: risk}, mortality). A FOREST IS NOT PROPORTIONAL HAZARDS, so
    its ordering at one year is genuinely not its ordering at five and every
    horizon gets its own column out of the same fit."""
    f = RandomSurvivalForest(n_trees=cfg.n_trees, min_leaf=cfg.min_leaf,
                             max_depth=cfg.max_depth, seed=cfg.seed)
    f.fit(Xtr, ttr, etr)
    p = f.risk_at(Xte, [h * YEAR for h in HORIZONS])
    return ({float(h): p[:, j] for j, h in enumerate(HORIZONS)},
            f.mortality(Xte))


def fit_cox_arm(Xtr, ttr, etr, Xte, cfg):
    Xtr_i = design_impute(Xtr, Xtr)
    Xte_i = design_impute(Xte, Xtr)
    ridge, table = choose_ridge(Xtr_i, ttr, etr, cfg)
    m = fit_model(Xtr_i, ttr, etr, cfg, ridge)
    # `cox_risks` and not `apply_model`: this arm carries a Breslow baseline,
    # so it has a real risk at one and three years rather than only a ranking
    r, s = cox_risks(m, Xte_i)
    return r, s, ridge, table, m


def save_cox(m, feats, cfg, out):
    """The penalised Cox arm's fit: coefficients, standardiser, baseline.

    This arm has no parameter pytree, so it does not go through
    `checkpoint.save_model` -- but `apply_model` needs exactly `w`, `mu`, `sd`,
    `times` and `H`, and those five arrays are the fit. Saved in the same
    container as the neural arms so that "where are this arm's weights" has one
    answer across the repo.

    The forest is not saved: serialising 300 trees to keep an arm that no
    reported table carries is work spent in the wrong direction, and `morph_rsf`
    is a check against a reviewer's question rather than a row of the paper.
    Refitting it is seconds. (An earlier version of this comment said `rsf.py`
    is imported by nothing and is down for deletion. Line 55 of this same file
    imports it, so that was wrong twice over.)
    """
    return ckpt.save_arrays(
        Path(out) / f"tabular_morph_cox_seed{cfg.seed}.npz",
        [m["w"], m["mu"], m["sd"], m["times"], m["H"]],
        arm="morph_cox", features=list(feats),
        ridge=np.float64(m["ridge"] if m["ridge"] is not None else np.nan),
        seed=np.int32(cfg.seed),
        order=["w", "mu", "sd", "times", "H"])


def report_rows(name, rank, p2, p5, t, e, cfg, extra=None):
    """One metrics row, plus the spread of the predicted risk itself.

    `p5_mean`/`p5_sd`/`p5_min`/`p5_max` are here because the calibration slope
    can come back NaN and the reason is almost always visible in the
    predictions rather than in the fit: a slope is a coefficient on the linear
    predictor, and an arm that hands every patient nearly the same risk has no
    spread for that coefficient to be estimated from. Without these columns
    that NaN is a mystery; with them it is a diagnosis.
    """
    p5 = np.asarray(p5, float)
    ok = np.isfinite(p5)
    row = dict(arm=name, **score(rank, p2, p5, t, e, cfg))
    row.update(
        p5_mean=float(np.mean(p5[ok])) if ok.any() else np.nan,
        p5_sd=float(np.std(p5[ok])) if ok.any() else np.nan,
        p5_min=float(np.min(p5[ok])) if ok.any() else np.nan,
        p5_max=float(np.max(p5[ok])) if ok.any() else np.nan)
    row.update(extra or {})
    return row


def main():
    cfg = load_config("tabular", sys.argv[1:])
    out = ROOT / cfg.outdir
    out.mkdir(parents=True, exist_ok=True)

    d, feats = rows(cfg)
    print(d.groupby(["cohort", "split"]).agg(
        n=("bkey", "size"), patients=("patient_id", "nunique"),
        events=("event", "sum")).to_string())

    dev = d[d.split == "development"]
    val = d[d.split == "validation"]
    if not len(val) or not val.event.any():
        raise SystemExit("REJECTED: the validation split has no events.")

    Xdev = dev[feats].to_numpy(float)
    Xval = val[feats].to_numpy(float)
    tdev, edev = dev.time_days.to_numpy(float), dev.event.to_numpy(bool)
    tval, eval_ = val.time_days.to_numpy(float), val.event.to_numpy(bool)

    print(f"\nfitting on {len(dev)} development rows "
          f"({int(edev.sum())} events), {len(feats)} features")

    table = []
    preds = {}

    # (rank, p2, p5) per arm, the arguments `report_rows` takes. Both fitted
    # arms rank at each horizon by their own risk there; only the published
    # KFRE below has no risk at one and three years to rank by.
    def fitted(r):
        return (H.rank_of(r), r[2.0], r[5.0])

    print("  morph_rsf ...", flush=True)
    rv, _ = fit_rsf(Xdev, tdev, edev, Xval, cfg)
    rd, _ = fit_rsf(Xdev, tdev, edev, Xdev, cfg)
    preds["morph_rsf"] = fitted(rv)
    table.append(report_rows("morph_rsf", *fitted(rd), tdev, edev, cfg,
                             dict(split="development")))
    table.append(report_rows("morph_rsf", *preds["morph_rsf"], tval, eval_,
                             cfg, dict(split="validation")))

    print("  morph_cox ...", flush=True)
    cv_, _, ridge, ridge_table, cox = fit_cox_arm(Xdev, tdev, edev, Xval, cfg)
    cd, _, _, _, _ = fit_cox_arm(Xdev, tdev, edev, Xdev, cfg)
    if cfg.save_to:
        save_cox(cox, feats, cfg, ROOT / cfg.save_to)
    preds["morph_cox"] = fitted(cv_)
    table.append(report_rows("morph_cox", *fitted(cd), tdev, edev, cfg,
                             dict(split="development", ridge=ridge)))
    table.append(report_rows("morph_cox", *preds["morph_cox"], tval, eval_,
                             cfg, dict(split="validation", ridge=ridge)))
    # `choose_ridge` returns (ridge, held-out PLL, sd, folds, C-index) since
    # 2026-08-09; it used to return four fields and scored by C-index.
    print(f"    ridge chosen: {ridge}  (held-out partial log-likelihood, "
          f"lower is better)")
    print(f"      {'ridge':>10}{'held-out PLL':>14}{'sd':>8}{'folds':>7}"
          f"{'C-index':>10}")
    for value, mean, sd, k, c in ridge_table:
        mark = "  <-" if value == ridge else ""
        print(f"      {value:>10g}{mean:>14.4f}{sd:>8.4f}{k:>7}{c:>10.4f}{mark}")
    if ridge_table and ridge == max(v for v, *_ in ridge_table):
        print("      NOTE: the winner is the TOP of the grid, so the optimum "
              "may lie beyond it -- widen ridge_grid before quoting this arm.")

    k2 = val.kfre4_risk_2y.to_numpy(float)
    k5 = val.kfre4_risk_5y.to_numpy(float)
    preds["kfre4"] = kfre_columns(k2, k5)
    table.append(report_rows("kfre4",
                             *kfre_columns(dev.kfre4_risk_2y.to_numpy(float),
                                           dev.kfre4_risk_5y.to_numpy(float)),
                             tdev, edev, cfg, dict(split="development")))
    table.append(report_rows("kfre4", *preds["kfre4"], tval, eval_, cfg,
                             dict(split="validation")))

    # every arm restricted to the rows KFRE can score, so the three-way
    # comparison is over one population rather than three
    ok = np.isfinite(k5)
    print(f"\nKFRE scores {int(ok.sum())} of {len(val)} validation rows; "
          f"the common-row block below is over those {int(ok.sum())}")
    for name, (rank, p2, p5) in preds.items():
        table.append(report_rows(name,
                                 {h: np.asarray(r, float)[ok]
                                  for h, r in rank.items()},
                                 np.asarray(p2)[ok], np.asarray(p5)[ok],
                                 tval[ok], eval_[ok], cfg,
                                 dict(split="validation_common")))

    tab = pd.DataFrame(table)
    cols = ["arm", "split", "n", "c_index", "auc_2yr", "auc_5yr", "n_2yr",
            "n_5yr", "slope", "citl_2yr", "citl_5yr"]
    cols += [c for c in tab.columns if c not in cols]
    tab = tab[cols]
    tab.to_csv(out / "tabular_metrics.csv", index=False)

    print(f"\n{'arm':<12}{'split':<20}{'n':>5}{'C':>8}{'AUC2y':>8}{'AUC5y':>8}"
          f"{'slope':>8}{'CITL5y':>9}{'risk5y mean':>13}{'sd':>7}"
          f"{'min':>7}{'max':>7}")
    for r in tab.itertuples():
        print(f"{r.arm:<12}{r.split:<20}{r.n:>5}{r.c_index:>8.3f}"
              f"{r.auc_2yr:>8.3f}{r.auc_5yr:>8.3f}{r.slope:>8.2f}"
              f"{r.citl_5yr:>+9.3f}{r.p5_mean:>13.3f}{r.p5_sd:>7.3f}"
              f"{r.p5_min:>7.3f}{r.p5_max:>7.3f}")

    print(f"\nwrote {out / 'tabular_metrics.csv'}")


if __name__ == "__main__":
    main()
