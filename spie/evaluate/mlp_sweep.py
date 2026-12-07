"""The seven MLP arms on all three cohorts: 21 fits, one table.

    python -m spie.evaluate.mlp_sweep [key=value ...]

Arms are every non-empty subset of (image, pathology_features, clinical),
named by joining its members in that order. Cohorts are uf, iu and both. Each
cell is one `eval_mlp.run_arm`, so the sweep and a single arm run identical
code -- a sweep that reimplemented the fit would be a second definition of the
arm, and the two would drift.

WHAT IS REPORTED, AND WHAT IT WILL NOT CARRY. The frozen split is what every
cell here is scored on -- 75 rows and 27 events pooled, and at iu 20 rows with
FOUR events, roughly sixty usable comparable pairs, where one patient's ordering
flipping moves the C-index by 0.05 or more. Seven arms ranked against each other
on that is not a result and this file must not be read as one.

This sweep used to print a repeated cross-validation beside it and call THAT the
headline. The CV is gone as of 2026-08-12: only held-out numbers are reported
(DECIDED 2026-08-11), so nothing it produced could go on a page. What is left is
an exploration table, which is what the sweep always was -- 21 cells, no row of
the paper. Every cell still carries its own n and event count, so no number here
can be quoted without its denominator.
"""

from __future__ import annotations

import itertools
import sys

import pandas as pd

from spie.config import ROOT
from spie.data.dataloader import MODALITIES
from spie.evaluate.eval_mlp import configure, run_arm, seeds

SITES = ("uf", "iu", "both")


def arms():
    """Every non-empty subset, in MODALITIES order, small sets first."""
    out = []
    for k in range(1, len(MODALITIES) + 1):
        out.extend("_".join(c) for c in itertools.combinations(MODALITIES, k))
    return out


def main(argv=None):
    cfg = configure(list(sys.argv[1:] if argv is None else argv))
    out = ROOT / cfg.outdir
    out.mkdir(parents=True, exist_ok=True)

    todo = [(a, s) for a in arms() for s in SITES]
    # ONE SEED HERE, and deliberately, unlike `eval_mlp.main` which fits every
    # seed in the list and reports their mean. This sweep is 21 cells of
    # exploration and fills no row of the paper's table; three seeds would
    # triple it to buy precision nothing reads. The seed is the first of the
    # config's list rather than a literal, so the sweep and the table still
    # cannot be fitted at different seeds by accident.
    seed = seeds(cfg)[0]
    print(f"{len(todo)} fits: {len(arms())} arms x {len(SITES)} cohorts, "
          f"{cfg.loss} loss, seed {seed}")

    rows, bins, failed = [], [], []
    for i, (arm, site) in enumerate(todo, 1):
        print(f"\n[{i}/{len(todo)}] {arm} @ {site}", flush=True)
        try:
            r, b, _ = run_arm(cfg, features=arm, site=site, seed=seed)
        except SystemExit as exc:
            # a cohort an arm cannot be fitted on is recorded as a gap rather
            # than silently missing from the table
            print(f"  SKIPPED: {exc}")
            failed.append(dict(arm=arm, site=site, reason=str(exc)))
            continue
        rows.extend(r)
        bins.append(b)

    tab = pd.DataFrame(rows)
    tab.to_csv(out / "mlp_sweep_metrics.csv", index=False)
    if bins:
        pd.concat(bins, ignore_index=True).to_csv(
            out / "mlp_sweep_bins.csv", index=False)
    if failed:
        pd.DataFrame(failed).to_csv(out / "mlp_sweep_skipped.csv", index=False)

    print("\n\nFROZEN SPLIT -- 21 exploration cells, no row of the paper")
    print(f"{'arm':<38}{'site':<7}{'split':<13}{'n':>5}{'ev':>5}{'C':>8}"
          f"{'AUC2y':>8}{'AUC5y':>8}{'slope':>8}{'n2y':>6}{'n5y':>6}")
    for r in tab.itertuples():
        print(f"{r.arm:<38}{r.site:<7}{r.split:<13}{r.n:>5}"
              f"{r.cohort_events:>5}{r.c_index:>8.3f}{r.auc_2yr:>8.3f}"
              f"{r.auc_5yr:>8.3f}{r.slope:>8.2f}{r.n_2yr:>6}{r.n_5yr:>6}")

    if failed:
        print(f"\n{len(failed)} cells were skipped, listed in "
              f"{out / 'mlp_sweep_skipped.csv'}")
    print(f"\nwrote {out / 'mlp_sweep_metrics.csv'}\n")


if __name__ == "__main__":
    main()
