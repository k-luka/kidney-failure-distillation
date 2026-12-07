"""How usable each arm's numbers are as absolute risks, not just as a ranking.

C-index and AUC are invariant under any monotone transform of risk: square
every prediction or take its log and neither moves. So every number in the
metrics tables is blind, by construction, to whether 0.4 means a 40% chance.
The KDIGO thresholds the paper's Background cites -- 3-5% at five years for
nephrology referral, 40% at two years for dialysis access planning -- are
statements about the value, so something has to measure the value.

Three things per arm and horizon, all read off the prediction files the eval
runs already wrote. Nothing is refitted and no patient is looked at again:

    Brier       mean squared error against the 0/1 outcome, over the patients
                whose status at the horizon is known. A proper scoring rule, so
                unlike AUC it is minimised only by the true probability.
    saturated   share of predictions below 0.01 or above 0.99. A model that
                answers "certainly" cannot sit on a threshold.
    5<2         patients whose five-year risk is below their two-year risk.
                A cumulative hazard cannot decrease, so any count above zero
                says the two horizons were fitted independently.

Reference rows are unavoidable here: a Brier score is only interpretable
against one. `base` is the no-skill constant that predicts the observed event
rate at that horizon for everyone.

    calibration                  # every arm with a validation prediction file
    calibration split=development
"""

import sys

import numpy as np
import pandas as pd

from spie.config import LABELS, ROOT, YEAR, load_config
from spie.models.kfre import load_labels, one_per_patient

HORIZONS = (2, 5)


def configure(argv):
    """configs/calibration/config.yaml, then `key=value` overrides."""
    return load_config("calibration", argv)


def known_at(time, event, years):
    """Cases and controls at a horizon -- the same split `auc_at` scores on.

    A patient censored before the horizon has no known status at it and is in
    neither group. Scoring them as survivors would invent survivors and would
    flatter exactly the arms this is meant to catch.
    """
    h = years * YEAR
    return event & (time <= h), time >= h


def arms(out, split):
    """Arm names in a stable order, from the prediction files that exist."""
    prefix = f"predictions_{split}_"
    return sorted(p.stem[len(prefix):] for p in out.glob(f"{prefix}*.csv"))


def row(d, arm, horizon):
    time, event = d["time_days"].to_numpy(float), d["event"].to_numpy(bool)
    case, ctrl = known_at(time, event, horizon)
    scored = case | ctrl
    risk = d[f"risk_{horizon}yr"].to_numpy(float)
    ok = scored & np.isfinite(risk)

    y, p = case[ok].astype(float), risk[ok]
    rate = y.mean() if len(y) else np.nan
    finite = risk[np.isfinite(risk)]
    return dict(
        arm=arm, horizon=f"{horizon}yr", n=int(ok.sum()),
        brier=float(np.mean((p - y) ** 2)) if len(y) else np.nan,
        base=float(np.mean((rate - y) ** 2)) if len(y) else np.nan,
        saturated=float(np.mean((finite < 0.01) | (finite > 0.99))),
        median=float(np.median(finite)),
    )


def main():
    cfg = configure(sys.argv[1:])
    out = ROOT / cfg.outdir
    lab = one_per_patient(load_labels(LABELS))
    lab = lab[lab["split"] == cfg.split].set_index("patient_id")

    rows, mono = [], {}
    for arm in arms(out, cfg.split):
        p = pd.read_csv(out / f"predictions_{cfg.split}_{arm}.csv").set_index("patient_id")
        shared = lab.index.intersection(p.index)
        d = lab.loc[shared, ["time_days", "event"]].join(p.loc[shared])
        mono[arm] = int((d["risk_5yr"] < d["risk_2yr"] - 1e-12).sum())
        rows.extend(row(d, arm, h) for h in HORIZONS)

    t = pd.DataFrame(rows)
    print(f"\n{cfg.split}, {len(lab)} patients\n")
    print(f"{'arm':<15}{'horizon':<9}{'n':>4}{'Brier':>8}{'base':>8}"
          f"{'saturated':>11}{'median':>8}{'5<2':>6}")
    for _, r in t.iterrows():
        v = mono[r.arm] if r.horizon == "5yr" else ""
        print(f"{r.arm:<15}{r.horizon:<9}{r.n:>4}{r.brier:>8.3f}{r['base']:>8.3f}"
              f"{100 * r.saturated:>10.0f}%{r['median']:>8.3f}{v:>6}")

    print("\nBrier above `base` is worse than predicting the cohort event rate for"
          "\neveryone. `saturated` is the share below 0.01 or above 0.99, over all"
          "\npatients the arm scored. `5<2` counts five-year risks below the same"
          "\npatient's two-year risk, which a cumulative hazard cannot produce.\n")

    t.to_csv(out / f"calibration_{cfg.split}.csv", index=False)
    print(f"wrote {out / f'calibration_{cfg.split}.csv'}\n")


if __name__ == "__main__":
    main()
