"""The pooled appendix estimate, and which column each of its metrics ranks on.

This module scored one metric off one column until 2026-08-16, and adding the
two AUROCs is exactly the change that produced this project's most expensive
class of bug twice: a metric named for a horizon handed the risk for a
different one. It is silent by construction. Every other column of the table
agrees, the number is plausible, and the only symptom is that the two-year row
is wrong by a few hundredths.

MEASURED ON THE REAL FOLDS, so this is not a hypothetical: scoring `auc_2yr`
off `risk_5yr` puts the tiles direct arm at 0.642 where its two-year ranking
gives 0.712, which turns a +0.050 gain into +0.121 -- more than double, and in
the direction that would have made an appendix claim we cannot support. The
five-year AUROC and the C-index both read `risk_5yr` and are unaffected, which
is what makes the wrong one look right.

The tests below check the binding rather than the arithmetic: `risk_column` is
imported from `paired_bootstrap` and is the single place either table decides
what a metric ranks on, so what needs pinning is that `pool_rotation` asks it
and passes the answer down.
"""

import numpy as np
import pandas as pd

from spie.config import COHORT_LABELS, ROOT
from spie.data.rotate_holdout import rotating_patients
from spie.evaluate import harness as H
from spie.evaluate.paired_bootstrap import risk_column, score_arm
from spie.evaluate.pool_rotation import ARMS, METRICS, matrices

RESULTS = ROOT / "results"


def per_frame(seeds=(101, 202), n=24):
    """A pooled per-row frame whose two horizons order the patients OPPOSITELY.

    `risk_5yr` ranks the cases at the top and `rank_2yr` is its exact reverse,
    so an AUROC read off the wrong column is not a little different -- it is at
    the other end of the scale, near 0 where the right one is near 1. Random
    columns would not do: two uninformative orderings both sit near 0.5 and the
    defect would move the number by less than the noise. A frame where the two
    columns AGREED would let it pass outright, which is roughly the situation on
    real data -- the orderings correlate at rho = 0.8 there and the error is a
    few hundredths rather than obvious.
    """
    rng = np.random.default_rng(0)
    bkeys = [f"B{i}" for i in range(n)]
    # a third fail early, so both horizons have cases and controls; the rest are
    # followed past five years, so nobody is dropped for unknown status
    event = (np.arange(n) % 3 == 0)
    time = np.where(event, 300.0, 2200.0)
    parts = []
    for arm in ARMS:
        for seed in seeds:
            u = np.where(event, 0.9, 0.1) + 0.05 * rng.random(n)
            parts.append(pd.DataFrame({
                "arm": arm, "seed": seed, "bkey": bkeys,
                "time_days": time, "event": event.astype(int),
                "rank_2yr": 1.0 - u, "risk_2yr": 1.0 - u, "risk_5yr": u}))
    return pd.concat(parts, ignore_index=True)


def test_the_two_year_auroc_ranks_on_the_two_year_column():
    per = per_frame()
    order, t, e, right = matrices(per, risk_column("auc_2yr"))
    _, _, _, wrong = matrices(per, "risk_5yr")
    for arm in ARMS:
        got = score_arm(right[arm], t, e, "auc_2yr")
        off = score_arm(wrong[arm], t, e, "auc_2yr")
        # the frame reverses one ordering, so the two readings straddle 0.5 and
        # a test that only checked "not equal" could not tell them apart at a
        # hundredth
        assert abs(got - off) > 0.2, (arm, got, off)
        assert abs(got - (1.0 - off)) < 1e-12, (arm, got, off)
        # and it is the rank column that was read, not something derived
        by_hand = np.mean([H.auc_at(r, t, e, 2) for r in right[arm]])
        assert abs(got - by_hand) < 1e-12, (arm, got, by_hand)


def test_the_five_year_auroc_and_the_c_index_read_the_five_year_risk():
    """Not a redundant check of `risk_column`: it is what makes the test above
    a test of the BINDING. If every metric read the same column the defect
    would be invisible, and if `auc_5yr` silently moved to a rank column that
    the student does not write, the appendix would lose its five-year row."""
    assert risk_column("c_index") == "risk_5yr"
    assert risk_column("auc_5yr") == "risk_5yr"
    assert risk_column("auc_2yr") == "rank_2yr"


def test_every_reported_metric_ranks_on_a_column_the_folds_carry():
    per = per_frame()
    for metric in METRICS:
        column = risk_column(metric)
        assert column in per.columns, (metric, column)


def test_a_missing_ranking_column_is_refused_rather_than_filled():
    per = per_frame().drop(columns=["rank_2yr"])
    try:
        matrices(per, risk_column("auc_2yr"))
    except SystemExit:
        return
    raise AssertionError("a pooled frame with no two-year ordering was accepted")


def test_each_metric_carries_its_own_denominator():
    """An AUROC at a horizon runs over fewer patients than the C-index does, and
    `cases_controls` is the one derivation of which -- `auc_at` computes the
    statistic from those masks and `known_n` counts them, so a table reporting
    the two group sizes cannot disagree with the statistic above it."""
    per = per_frame()
    _, t, e, _ = matrices(per, "risk_5yr")
    for years in (2, 5):
        case, ctrl = H.cases_controls(t, e, years)
        assert int(case.sum() + ctrl.sum()) == H.known_n(t, e, years)
        assert case.any() and ctrl.any()
        assert not (case & ctrl).any(), "a patient cannot be case and control"


def test_the_shipped_table_reports_a_denominator_that_matches_the_cohort():
    """Against results/rotation_pooled.csv, so the numbers in Table 2 are
    checked here rather than trusted.

    Skipped when the file is absent: the fold directories it is built from are
    ignored, so a fresh clone has the table but a staged tree may not.
    """
    path = RESULTS / "rotation_pooled.csv"
    if not path.exists() or not COHORT_LABELS.exists():
        print("    (no pooled table or cohort file here; skipping)")
        return
    res = pd.read_csv(path)
    lab = pd.read_csv(COHORT_LABELS, dtype={"patient_id": str, "bkey": str})
    rot = lab[lab.patient_id.isin(set(rotating_patients(lab)))]
    t = rot.time_days.to_numpy(float)
    e = rot.event.to_numpy(bool)

    assert set(res.metric) == set(METRICS), sorted(set(res.metric))
    for metric, g in res.groupby("metric"):
        assert (g.n == len(rot)).all(), (metric, g.n.unique())
        assert (g.n_used == n_used_of(metric, t, e)).all(), (metric, g.n_used.unique())
        assert (g.risk_column == risk_column(metric)).all()
        if metric == "c_index":
            continue
        case, ctrl = H.cases_controls(t, e, int(metric[4:-2]))
        assert (g.cases == int(case.sum())).all(), (metric, g.cases.unique())
        assert (g.controls == int(ctrl.sum())).all(), (metric, g.controls.unique())
        # the reason the column exists: an AUROC row rests on fewer patients
        # than the row set it is printed beside
        assert int(g.n_used.iloc[0]) < len(rot)


def n_used_of(metric, t, e):
    if metric.startswith("auc_"):
        return H.known_n(t, e, int(metric[4:-2]))
    return len(t)


def test_the_teacher_reference_row_is_on_the_same_biopsies_as_the_arms_beside_it():
    """The rotation table's teacher row must share its population with the four
    image arms, denominator by denominator.

    The population has TWO nearly-identical definitions and only one is right.
    `~kfre4` gives 140 biopsies; `rotating_patients` gives 139, dropping the
    repeat-biopsy patient who is reachable by KFRE-4 through their other
    biopsy. `scripts/teacher_on_the_rotation.py` takes the second, and taking
    the first instead is not a rounding difference -- it moves the teacher's
    five-year AUROC from 0.856 to 0.832, because the dropped biopsy is a
    five-year control the teacher ranks above most of the cases. That is a
    published cell moving by 0.024 with nothing in the table to show for it, so
    what is checked here is the row set rather than the value: 139 with 37
    events, 85 known at two years, 59 at five, the same three counts the arms
    report.

    Skipped when the file is absent, like the pooled table above: it needs the
    teacher checkpoint and the imaged history tensor to be regenerated.
    """
    path = RESULTS / "teacher_reference.csv"
    if not path.exists() or not COHORT_LABELS.exists():
        print("    (no teacher reference row or cohort file here; skipping)")
        return
    res = pd.read_csv(path).set_index("population")
    lab = pd.read_csv(COHORT_LABELS, dtype={"patient_id": str, "bkey": str})
    rot = lab[lab.patient_id.isin(set(rotating_patients(lab)))]
    t = rot.time_days.to_numpy(float)
    e = rot.event.to_numpy(bool)

    r = res.loc["rotation's 139"]
    assert int(r.n) == len(rot), (int(r.n), len(rot))
    assert int(r.events) == int(e.sum()), (int(r.events), int(e.sum()))
    assert int(r.n_2yr) == H.known_n(t, e, 2), int(r.n_2yr)
    assert int(r.n_5yr) == H.known_n(t, e, 5), int(r.n_5yr)
    # both AUROC rows rest on fewer biopsies than the C row printed beside them
    assert int(r.n_2yr) < len(rot) and int(r.n_5yr) < len(rot)

    # and the file carries its own proof that this is the shipped teacher
    assert abs(res.loc["paper's held-out 76", "C"] - 0.876) < 5e-4
