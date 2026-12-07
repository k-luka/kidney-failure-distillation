"""The evaluation harness, against cases whose answer does not need it.

The reason this file is long relative to what it tests: the harness is what
every arm in stage 4 will be judged by, so a metric that is quietly wrong here
does not produce a visible failure -- it produces a modelling result. Each case
below is either hand-worked arithmetic or an invariant that must hold for any
correct implementation.

The two invariants worth naming, because they are the ones that catch a real
mistake rather than a typo:

  * with NO censoring, every IPCW quantity must collapse to its unweighted
    form exactly. G is identically 1 there, so any difference is a bug in the
    weighting and not a modelling choice.
  * Uno's C must not move when follow-up is shortened in a way that is
    independent of risk. That is the entire reason it is preferred to
    Harrell's, and Harrell's must move on the same data -- if both move, or
    neither, the estimator is not doing what it is here to do.
"""

import numpy as np

from spie.config import YEAR
from spie.evaluate import harness as H


# ---- the censoring distribution -------------------------------------------

def test_censoring_survival_is_one_without_censoring():
    """No censored rows: G is identically 1, so every weight is 1."""
    g = H.Censoring(np.array([1.0, 2, 3]), np.array([1, 1, 1]))
    assert float(g.at(0.0)[0]) == 1.0
    assert float(g.at(10.0)[0]) == 1.0
    assert float(g.before(2.0)[0]) == 1.0


def test_censoring_survival_is_the_hand_worked_product():
    """n=4, censored at 2 and at 3.

    At t=2, four are at risk and one leaves: G = 3/4.
    At t=3, THREE are at risk -- the patient censored at 3 is still at risk at
    3, along with the two at t=5 -- and one leaves: G = 3/4 * 2/3 = 1/2.

    Getting this wrong the first time is what the test is for. My first version
    asserted 3/8, having quietly dropped the patient who leaves AT t=3 from the
    risk set at t=3. A risk set is `t >= u`, not `t > u`, and the off-by-one is
    invisible in aggregate: it makes G too small, every 1/G weight too large,
    and every IPCW number wrong in a plausible direction.
    """
    t = np.array([2.0, 3.0, 5.0, 5.0])
    e = np.array([0, 0, 1, 1])
    g = H.Censoring(t, e)
    assert abs(float(g.at(2.0)[0]) - 0.75) < 1e-12
    assert abs(float(g.at(4.0)[0]) - 0.5) < 1e-12


def test_before_is_the_left_limit():
    """G(2-) has not yet dropped for the censoring that happens AT 2.

    This distinction is what stops a patient failing at exactly a censoring
    time from being divided by a G that already counted their own tie.
    """
    t = np.array([2.0, 3.0, 5.0, 5.0])
    e = np.array([0, 0, 1, 1])
    g = H.Censoring(t, e)
    assert float(g.before(2.0)[0]) == 1.0
    assert abs(float(g.at(2.0)[0]) - 0.75) < 1e-12


def test_g_is_floored_rather_than_zero():
    """Past the last follow-up G would be 0 and 1/G infinite. It is floored."""
    t = np.array([1.0, 2.0])
    e = np.array([0, 0])
    g = H.Censoring(t, e)
    assert float(g.at(10.0)[0]) > 0.0


# ---- discrimination -------------------------------------------------------

def test_harrell_c_is_one_when_risk_orders_time_perfectly():
    t = np.array([1.0, 2, 3, 4])
    e = np.array([1, 1, 1, 1])
    assert H.c_index(np.array([4.0, 3, 2, 1]), t, e) == 1.0


def test_harrell_c_is_half_on_constant_risk():
    """All ties: every comparable pair scores 0.5, so C is exactly 0.5."""
    t = np.array([1.0, 2, 3, 4])
    e = np.array([1, 1, 1, 1])
    assert H.c_index(np.ones(4), t, e) == 0.5


def test_uno_c_equals_harrell_without_censoring():
    """G == 1 makes every weight 1, so the two estimators must agree exactly."""
    rng = np.random.default_rng(0)
    t = rng.exponential(3.0, 120)
    e = np.ones(120, bool)
    r = rng.normal(size=120)
    a = H.c_index(r, t, e)
    b = H.uno_c(r, t, e, tau=t.max())
    assert abs(a - b) < 1e-10


def test_uno_c_is_stabler_than_harrell_under_extra_censoring():
    """Censor a random half early, INDEPENDENTLY of risk, and compare drift.

    Independent censoring changes nothing about the underlying ordering, so an
    estimator that is not distorted by the censoring distribution should barely
    move. Harrell's does move; the claim tested here is only that Uno's moves
    less, which is the honest form of the claim -- both are estimated from
    fewer usable pairs and neither is exactly invariant at n=400.
    """
    rng = np.random.default_rng(3)
    n = 400
    r = rng.normal(size=n)
    t = rng.exponential(np.exp(-r))          # risk really does shorten time
    e = np.ones(n, bool)

    full_h = H.c_index(r, t, e)
    full_u = H.uno_c(r, t, e, tau=np.quantile(t, 0.9))

    cens = rng.uniform(0, np.quantile(t, 0.8), n)
    t2 = np.minimum(t, cens)
    e2 = t <= cens

    cens_h = H.c_index(r, t2, e2)
    cens_u = H.uno_c(r, t2, e2, tau=np.quantile(t, 0.9))

    assert abs(cens_u - full_u) < abs(cens_h - full_h)


def test_uno_c_truncation_drops_late_events():
    """tau below the last event must change the answer, or it is being ignored."""
    rng = np.random.default_rng(5)
    t = rng.exponential(3.0, 200)
    e = rng.random(200) < 0.6
    r = rng.normal(size=200)
    assert H.uno_c(r, t, e, tau=1.0) != H.uno_c(r, t, e, tau=t.max())


# ---- the Brier score ------------------------------------------------------

def test_brier_without_censoring_is_the_plain_mean_squared_error():
    """Every weight is 1, so this is the textbook Brier score and nothing else."""
    t = np.array([1.0, 2.0, 9.0, 9.0])
    e = np.array([1, 1, 1, 1])
    p = np.array([0.9, 0.8, 0.1, 0.2])
    h = 5.0
    # failed by 5: the first two. Still followed past 5: the last two.
    want = np.mean([(1 - 0.9) ** 2, (1 - 0.8) ** 2, 0.1 ** 2, 0.2 ** 2])
    assert abs(H.brier(p, t, e, h) - want) < 1e-12


def test_brier_ignores_a_patient_censored_before_the_horizon():
    """Their status at the horizon is unknown, so they contribute nothing.

    What they DO contribute is weight to everyone else, which is the next test.
    """
    t = np.array([1.0, 9.0, 9.0])
    e = np.array([0, 1, 1])
    p = np.array([0.99, 0.5, 0.5])
    a = H.brier(p, t, e, 5.0)
    p2 = p.copy()
    p2[0] = 0.01                     # a wildly different prediction for them
    assert abs(a - H.brier(p2, t, e, 5.0)) < 1e-12


def test_ipcw_exactly_compensates_for_an_early_censoring():
    """IPCW is not 'drop the censored': the rest are reweighted to stand in.

    Five patients, one censored at t=1, one failing at t=2, three followed past
    the horizon. Deleting the censored patient and rescoring the other four
    must give the SAME number, because that is what the inverse weights are for
    -- G(5) = 4/5, every survivor counts 5/4, and the 1/n over five rows
    restores exactly what the deletion took away.

    My first version of this asserted the censored version came out HIGHER, on
    the reasoning that the weights only ever go up. The weights do go up; the
    denominator goes up with them. Asserting equality is both true and a far
    stronger statement -- an implementation that weighted or normalised wrongly
    would still pass a `>`.
    """
    t = np.array([1.0, 2.0, 9.0, 9.0, 9.0])
    e = np.array([0, 1, 1, 1, 1])
    p = np.full(5, 0.4)
    with_censoring = H.brier(p, t, e, 5.0)
    clean = H.brier(p[1:], t[1:], e[1:], 5.0)
    assert abs(with_censoring - clean) < 1e-12
    assert abs(with_censoring - 0.21) < 1e-12      # worked by hand


def test_brier_is_zero_for_a_perfect_prediction():
    t = np.array([1.0, 2.0, 9.0, 9.0])
    e = np.array([1, 1, 1, 1])
    p = np.array([1.0, 1.0, 0.0, 0.0])
    assert H.brier(p, t, e, 5.0) == 0.0


def test_integrated_brier_of_a_constant_curve_is_that_brier():
    """Same prediction at every grid point: the integral is the point value."""
    rng = np.random.default_rng(7)
    n = 60
    t = rng.exponential(4.0, n) * YEAR
    e = rng.random(n) < 0.7
    grid = np.array([1.0, 2.0, 3.0]) * YEAR
    P = np.repeat(np.full((n, 1), 0.3), 3, axis=1)
    ibs = H.integrated_brier(P, t, e, grid)
    each = [H.brier(P[:, j], t, e, g) for j, g in enumerate(grid)]
    assert min(each) - 1e-9 <= ibs <= max(each) + 1e-9


def test_integrated_brier_rejects_a_mismatched_grid():
    n = 10
    P = np.zeros((n, 2))
    try:
        H.integrated_brier(P, np.ones(n), np.ones(n, bool), [1.0, 2.0, 3.0])
    except ValueError:
        return
    raise AssertionError("a grid that does not match P must raise")


# ---- splitting -------------------------------------------------------------
#
# `repeated_cv`, `interval`, `summarise` and `separates` were tested here until
# 2026-08-12 and are gone with the reporting mode that used them. `folds` is
# not: it draws the inner early-stopping split every arm carves out of its
# training rows, and `eval_kfre.choose_ridge` draws the ridge grid's folds with
# it. Both are fitting, and both are still live.

def test_folds_are_stratified_on_event():
    """Every fold carries events, which is the reason the splitter is stratified."""
    e = np.array([True] * 10 + [False] * 90)
    parts = H.folds(e, 5, seed=0)
    assert sum(len(p) for p in parts) == 100
    assert len(set(np.concatenate(parts))) == 100
    for p in parts:
        assert e[p].sum() == 2


def test_brier_refuses_a_rank_score():
    """A cumulative hazard is a fine risk score and not a probability.

    This exists because the first step 4.3 run reported "Brier scores" of 269
    and 385: the forest's ensemble mortality and a Cox linear predictor went
    through `brier` unchallenged. They were caught only because they were
    large. A score that happened to sit near [0, 1] would have produced a
    plausible number in the same table as four correct ones.
    """
    t = np.array([1.0, 2.0, 9.0])
    e = np.array([1, 1, 0])
    try:
        H.brier(np.array([0.2, 3.5, 0.9]), t, e, 5.0)
    except ValueError as exc:
        assert "probability" in str(exc)
        return
    raise AssertionError("a rank score must be refused, not scored")


def test_default_metrics_can_drop_the_brier_for_a_rank_score():
    """An arm that only emits an ordering still gets its four rank metrics."""
    assert "brier_5yr" in H.default_metrics()
    assert "brier_5yr" not in H.default_metrics(probability=False)
    assert "harrell_c" in H.default_metrics(probability=False)


def test_linear_predictor_survives_a_risk_of_exactly_zero():
    """A predicted risk of 0.0 must not become -inf.

    Added 2026-08-10, from a real result rather than from imagination: the
    step 4.1 hazard head is a product of ten conditional survivals, that
    product reaches 1.0 in float32, and one resulting -inf turned the
    calibration slope for a whole 75-patient cohort into NaN. No Cox or KFRE
    arm could reach exactly zero, which is why the lower clip was never
    needed before.
    """
    lp = H.linear_predictor(np.array([0.0, 0.25, 1.0]))
    assert np.isfinite(lp).all(), lp
    assert lp[0] < lp[1] < lp[2]


def test_linear_predictor_survives_a_float32_risk_of_exactly_zero():
    """The dtype the arms actually hand in, which is where the first fix failed.

    In float32 the clip's own bound, 1.0 - 1e-12, rounds back to 1.0 -- so a
    fix tested only in float64 passes its test and changes nothing in the run.
    Every arm emits float32 straight off its head.
    """
    lp = H.linear_predictor(np.array([0.0, 0.25, 1.0], dtype=np.float32))
    assert np.isfinite(lp).all(), lp


def test_linear_predictor_leaves_ordinary_risks_alone():
    """The clip binds at the endpoints only, so no existing arm's number moves."""
    p = np.array([1e-6, 0.01, 0.3, 0.75, 0.999])
    assert np.allclose(H.linear_predictor(p),
                       np.log(-np.log(1.0 - p)), rtol=0, atol=1e-12)
