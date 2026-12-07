"""The hazard head, checked against cases whose answer is known without it.

Most of these are the label grid: hand-worked patients whose (y, mask) can be
read off the definition, because that grid is where a survival model is most
easily made to lie to itself and the mistake is invisible downstream.

The last two are about what the masking does and does not buy, and they exist
because my first version of this file asserted something false. It claimed the
masked estimator recovers the true hazard exactly. It does not, and the reason
is the finding that set the bin width: a patient censored inside a bin is
dropped from it, failures inside a bin are censored less often than survivors of
it, so the retained rows over-represent failures. The estimator is biased
upward, and the bias shrinks with bin width. Those are the two things tested
here -- that masking removes the large error, and that narrower bins remove most
of what is left.
"""

import jax.numpy as jnp
import numpy as np

from spie.models import hazard

DAY = hazard.YEAR_DAYS
TWO, FIVE = 2 * DAY, 5 * DAY
W = hazard.BIN_WIDTH_YEARS * DAY          # one bin, in days


def test_reported_horizons_are_bin_boundaries():
    """The whole point of the binning choice: 2 and 5 years are emitted."""
    ends = [hi for _, hi in hazard.EDGES]
    assert any(abs(e - TWO) < 1e-6 for e in ends)
    assert any(abs(e - FIVE) < 1e-6 for e in ends)
    assert hazard.EDGES[hazard.HORIZON_BIN[2.0]][1] == TWO
    assert hazard.EDGES[hazard.HORIZON_BIN[5.0]][1] == FIVE


def test_failure_in_the_first_bin():
    y, m = hazard.targets([W / 2], [True])
    assert y[0, 0] == 1.0 and m[0, 0] == 1.0
    # every later bin is MASKED, not labelled zero: after failing, the patient
    # has no later outcome to be right or wrong about
    assert m[0, 1:].sum() == 0.0
    assert y[0, 1:].sum() == 0.0


def test_failure_in_a_middle_bin():
    y, m = hazard.targets([W * 2.5], [True])
    assert list(y[0, :4]) == [0.0, 0.0, 1.0, 0.0]
    assert list(m[0, :4]) == [1.0, 1.0, 1.0, 0.0]


def test_survivor_past_five_years():
    y, m = hazard.targets([FIVE + 10], [False])
    assert y[0].sum() == 0.0
    assert m[0].sum() == hazard.N_BINS, "a full survivor determines every bin"


def test_censored_inside_the_first_bin_teaches_nothing():
    y, m = hazard.targets([W / 2], [False])
    assert m[0].sum() == 0.0, "a censored patient must not become a survivor"


def test_censored_later_still_teaches_the_bins_it_completed():
    y, m = hazard.targets([W * 2.5], [False])
    assert list(m[0, :4]) == [1.0, 1.0, 0.0, 0.0]
    assert y[0].sum() == 0.0


def test_failure_exactly_on_a_boundary_falls_in_the_later_bin():
    # bins are [a, b), so t == W is the second bin's first instant. Stated as a
    # test because an off-by-one here moves events between reported numbers.
    y, _ = hazard.targets([W], [True])
    assert list(y[0, :2]) == [0.0, 1.0]


def test_survival_is_the_running_product():
    logits = jnp.zeros((1, hazard.N_BINS))     # hazard 0.5 in every bin
    s = np.asarray(hazard.survival(logits))
    assert np.allclose(s[0], 0.5 ** np.arange(1, hazard.N_BINS + 1))
    r2, r5 = hazard.risks(logits)
    assert np.isclose(r2[0], 1 - 0.5 ** (hazard.HORIZON_BIN[2.0] + 1))
    assert np.isclose(r5[0], 1 - 0.5 ** (hazard.HORIZON_BIN[5.0] + 1))


# ---- what the masking is worth, and what it is not ------------------------

def _cohort(n=200_000, rate=0.12, censor=0.35, seed=0):
    """Exponential failure, INDEPENDENT exponential censoring."""
    rng = np.random.default_rng(seed)
    t = rng.exponential(DAY / rate, n)
    c = rng.exponential(DAY / censor, n)
    return np.minimum(t, c), t <= c, rate


def _fitted_risk_at(time, event, horizon_years):
    """Intercept-only fit: the masked hazards are the masked event rates."""
    y, m = hazard.targets(time, event)
    h = (y * m).sum(0) / np.maximum(m.sum(0), 1)
    surv = np.cumprod(1 - h)
    return 1 - surv[hazard.HORIZON_BIN[horizon_years]]


def test_masking_removes_the_large_error():
    """Without the mask, censored patients become survivors and risk collapses."""
    time, event, rate = _cohort()
    true2 = 1 - np.exp(-(rate / DAY) * TWO)

    masked = _fitted_risk_at(time, event, 2.0)
    # the naive alternative: every censored patient counted as a survivor
    y, _ = hazard.targets(time, event)
    naive = 1 - np.prod(1 - y.mean(0)[: hazard.HORIZON_BIN[2.0] + 1])

    assert abs(naive - true2) > 0.05, (naive, true2)
    assert abs(masked - true2) < abs(naive - true2) / 2, (masked, naive, true2)


def test_the_residual_bias_is_upward_and_small_at_this_bin_width():
    """The limitation the module docstring states, asserted rather than assumed.

    Within-bin censoring leaves an upward bias. At half-year bins it should be
    small and positive; if it ever goes negative or exceeds 0.03 the binning
    argument in `hazard.py` no longer describes the code.
    """
    time, event, rate = _cohort()
    true2 = 1 - np.exp(-(rate / DAY) * TWO)
    err = _fitted_risk_at(time, event, 2.0) - true2
    assert 0.0 < err < 0.03, err


# ---- the distillation term -------------------------------------------------
#
# Shared by the tissue students and by the morphometry student, so it is tested
# here rather than in either of them.

def test_distil_is_zero_when_the_student_matches_the_teacher():
    """A student emitting the teacher's own risks owes nothing."""
    rng = np.random.default_rng(0)
    logits = jnp.asarray(rng.normal(-2, 1, size=(40, hazard.N_BINS)))
    r2, r5 = hazard.risks(logits)
    assert float(hazard.distil(logits, r2, r5)) < 1e-9


def test_distil_grows_with_the_gap():
    """Monotone in the disagreement, in the direction that makes it a loss."""
    logits = jnp.full((10, hazard.N_BINS), -2.0)
    r2, r5 = hazard.risks(logits)
    near = float(hazard.distil(logits, r2 * 1.5, r5 * 1.5))
    far = float(hazard.distil(logits, r2 * 4.0, r5 * 4.0))
    assert 0 < near < far, (near, far)


def test_distil_supervises_rows_the_outcome_loss_masks_out():
    """THE MECHANISM, and the reason distillation can add anything at 296
    biopsies: the teacher emits a number for every patient, including the ones
    whose horizon status is unknown -- exactly the rows a direct-supervision
    loss has to drop.

    One patient, censored at 100 days. `targets` masks every bin, so the
    outcome loss is identically zero and carries no gradient. The distillation
    term is not zero.
    """
    time, event = np.array([100.0]), np.array([False])
    y, mask = hazard.targets(time, event)
    assert mask.sum() == 0.0, "this row is meant to be fully masked"

    logits = jnp.full((1, hazard.N_BINS), -2.0)
    assert float(hazard.loss(logits, y, mask)) == 0.0
    assert float(hazard.distil(logits, np.array([0.4]), np.array([0.6]))) > 0.1


def test_distil_stays_finite_at_the_extremes():
    """A risk of exactly 0 or 1 is a log of zero in cloglog space, and one such
    row turns the whole loss into nan.

    This failed when written, which is why it is here. The clip's upper bound
    was `1 - 1e-9`, which rounds to exactly 1.0 in float32 and so guarded
    nothing at the end it was written for. Both sides go through the transform,
    so it applies to a confident PREDICTION as much as to a teacher target --
    and two committed arms hold a predicted 2-year risk of exactly 0.
    """
    logits = jnp.full((2, hazard.N_BINS), -2.0)
    v = float(hazard.distil(logits, np.array([0.0, 1.0]), np.array([0.0, 1.0])))
    assert np.isfinite(v), v

    # the prediction side: hazard logits low enough that survival is 1.0 in
    # float32, against an ordinary target
    confident = jnp.full((1, hazard.N_BINS), -40.0)
    assert hazard.risks(confident)[0][0] == 0.0, "not the case being tested"
    w = float(hazard.distil(confident, np.array([0.2]), np.array([0.3])))
    assert np.isfinite(w), w
