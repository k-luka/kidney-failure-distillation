"""The two incidence estimators, against cases whose answer is arithmetic.

This file exists because the number it is checking is the one that decides
whether stage 3's calibration finding survives as written. An Aalen-Johansen
implementation that is quietly wrong produces a plausible correction to a
headline result, which is the worst kind of wrong to be.

So every case here is small enough to work by hand, and the last one is the
property that matters: with no deaths the two estimators must agree exactly,
and with deaths the KM one must come out HIGHER. If that inequality ever flips,
the correction is being applied backwards.
"""

import numpy as np
import pandas as pd

from spie.evaluate import competing_death as cd


def cif(t, cause, horizons):
    return cd.incidence(np.array(t, float), np.array(cause, int), horizons)


def test_no_censoring_no_death_is_the_empirical_fraction():
    """Four patients, two fail by t=10. Both estimators must say 0.5."""
    km, aj = cif([1, 2, 20, 20], [1, 1, 0, 0], [10.0])
    assert km[0] == 0.5
    assert aj[0] == 0.5


def test_km_with_censoring_is_the_hand_worked_product():
    """n=4, a failure at 1, a censor at 2, a failure at 3.

    S = (1 - 1/4)(1 - 1/2) = 0.375, so incidence is 0.625. The censor at 2
    leaves the risk set without contributing an event, which is the only thing
    KM does that a raw fraction does not.
    """
    km, _ = cif([1, 2, 3, 9], [1, 0, 1, 0], [5.0])
    assert abs(km[0] - 0.625) < 1e-12


def test_death_is_censoring_for_km_and_removal_for_aj():
    """The same four patients, with the t=2 exit being a DEATH rather than a censor.

    KM cannot tell the difference and still says 0.625. Aalen-Johansen can: the
    failure at t=3 is weighted by the probability of having escaped BOTH causes
    up to then. Three patients are at risk at t=2 and one dies, so that
    probability is (1 - 1/4)(1 - 1/3) = 1/2 rather than 3/4, and

        CIF = 1/4 + (1/2)(1/2) = 0.5

    against KM's 0.625. That gap is the whole correction this module measures.

    My first version of this case wrote the t=2 drop as 1/4 rather than 1/3 --
    dividing by the ORIGINAL n instead of the number still at risk. It is the
    same off-by-one that `test_censoring_survival_is_the_hand_worked_product`
    exists for, and it is worth two tests because it lands on a headline number
    while looking like arithmetic nobody needs to check.
    """
    km, aj = cif([1, 2, 3, 9], [1, 2, 1, 0], [5.0])
    assert abs(km[0] - 0.625) < 1e-12
    assert abs(aj[0] - 0.5) < 1e-12


def test_km_never_below_aj_when_deaths_exist():
    """The direction of the correction, on random data rather than a worked case.

    KM treating a dead patient as still-at-risk can only inflate the estimated
    incidence of the cause it is estimating. If a run ever shows the opposite,
    the estimator is wrong and not the data.
    """
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = 200
        t = rng.exponential(3.0, n)
        cause = rng.choice([0, 1, 2], n, p=[0.4, 0.3, 0.3])
        km, aj = cif(t, cause, [1.0, 3.0, 5.0])
        assert all(k >= a - 1e-12 for k, a in zip(km, aj))


def test_identical_without_deaths():
    """No cause-2 anywhere: the correction must be exactly zero, not merely small."""
    rng = np.random.default_rng(1)
    t = rng.exponential(3.0, 300)
    cause = rng.choice([0, 1], 300)
    km, aj = cif(t, cause, [1.0, 2.0, 5.0])
    assert all(abs(k - a) < 1e-12 for k, a in zip(km, aj))


def test_horizon_before_any_event_is_zero():
    """A horizon earlier than the first event returns 0 rather than the final value."""
    km, aj = cif([4, 5, 6], [1, 1, 1], [1.0, 10.0])
    assert km[0] == 0.0 and aj[0] == 0.0
    assert km[1] == 1.0 and aj[1] == 1.0


def test_observed_flags_a_death_before_the_last_encounter():
    """A death dated before the last encounter is an inconsistency, and is counted.

    It is NOT silently used as the follow-up time: `observed` takes the later of
    the two, so a bad date cannot shorten a patient's follow-up. The same
    treatment `convert_structured` gives a negative follow-up.
    """
    d = pd.DataFrame({
        "anchor_date": pd.to_datetime(["2015-01-01"] * 3),
        "time_days": [1000.0, 500.0, 800.0],
        "event": [0, 0, 1],
        "death_date": pd.to_datetime(["2016-01-01", "2017-01-01", None]),
    })
    out = cd.observed(d.copy())
    assert list(out.cause) == [2, 2, 1]
    # patient 0 died at ~365d but was seen at 1000d: follow-up stays 1000
    assert out.t_ext.iloc[0] == 1000.0
    # patient 1 died at ~731d having last been seen at 500d: follow-up extends
    assert out.t_ext.iloc[1] > 700
    assert out.attrs["died_before_last_encounter"] == 1
    assert out.attrs["died"] == 2
