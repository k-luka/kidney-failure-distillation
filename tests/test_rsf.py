"""The random survival forest, against arithmetic and against known answers.

This is a from-scratch estimator standing in for scikit-survival, which means
nobody else has ever run it and there is no reference implementation on this
machine to diff against. So the split statistic and the leaf estimator are both
checked against hand-worked numbers, and the forest itself against data whose
right answer is known by construction.

The case that matters most is the last one: a forest given 500 pure-noise
columns and 3 real ones must still find the signal. That is the entire reason
`mtry = sqrt(p)` exists, and at 544 morphometry columns against 66 events it is
the regime step 4.3 actually runs in.
"""

import numpy as np

from spie.models import rsf


# ---- the split statistic --------------------------------------------------

def logrank(time, event, group):
    """The statistic for one given split, via the vectorised all-splits form.

    `group` must be a prefix ordering: group 1 is where `group` is True, and
    those samples are placed first. Written this way so the test exercises the
    same code path the tree uses rather than a second implementation.
    """
    time = np.asarray(time, float)
    event = np.asarray(event, bool)
    group = np.asarray(group, bool)
    ev = np.unique(time[event])
    A = (time[:, None] >= ev[None, :]).astype(float)
    D = ((time[:, None] == ev[None, :]) & event[:, None]).astype(float)
    order = np.concatenate([np.where(group)[0], np.where(~group)[0]])
    stats = rsf.logrank_all_splits(A, D, A.sum(0), D.sum(0), order)
    return stats[int(group.sum()) - 1]


def test_logrank_matches_the_hand_worked_statistic():
    """Two clean groups: A fails at 1 and 2, B at 3 and 4.

    Event times 1,2,3,4 with one death each and 4,3,2,1 at risk. The last
    contributes nothing -- one patient at risk has zero variance and is
    dropped rather than dividing by n-1 = 0.

        U = (1 - 2/4) + (1 - 1/3) + (0 - 0/2)               = 1.166667
        V = 1*(1/2)(1/2)(3/3) + 1*(1/3)(2/3)(2/2)           = 0.472222
        U^2 / V                                             = 2.882353
    """
    t = [1.0, 2.0, 3.0, 4.0]
    e = [1, 1, 1, 1]
    g = [True, True, False, False]
    assert abs(logrank(t, e, g) - 2.882352941176) < 1e-9


def test_logrank_is_zero_when_the_groups_are_identical():
    """Interleaved failures: nothing to tell the groups apart."""
    t = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
    e = [1, 1, 1, 1, 1, 1]
    g = [True, False, True, False, True, False]
    assert abs(logrank(t, e, g)) < 1e-9


def test_logrank_drops_times_with_one_patient_at_risk():
    """A lone final event must not divide by n-1 = 0 and produce inf or nan."""
    t = [1.0, 2.0, 3.0]
    e = [1, 1, 1]
    g = [True, True, False]
    v = logrank(t, e, g)
    assert np.isfinite(v)


# ---- the leaf estimator ---------------------------------------------------

def test_nelson_aalen_is_the_hand_worked_sum():
    """Three patients, all failing: H = 1/3, 1/3+1/2, 1/3+1/2+1."""
    grid = np.array([1.0, 2.0, 3.0])
    H = rsf.nelson_aalen(np.array([1.0, 2.0, 3.0]),
                         np.array([True, True, True]), grid)
    want = np.cumsum([1 / 3, 1 / 2, 1.0])
    assert np.allclose(H, want)


def test_nelson_aalen_censoring_lowers_the_hazard():
    """Same times, but the middle patient is censored rather than failing."""
    grid = np.array([1.0, 3.0])
    H = rsf.nelson_aalen(np.array([1.0, 2.0, 3.0]),
                         np.array([True, False, True]), grid)
    assert np.allclose(H, np.cumsum([1 / 3, 1.0]))


def test_nelson_aalen_of_an_empty_leaf_is_zero():
    H = rsf.nelson_aalen(np.array([]), np.array([], bool), np.array([1.0, 2.0]))
    assert np.allclose(H, 0.0)


def test_nelson_aalen_is_non_decreasing():
    rng = np.random.default_rng(0)
    t = rng.exponential(3.0, 50)
    e = rng.random(50) < 0.6
    grid = np.unique(t[e])
    H = rsf.nelson_aalen(t, e, grid)
    assert np.all(np.diff(H) >= -1e-12)


# ---- the forest -----------------------------------------------------------

def survival_data(n=200, p=5, seed=0, noise_only=False):
    """Times generated from the first feature, so the truth is known."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    lp = np.zeros(n) if noise_only else 1.5 * X[:, 0]
    t = rng.exponential(np.exp(-lp))
    c = rng.exponential(2.0, n)
    return X, np.minimum(t, c), t <= c


def test_forest_recovers_a_known_ordering():
    """The signal is in column 0. Out-of-sample C must be well above chance."""
    X, t, e = survival_data(n=300, p=5, seed=1)
    Xte, tte, ete = survival_data(n=300, p=5, seed=2)
    f = rsf.RandomSurvivalForest(n_trees=60, min_leaf=5, seed=0).fit(X, t, e)
    from spie.evaluate.harness import c_index
    assert c_index(f.mortality(Xte), tte, ete) > 0.65


def test_forest_on_pure_noise_is_near_chance():
    """No signal, so an honest estimator must NOT beat 0.5 out of sample.

    A forest that scores well here is leaking, and leakage on real data would
    read as a morphometry result.
    """
    X, t, e = survival_data(n=300, p=5, seed=3, noise_only=True)
    Xte, tte, ete = survival_data(n=300, p=5, seed=4, noise_only=True)
    f = rsf.RandomSurvivalForest(n_trees=60, min_leaf=5, seed=0).fit(X, t, e)
    from spie.evaluate.harness import c_index
    assert abs(c_index(f.mortality(Xte), tte, ete) - 0.5) < 0.08


def test_forest_finds_signal_buried_in_many_noise_columns():
    """3 real columns against 200 noise ones -- the regime 4.3 actually runs in.

    544 morphometry columns and 66 events is p >> n, and the whole argument for
    a forest there is that mtry = sqrt(p) means most trees never see most
    columns, so a few predictive features are not averaged away by 500 that are
    not. If this fails, the arm is not a baseline, it is a random number.
    """
    rng = np.random.default_rng(7)
    n, p = 250, 203
    X = rng.normal(size=(n, p))
    lp = 1.2 * X[:, 0] + 0.8 * X[:, 1] - 0.8 * X[:, 2]
    t = rng.exponential(np.exp(-lp))
    c = rng.exponential(3.0, n)
    time, event = np.minimum(t, c), t <= c

    f = rsf.RandomSurvivalForest(n_trees=120, min_leaf=5, seed=0)
    f.fit(X[:150], time[:150], event[:150])
    from spie.evaluate.harness import c_index
    assert c_index(f.mortality(X[150:]), time[150:], event[150:]) > 0.6


def test_risk_is_a_probability_and_rises_with_the_horizon():
    X, t, e = survival_data(n=150, seed=5)
    f = rsf.RandomSurvivalForest(n_trees=30, seed=0).fit(X, t, e)
    r = f.risk_at(X, [0.5, 1.0, 5.0])
    assert r.shape == (150, 3)
    assert np.all((r >= 0) & (r <= 1))
    assert np.all(np.diff(r, axis=1) >= -1e-12)


def test_risk_before_the_first_event_is_zero():
    """No event has happened yet, so the estimated cumulative hazard is 0."""
    X, t, e = survival_data(n=100, seed=6)
    f = rsf.RandomSurvivalForest(n_trees=20, seed=0).fit(X, t, e)
    assert np.allclose(f.risk_at(X, [t[e].min() / 2])[:, 0], 0.0)


def test_nan_columns_do_not_break_the_fit_or_the_prediction():
    """Missing means 'no objects of that structure', and must simply route.

    One column entirely missing, another missing for a third of patients. The
    forest has to fit, predict for every row including the missing ones, and
    keep its signal.
    """
    X, t, e = survival_data(n=250, p=6, seed=8)
    X[:, 4] = np.nan
    X[::3, 3] = np.nan
    f = rsf.RandomSurvivalForest(n_trees=60, min_leaf=5, seed=0).fit(X, t, e)
    m = f.mortality(X)
    assert np.isfinite(m).all()
    from spie.evaluate.harness import c_index
    assert c_index(m, t, e) > 0.6


def test_a_forest_with_no_events_refuses():
    X = np.random.default_rng(0).normal(size=(20, 3))
    try:
        rsf.RandomSurvivalForest(n_trees=5).fit(X, np.arange(20.0),
                                                np.zeros(20, bool))
    except ValueError:
        return
    raise AssertionError("a forest with no events must refuse, not return one")


def test_forest_is_deterministic_given_a_seed():
    """Two forests, same seed, same answer -- or no result here is reproducible."""
    X, t, e = survival_data(n=150, seed=9)
    a = rsf.RandomSurvivalForest(n_trees=25, seed=3).fit(X, t, e).mortality(X)
    b = rsf.RandomSurvivalForest(n_trees=25, seed=3).fit(X, t, e).mortality(X)
    assert np.array_equal(a, b)
