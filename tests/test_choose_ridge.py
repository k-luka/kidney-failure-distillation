"""The ridge selector, against the failure that made it worth changing.

`choose_ridge` used to score folds by C-index on the linear
predictor. C-index is scale-free: multiply every score by a common factor and
no pair changes order. So a penalty that shrank the whole spread of predicted
risk toward the mean cost the selector nothing, and in the eighteen-fit sweep
three arms chose ridge=1.0 and came back with calibration slopes near 2.1 --
coefficients reporting the penalty rather than the population.

The first test here is the defect itself, stated as a property of the metrics
rather than of any fit: shrink every score toward the mean and C must not move
at all, while the held-out partial likelihood must get worse. That is the
whole argument for the change, and if it ever stops holding the change was
wrong.

The second is the sharper version, and it is why the criterion had to be
replaced rather than tuned: with one covariate the fitted score is w*x with
w > 0 at every penalty, so every candidate induces the SAME ordering and C is
identical across the entire grid to sixteen digits. `max` then returned
whichever candidate the config listed first. That is not a weak preference, it
is no preference at all -- which is also why the grid's C-index spread is
printed in the run and why the selector keeps carrying C along.
"""

import numpy as np
import pytest

from spie.config import YEAR, load_config
from spie.evaluate import eval_kfre as K
from spie.evaluate.harness import c_index


def cohort(n=600, beta=1.5, seed=0):
    """Exponential survival whose log-hazard is a single strong covariate.

    Strong on purpose: the point of the tests below is that a large penalty
    destroys real signal, which requires there to be real signal to destroy.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 1))
    rate = np.exp(beta * x[:, 0]) / (6 * YEAR)
    t_event = rng.exponential(1 / rate)
    t_censor = rng.uniform(0, 8 * YEAR, size=n)
    t = np.minimum(t_event, t_censor)
    e = t_event <= t_censor
    return x, t, e


def cfg_with(**over):
    return load_config("kfre", [f"{k}={v}" for k, v in over.items()])


def pll(score, t, e):
    """The criterion itself, on one set of held-out rows."""
    import jax.numpy as jnp
    o = np.argsort(-t)
    return float(K.cox_nll_scores(jnp.asarray(score[o]),
                                  jnp.asarray(e[o], float)))


def test_c_index_cannot_see_uniform_shrinkage_but_the_likelihood_can():
    """The defect, as a property of the two metrics. No fitting involved.

    `s` is a well-scaled score; `s/4` is the same ranking with the spread
    squeezed, which is what a heavy ridge produces. C must be identical to the
    digit. The partial likelihood must get strictly worse, because it asks how
    much probability the model put on the patient who actually failed, and
    squeezing the score gaps drives every risk set toward a uniform 1/n.
    """
    x, t, e = cohort()
    s = 1.5 * x[:, 0]

    assert c_index(s, t, e) == pytest.approx(c_index(s / 4, t, e))
    assert pll(s / 4, t, e) > pll(s, t, e)


def test_the_criterion_actually_separates_the_penalty_grid():
    """The selector must be able to tell its candidates apart.

    This is the test the old criterion could not pass, and it fails in the
    most complete way available: with one covariate every candidate induces
    the same ordering, so C-index is the same across the whole grid and `max`
    was choosing on list order. The assertion is therefore that the spread
    across candidates is large rather than zero -- a metric that cannot
    separate them cannot be selecting on them.
    """
    x, t, e = cohort()
    cfg = cfg_with(ridge="cv", ridge_grid="[0.001,0.01,0.1,1.0,10.0,100.0]",
                   ridge_folds=5)
    chosen, table = K.choose_ridge(x, t, e, cfg)
    by_ridge = {r: m for r, m, _, _, _ in table}
    cs = [c for *_, c in table]

    assert max(by_ridge.values()) - min(by_ridge.values()) > 0.05
    assert max(cs) - min(cs) < 0.01          # C still cannot tell them apart
    assert chosen < 10.0
    assert by_ridge[100.0] > by_ridge[chosen]
    # the winner is the MINIMUM: this is a NEGATIVE log-likelihood. A sign
    # error here is silent -- it would return the most-penalised fit in the
    # grid, which is exactly the bug being fixed.
    assert chosen == min(table, key=lambda r: r[1])[0]


def test_the_table_carries_the_c_index_it_replaced():
    """Five fields per row, the last being C. It rides along so the report can
    show that it did not discriminate between candidates, and because
    `eval_tabular` unpacks the same shape -- the two readers disagreeing about
    the width of this tuple is a crash that already happened once."""
    x, t, e = cohort()
    chosen, table = K.choose_ridge(x, t, e, cfg_with(ridge="cv"))
    assert all(len(row) == 5 for row in table)
    assert all(np.isfinite(row[4]) for row in table)


def test_a_pinned_ridge_skips_the_search_entirely():
    """A number pins it, which is what a sensitivity run wants, and then there
    is no table to report because no search happened."""
    x, t, e = cohort()
    chosen, table = K.choose_ridge(x, t, e, cfg_with(ridge=0.1))
    assert chosen == 0.1 and table == []
