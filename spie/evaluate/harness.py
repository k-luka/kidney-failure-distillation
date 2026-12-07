"""Step 4.2 -- the evaluation harness, built before the arms rather than after.

At 296 biopsies and 97 events a 0.02 difference in C-index is noise. An arm
reported as a point estimate therefore cannot be compared to anything, and if
the harness arrives after the arms what we get is a stack of incomparable point
estimates. This is the same argument that put the 70/30 split in charge of
judging the refits, applied one level up.

**One implementation per metric, shared by every arm.** Step 4.1 fixed one
survival head across morphometry, embeddings and the EHR so the arms would be
comparable. A second copy of a C-index would undo that quietly: two functions
that disagree about how to break ties, or about who is dropped at a horizon,
produce two numbers that look like a modelling result. So the metrics
`eval_kfre` already shipped are MOVED here rather than reimplemented, and
`eval_kfre` imports them. The check that the move changed nothing is that
`eval-kfre` still reproduces the committed `output/kfre_metrics.csv`.

**What is new here, and why each earns its place.**

`censoring_survival`  the reverse Kaplan-Meier, G(t) = P(C > t). Everything
                      below is built on it. It is the thing that makes a
                      censored patient count for something rather than
                      disappear.
`uno_c`               Harrell's C is biased by the censoring distribution --
                      it weights pairs by how long people happened to be
                      followed, and our two sites have visibly different
                      follow-up. Uno's C inverse-weights by G and is the
                      version that survives a reviewer who knows this.
`brier` / `integrated_brier`
                      discrimination says the ranking is right; the Brier score
                      says the VALUE is right, and stage 3 established that the
                      value is what this paper turns on. IPCW because dropping
                      the censored is exactly the bias step 4.1's bin width was
                      chosen to avoid.
**WHERE THE INTERVALS COME FROM, since they are not here.** This module carried
`repeated_cv` and a percentile interval over repeats until 2026-08-12. Nothing
it produced went on a table -- only held-out numbers are reported (DECIDED
2026-08-11) -- so it was the expensive part of three stages in service of a
diagnostic, and it is gone. Every reported interval is now
`spie.evaluate.paired_bootstrap`, which resamples the held-out biopsies paired
across arms and resamples the fit seeds, so it carries both noise components
of the number the table actually prints.

`folds` stays and is not a leftover: it draws the inner early-stopping split
every arm carves out of its training rows, and `eval_kfre.choose_ridge` draws
the ridge-selection folds with it. Both are model fitting, not reporting.
"""

from __future__ import annotations

import numpy as np

from spie.config import YEAR


# ---- seeds ----------------------------------------------------------------

def seeds(cfg):
    """The seeds an arm fits, from `seeds: "101,202,303"`.

    HERE rather than in each evaluator, for the same reason the metrics are
    here. On 2026-08-11 `eval_student` parsed its own `seeds` list and fitted
    three, while `eval_mlp` and `eval_image` each read a scalar `seed: 42` and
    fitted one -- and rows from all three went into one table. The mismatch was
    invisible in the output: nothing printed said how many fits a row averaged.

    It was never a validity problem. The development/validation split is drawn
    once, at `cohort.seed`, and frozen as a column in `data/labels.csv` that
    every arm filters and none redraws; this seed reaches parameter
    initialisation, the inner early-stopping fold and minibatch order. But a
    table whose halves are a single draw and a mean of three is a table with an
    asymmetry in it, and the asymmetry was worst on the smallest difference.

    One parse, one spelling, one place to change it.
    """
    raw = str(cfg.seeds)
    try:
        out = [int(s) for s in raw.split(",") if s.strip() != ""]
    except ValueError:
        raise SystemExit(f"seeds must be a comma-separated list of integers, "
                         f"not {raw!r}") from None
    if not out:
        raise SystemExit("seeds is empty; at least one seed is needed")
    if len(set(out)) != len(out):
        raise SystemExit(f"seeds has a repeat: {out}. Every seed is one fit and "
                         f"the reported row is their mean, so a repeated seed "
                         f"silently weights one fit twice.")
    return out


# ---- splitting ------------------------------------------------------------

def folds(event, k, seed):
    """k index arrays, stratified on event.

    Stratified because events are the scarce thing: an unstratified fold at
    this size can come out with two events in it, and a C-index over two events
    is noise being used to pick a hyperparameter.
    """
    rng = np.random.default_rng(seed)
    out = [[] for _ in range(k)]
    for value in (True, False):
        idx = np.where(event == value)[0]
        for j, i in enumerate(rng.permutation(idx)):
            out[j % k].append(i)
    return [np.asarray(sorted(f)) for f in out]


# ---- the censoring distribution -------------------------------------------

class Censoring:
    """G(t) = P(C > t), estimated by Kaplan-Meier with censoring as the event.

    Every IPCW quantity below divides by this, so it gets its own object rather
    than being recomputed three times with three slightly different tie
    conventions.

    `at(x)` is right-continuous -- the product over censoring times <= x.
    `before(x)` is the left limit G(x-), the product over times STRICTLY less
    than x. The distinction is not pedantry: a patient who fails at exactly a
    time when others were censored must be weighted by the probability of
    having been followed UP TO their failure, not through it, and using the
    right-continuous value there divides by a G that already dropped on their
    account.

    **G can reach zero.** Past the last follow-up time the estimate is
    undefined, not small, and 1/G there is an arbitrarily large weight applied
    to one patient. `at`/`before` therefore floor at `eps` and every consumer
    is restricted to a horizon inside the observed follow-up.
    """

    def __init__(self, time, event, eps=1e-8):
        time = np.asarray(time, float)
        event = np.asarray(event).astype(bool)
        self.eps = eps
        ts = np.unique(time[~event])          # censoring times only
        g, out = 1.0, []
        for u in ts:
            n_at_risk = int((time >= u).sum())
            d = int(((time == u) & ~event).sum())
            if n_at_risk:
                g *= 1.0 - d / n_at_risk
            out.append(g)
        self.times = ts
        self.g = np.asarray(out, float)

    def _lookup(self, x, side):
        x = np.atleast_1d(np.asarray(x, float))
        # nobody censored: G is identically 1, and there is no array to index.
        # This is not a corner case to tolerate -- it is the case every
        # "IPCW collapses to the unweighted form" check runs on, and indexing
        # an empty array raised rather than returning 1.
        if not len(self.times):
            return np.ones_like(x)
        idx = np.searchsorted(self.times, x, side=side) - 1
        out = np.where(idx >= 0, self.g[np.clip(idx, 0, None)], 1.0)
        return np.maximum(out, self.eps)

    def at(self, x):
        """G(x): the product over censoring times <= x."""
        return self._lookup(x, "right")

    def before(self, x):
        """G(x-): the product over censoring times strictly < x."""
        return self._lookup(x, "left")


# ---- discrimination -------------------------------------------------------

def c_index(risk, time, event):
    """Harrell's C. Only pairs whose true order is known by censoring count."""
    num = den = 0.0
    for i in np.where(event)[0]:
        later = time > time[i]
        den += later.sum()
        num += (risk[later] < risk[i]).sum() + 0.5 * (risk[later] == risk[i]).sum()
    return num / den if den else np.nan


def uno_c(risk, time, event, tau=None, censoring=None):
    """Uno's C: the same pairs, weighted by 1/G(T_i-)^2.

    Harrell's C depends on the censoring distribution of the sample it is
    computed on, which means two sites with different follow-up produce two
    C-indices that are not on the same scale even for an identical model. Ours
    do differ -- the stage 3 tables report validation C of 0.889 at IU against
    0.841 at UF, and part of any such gap is follow-up rather than difficulty.
    Uno's estimator removes the dependence by weighting each usable pair by the
    inverse squared probability that the earlier patient was still uncensored
    when they failed.

    `tau` is a truncation time, and it is required in spirit even though it
    defaults: G is estimated worst exactly where the weights are largest, so an
    untruncated Uno's C can be dominated by the last two events in the data.
    Defaults to the largest event time, which is the most permissive defensible
    choice rather than a good one -- pass the reporting horizon.
    """
    time = np.asarray(time, float)
    event = np.asarray(event).astype(bool)
    risk = np.asarray(risk, float)
    if not event.any():
        return np.nan
    if tau is None:
        tau = time[event].max()
    G = censoring if censoring is not None else Censoring(time, event)

    num = den = 0.0
    for i in np.where(event & (time <= tau))[0]:
        w = 1.0 / float(G.before(time[i])[0]) ** 2
        later = time > time[i]
        if not later.any():
            continue
        den += w * later.sum()
        num += w * ((risk[later] < risk[i]).sum()
                    + 0.5 * (risk[later] == risk[i]).sum())
    return num / den if den else np.nan


# THE AUROC HORIZONS THE PAPER REPORTS, in one place, because a horizon that
# appears in a column name and nowhere else is how this project has twice
# scored a two-year AUC on a five-year risk.
#
# 1, 2 and 3 years, chosen from the denominators on the held-out 75 rather than
# from preference. Cases against controls: 14/53 at one year, 20/35 at two,
# 23/21 at three, 24/14 at four, 25/13 at five. Four years buys exactly ONE
# control over five, so it is the same dead column with a different label and
# both are out; three years is the most balanced split available.
#
# The five-year AUC is still computed as a diagnostic -- see `eval_kfre.score`
# -- and is on no table. `c_index`, `uno_c` and `brier_5yr` are unaffected by
# any of this: they rank on the five-year risk and always did.
AUC_HORIZONS = (1, 2, 3)

# Every horizon an arm has to be able to produce a number at: the AUROC ones
# plus the two with a published baseline survival, which are what calibration,
# calibration-in-the-large and Brier read. 5 is in here and not in
# `AUC_HORIZONS` for exactly that reason -- it is a horizon we report a VALUE
# at and no longer report a RANKING at.
RISK_HORIZONS = tuple(sorted(set(AUC_HORIZONS) | {2, 5}))


def rank_of(risk_by_horizon):
    """The `rank` mapping `eval_kfre.score` takes, from an arm's own risks.

    For any arm that predicts a risk at each horizon, the score it ranks by at
    h IS its risk at h, and this says so once instead of at three call sites.
    KFRE is the exception and has `eval_kfre.kfre_rank` for it.
    """
    return {h: risk_by_horizon[float(h)] for h in AUC_HORIZONS}


def cases_controls(time, event, years):
    """The two groups an AUC at `years` runs over, as masks over the rows.

    ONE derivation of the rule, because three places need it and they must not
    disagree: `auc_at` computes the statistic, `known_n` reports its
    denominator, and a caption reports the two group sizes separately. A
    five-year AUROC resting on 24 controls and one resting on 13 are different
    numbers to read, and a table that prints only their sum does not say which
    it is.
    """
    h = years * YEAR
    return event & (time <= h), time >= h


def auc_at(risk, time, event, years):
    """AUC among patients whose status at the horizon is known. Cases failed by
    it, controls were still followed at it; anyone censored earlier is dropped
    rather than counted as a control."""
    case, ctrl = cases_controls(time, event, years)
    if not case.any() or not ctrl.any():
        return np.nan
    a, b = risk[case], risk[ctrl]
    return ((a[:, None] > b).sum() + 0.5 * (a[:, None] == b).sum()) / (len(a) * len(b))


def known_n(time, event, years):
    """How many patients an AUC at this horizon is actually computed over.

    Anyone censored before the horizon has no known status at it and is in
    neither the case nor the control group. Reporting only the AUC hides that:
    a 5-year figure at UF rests on the minority followed that long, and the
    number of them is the difference between a result and a rumour.
    """
    case, ctrl = cases_controls(time, event, years)
    return int(case.sum() + ctrl.sum())


# ---- calibration and accuracy of the value --------------------------------

def km_failure(time, event, horizon):
    """Kaplan-Meier failure probability by `horizon`.

    The observed side of calibration-in-the-large has to come from KM rather
    than from a raw event count: a patient censored at 300 days is not a
    survivor at five years, and counting them as one would make every arm look
    over-predicting by exactly the amount of censoring in the data.
    """
    order = np.argsort(time)
    t, e = time[order], event[order]
    surv, at_risk = 1.0, len(t)
    for i in range(len(t)):
        if t[i] > horizon:
            break
        if e[i]:
            surv *= 1.0 - 1.0 / max(at_risk, 1)
        at_risk -= 1
    return 1.0 - surv


def linear_predictor(p5):
    """Recover a Cox linear predictor from a predicted 5-year risk.

    complementary log-log of predicted survival. Under a proportional-hazards
    model this equals the linear predictor plus a constant, and a calibration
    slope is a coefficient -- constants do not move it. Using this rather than
    the fitted score means the published arms, which have no fitted score of
    ours at all, are measured the same way as the refit arms instead of being
    left blank in the one column that would say whether Tangri's absolute
    risks hold here.

    BOTH ENDS ARE CLIPPED, and the lower one was added 2026-08-10 because an
    arm hit it. The upper clip protects p5 -> 1; without a lower one, a
    predicted risk of EXACTLY zero gives log(-log(1)) = log(0) = -inf, one
    -inf poisons the mean, and the calibration slope for the whole cohort
    comes back NaN. No Cox or KFRE arm reached exactly zero -- a Breslow
    baseline cannot -- but the step 4.1 hazard head can: it is a product of
    ten conditional survivals and in float32 that product reaches 1.0 outright
    for a patient the model is confident about. The clip binds only at the two
    endpoints, so no arm that was not already returning +-inf moves at all.

    THE CAST IS PART OF THE FIX, not tidiness. In float32 the expression
    `1.0 - 1e-12` rounds straight back to 1.0, so the clip is a no-op and the
    -inf survives it. The first version of this fix did not cast, passed its
    float64 unit test, and changed nothing in the run -- the arms hand in
    float32 straight off the head.
    """
    p5 = np.asarray(p5, dtype=np.float64)
    return np.log(-np.log(np.clip(1.0 - p5, 1e-12, 1.0 - 1e-12)))


def brier(p, time, event, horizon, censoring=None):
    """IPCW Brier score at one horizon: mean squared error of the RISK.

    Three groups, and the middle one is the whole point:

      failed by the horizon    contributes (1 - p)^2, weighted 1/G(T-)
      still followed past it   contributes p^2,       weighted 1/G(horizon)
      censored before it       contributes nothing, and is paid for by the
                               weights on the other two

    Dropping the censored and dividing by the rest is the alternative, and it
    is biased in the direction step 4.1's bin width was chosen to avoid: the
    patients who survive long enough to be counted are not a random sample of
    the patients who were at risk.

    Lower is better. A model predicting the marginal KM failure probability for
    everyone is the reference: beating that is the least any arm must do.

    **`p` must be a probability, and that is checked.** A C-index takes any
    monotone risk score -- a cumulative hazard, a Cox linear predictor, an
    ensemble mortality -- so it is easy to hand one of those to every metric in
    a loop and get a "Brier score" of 269 back. That happened on the first 4.3
    run: the forest's `mortality` and the Cox linear predictor went through
    here unchallenged and produced numbers that were obviously wrong only
    because they were large. A subtler score would have produced a plausible
    one. So this refuses rather than computing.
    """
    time = np.asarray(time, float)
    event = np.asarray(event).astype(bool)
    p = np.asarray(p, float)
    finite = p[np.isfinite(p)]
    if len(finite) and (finite.min() < -1e-9 or finite.max() > 1 + 1e-9):
        raise ValueError(
            f"brier() needs a probability, got values in "
            f"[{finite.min():.4g}, {finite.max():.4g}]. A risk SCORE (linear "
            f"predictor, cumulative hazard, ensemble mortality) is fine for "
            f"c_index and auc_at and meaningless here -- convert it to a "
            f"predicted risk at the horizon first.")
    G = censoring if censoring is not None else Censoring(time, event)

    failed = event & (time <= horizon)
    alive = time > horizon
    w_failed = np.where(failed, 1.0 / G.before(time), 0.0)
    w_alive = np.where(alive, 1.0 / float(G.at(horizon)[0]), 0.0)
    return float(np.mean(w_failed * (1.0 - p) ** 2 + w_alive * p ** 2))


def integrated_brier(P, time, event, grid, censoring=None):
    """IBS: `brier` over a grid of horizons, trapezoid-averaged over the grid.

    `P` is n x len(grid) -- one predicted risk per patient per horizon, which
    is what the 4.1 head emits natively and what a two-number arm like KFRE
    cannot supply without interpolation. Integrating is what stops a model
    being tuned to look good at exactly 2 and 5 years.

    The grid must stay inside the observed follow-up. Past the last event G is
    estimated from almost nobody and the weights explode, so a grid running to
    the maximum follow-up reports one patient's luck as a model property.
    """
    P = np.asarray(P, float)
    grid = np.asarray(grid, float)
    if P.shape[1] != len(grid):
        raise ValueError(
            f"P has {P.shape[1]} columns and the grid has {len(grid)} points; "
            f"one predicted risk per horizon is required.")
    G = censoring if censoring is not None else Censoring(time, event)
    bs = np.array([brier(P[:, j], time, event, g, censoring=G)
                   for j, g in enumerate(grid)])
    if len(grid) < 2:
        return float(bs[0])
    return float(np.trapezoid(bs, grid) / (grid[-1] - grid[0]))


# ---- the metric registry --------------------------------------------------

def default_metrics(tau_years=5.0, probability=True):
    """The metrics the plan names, bound to a truncation horizon.

    `probability=False` drops the Brier score, for an arm whose prediction is a
    RANK SCORE rather than a risk. The split is explicit because the failure
    mode is silent otherwise: every rank metric accepts a cumulative hazard, so
    a caller who hands one to the whole set gets four right answers and one
    wrong one, in the same table, with nothing marking which.

    NO HORIZON-NAMED AUC IS IN HERE, and its absence is the point. This
    registry's callables take ONE prediction array, so a caller with a 2-year
    and a 5-year risk in hand can only pass one of them and every metric gets
    it. `auc_2yr` lived here until 2026-08-12 and was the mechanism of the
    defect twice: `eval_student` handed it the five-year risk and reported a
    two-year AUC of the five-year risk for a day, and `eval_teacher` did the
    same thing in the same shape. Removing it deletes the shape rather than
    patching a third instance.

    Every metric that survives here ranks on the five-year risk anyway --
    `harrell_c`, `uno_c` and the Brier at tau -- so one array is the right
    interface for all of them. An AUROC at a horizon goes through
    `eval_kfre.score`, which takes the whole horizon-to-ranking mapping.
    """
    tau = tau_years * YEAR
    out = {
        "harrell_c": lambda p, t, e: c_index(p, t, e),
        "uno_c": lambda p, t, e: uno_c(p, t, e, tau=tau),
    }
    if probability:
        out[f"brier_{tau_years:g}yr"] = lambda p, t, e: brier(p, t, e, tau)
    return out
