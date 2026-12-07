"""The discrete-time logistic hazard head: step 4.1, the one head every arm shares.

Gensheimer & Narasimhan 2019; Kvamme & Borgan 2021. Time is cut into bins, the
model emits one conditional hazard logit per bin -- P(fail in this bin | alive
at its start) -- and training is a masked binary cross-entropy over the bins
whose outcome that patient's follow-up actually determines.

WHY THIS AND NOT COX, for this project specifically. The Cox partial likelihood
has a global risk set: every patient's loss term refers to everyone still at
risk at their event time. A minibatch of 8 slides therefore estimates it from 8
patients, and the standard repairs -- Cox-CC case-control sampling, momentum
buffers over the whole cohort -- are machinery we would carry for no gain here.
This loss is decomposable over samples: one patient's contribution needs no
other patient. It survives whatever batch size the imaging forces, unchanged.

It also drops proportional hazards, which we have no reason to assume and
cannot check at 96 events.

THE BIN WIDTH WAS MEASURED, NOT CHOSEN. The design called for "few, coarse
bins, aligned to the horizons we report... Bin at 2 and 5 years", on the
argument that 71 events cannot support many bins. That argument is about
variance and it is sound. It misses a bias that runs the other way, and the
bias is larger.

A patient whose follow-up ends INSIDE a bin is masked out of it -- we do not
know their outcome for that bin. But failures inside a bin are censored less
often than survivors of it: a failure at 0.3 y only has to outlast 0.3 y of
censoring, a survivor of a 2-year bin has to outlast all two. So the rows that
remain over-represent failures, and the estimated hazard comes out too high.
Wider bins make it worse, because they widen the window in which that asymmetry
operates.

Simulated at 26% events and 537-day median follow-up, close to ours, with
independent censoring (job 38976903):

    bin width     err on risk@2y    err on risk@5y
      1.0 y           +0.036            +0.062
      0.5 y           +0.018            +0.033
      0.25 y          +0.010            +0.018

Two 2-and-3-year bins are wider than the worst row there. Stage 3 established
that ABSOLUTE RISK is the quantity that matters for this paper -- published KFRE
ranks well and is miscalibrated, and the KDIGO thresholds are statements about
the value -- so a systematic over-statement of risk is not an acceptable
default.

SO: HALF-YEAR BINS TO FIVE YEARS. 2 and 5 years remain exact bin boundaries, so
the reported risks are still emitted rather than interpolated. In our cohort
that gives events per bin of 34/17/7/11/8/6/1/3/3/1 -- thin in the tail, and
less alarming than it looks, because every reported number is CUMULATIVE over
bins and the head emits all ten from shared features rather than fitting a free
parameter per bin.

The residual +0.018 on the 2-year risk is a stated limitation, not a solved
problem. If calibration on the imaged cohort comes out biased in that direction
by about that much, this is the reason, and the fix is finer bins or an
inverse-probability-of-censoring weight rather than anything about the model.

WHAT `mask` IS FOR. A patient censored at 100 days tells us they survived no
complete bin. Their bin-0 outcome is unknown, not negative. Counting it as
negative is the single most common way to make a survival model look good: it
invents survivors in exact proportion to how much censoring the data has. Every
bin a patient's follow-up does not determine is masked out and contributes
nothing to the gradient.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

# The bin edges, in days, as (start, end) pairs. Kept as a module constant
# rather than a config key because every arm must share them for the arms to be
# comparable at all -- which is the whole reason the head is fixed.
YEAR_DAYS = 365.25
# Every horizon anything downstream is allowed to ask this head for. 1 and 3
# joined 2 and 5 on 2026-08-12, and NOTHING ABOUT THE GRID MOVED: the bins have
# always run to five years in half-year steps, so 1.0 and 3.0 were already bin
# boundaries that `risks` simply never read. `max(HORIZONS)` is still 5.0, so
# `_ENDS`, `EDGES` and `N_BINS` are identical to what every committed checkpoint
# was fitted against and no arm needs refitting to report the new columns.
HORIZONS = (1.0, 2.0, 3.0, 5.0)
BIN_WIDTH_YEARS = 0.5
_ENDS = [round(BIN_WIDTH_YEARS * (i + 1), 6)
         for i in range(int(max(HORIZONS) / BIN_WIDTH_YEARS))]
EDGES = tuple((0.0 if i == 0 else _ENDS[i - 1] * YEAR_DAYS, e * YEAR_DAYS)
              for i, e in enumerate(_ENDS))
N_BINS = len(EDGES)
# Each reported horizon must be a bin boundary or the number is interpolated.
HORIZON_BIN = {h: _ENDS.index(h) for h in HORIZONS}
assert all(h in _ENDS for h in HORIZONS), (HORIZONS, _ENDS)


def targets(time, event):
    """(y, mask), each (n, N_BINS), from follow-up time and event indicator.

    For bin j spanning [a, b):

        t >= b                  survived the whole bin      y=0  mask=1
        event and a <= t < b    failed inside it            y=1  mask=1
        event and t < a         already failed earlier      y=0  mask=0
        censored and a <= t < b outcome unknown             y=0  mask=0
        t < a, censored         nothing is known here       y=0  mask=0

    The third row is the one worth stating: after a patient fails, later bins
    carry no information about them and are masked rather than labelled zero.
    Labelling them zero would say "and then they survived", which is both false
    and, at our event rate, a large share of all the labels.
    """
    time = np.asarray(time, dtype=float)[:, None]
    event = np.asarray(event, dtype=bool)[:, None]
    a = np.array([lo for lo, _ in EDGES])[None, :]
    b = np.array([hi for _, hi in EDGES])[None, :]

    survived = time >= b
    failed_here = event & (time >= a) & (time < b)
    y = failed_here.astype(np.float32)
    mask = (survived | failed_here).astype(np.float32)
    return y, mask


def loss(logits, y, mask):
    """Masked BCE over the bins, averaged over the observations that exist.

    Averaged over the number of UNMASKED entries rather than over n * N_BINS.
    Dividing by the full grid would make the loss depend on how much censoring
    the batch happened to contain, so a batch of well-followed patients and a
    batch of recent ones would be on different scales and the optimiser would
    silently weight them differently.
    """
    logits, y, mask = jnp.asarray(logits), jnp.asarray(y), jnp.asarray(mask)
    per_bin = optax_sigmoid_bce(logits, y)
    return jnp.sum(per_bin * mask) / jnp.maximum(jnp.sum(mask), 1.0)


def optax_sigmoid_bce(logits, y):
    """Numerically stable elementwise BCE-with-logits.

    Written out rather than imported so this module has no optax dependency:
    it is the piece every arm shares, and a shared piece should not pull in a
    training-time library to be evaluated.
    """
    return jnp.maximum(logits, 0) - logits * y + jnp.log1p(jnp.exp(-jnp.abs(logits)))


def survival(logits):
    """Cumulative survival at each bin edge, (n, N_BINS).

    Column j is P(survive bins 0..j) = prod (1 - hazard_k). Because each
    reported horizon is a bin BOUNDARY, its risk is a column of this rather
    than an interpolation between two of them.
    """
    h = 1.0 / (1.0 + jnp.exp(-jnp.asarray(logits)))
    return jnp.cumprod(1.0 - h, axis=1)


def risks_at(logits, horizons):
    """{horizon: risk by that horizon}, each read off the bin it ENDS on.

    One survival curve, then one column per horizon, so the numbers a caller
    gets for 1, 2, 3 and 5 years are guaranteed to come from a single forward
    pass of a single model. Every horizon must be in `HORIZONS` or the risk
    would be an interpolation between two bins wearing a bin's name.
    """
    bad = [h for h in horizons if float(h) not in HORIZON_BIN]
    if bad:
        raise ValueError(
            f"no bin ends at {bad} years. This head emits a conditional hazard "
            f"per {BIN_WIDTH_YEARS}-year bin and a risk at a horizon between "
            f"two of them would be interpolated, not predicted. Bin ends: "
            f"{sorted(HORIZON_BIN)}.")
    s = np.asarray(survival(logits))
    return {float(h): 1.0 - s[:, HORIZON_BIN[float(h)]] for h in horizons}


def risks(logits):
    """(risk_2yr, risk_5yr) as plain arrays, the shape every eval expects.

    THE CALIBRATION PAIR, and deliberately still a pair of two. These are the
    horizons the paper reports a *probability* at -- Brier, calibration slope,
    calibration-in-the-large -- because they are the two Tangri publishes a
    baseline survival for, so they are the two on which our arms and KFRE can
    be compared on the value rather than only on the ordering.

    The AUROC horizons are a different and larger set, and they come from
    `risks_at` instead. Keeping them apart is the point: a rank metric needs
    only an ordering and can be reported at 1 and 3 years, while a calibration
    metric at 1 or 3 years would have no comparator to be calibrated against.
    """
    r = risks_at(logits, (2.0, 5.0))
    return (r[2.0], r[5.0])


def distil(logits, t2, t5):
    """Squared error against a teacher's 2- and 5-year risk, in cloglog space.

    IN CLOGLOG SPACE AND NOT ON THE PROBABILITY, for two reasons. Risks here
    live near zero, where a squared error on the probability is almost flat and
    the model is barely pushed; and cloglog is the scale this head is linear in,
    so matching there is matching the thing the head actually parameterises.

    NO CENSORING TERM, which is the mechanism by which distillation can add
    anything at 296 biopsies. The teacher emits a number for every biopsy,
    including the ones whose two-year status is unknown -- precisely the rows a
    direct-supervision loss has to mask out. Distillation converts them from
    *masked* into *supervised*.

    LIVES HERE, beside `loss`, because it is shared. It was written inside
    `eval_student` and the morphometry arm needed the identical term: the
    results table compares a distilled tissue row against a distilled
    morphometry row, and two arms that distil differently are not that
    comparison. One copy is what makes the column mean one thing.

    THE UPPER CLIP IS 1 - 1e-6 AND NOT 1 - 1e-9, which is a correction. In
    float32 `1 - 1e-9` rounds to exactly 1.0, so that bound was a no-op at the
    end it was written to guard: a risk of zero -- on either side, predicted or
    targeted -- gives log(-log(1)) = log(0) = -inf, and one such row turns the
    whole loss into nan. Not hypothetical at this cohort's scale. Two committed
    arms hold a predicted 2-year risk of exactly 0 and a third holds 5.9e-08.
    1e-6 is representable in float32 (eps is 1.2e-7) and caps the transform at
    -13.8, so the guard now guards. Numbers from runs that completed under the
    old bound are unaffected wherever a risk stayed above 1e-6, which is every
    risk any reported arm predicts; below it the two disagree, and a run that
    reached exactly zero under the old bound did not complete at all.
    """
    s = survival(logits)
    p2 = 1.0 - s[:, HORIZON_BIN[2.0]]
    p5 = 1.0 - s[:, HORIZON_BIN[5.0]]
    cll = lambda p: jnp.log(-jnp.log(jnp.clip(1.0 - p, 1e-6, 1 - 1e-6)))
    return jnp.mean((cll(p2) - cll(jnp.asarray(t2))) ** 2
                    + (cll(p5) - cll(jnp.asarray(t5))) ** 2)
