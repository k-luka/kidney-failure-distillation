"""The MLP arms: any subset of the three input blocks, on the step 4.1 head.

Seven arms -- image, pathology_features, clinical, and the four combinations --
each fitted on uf, on iu, and on both.

MIGRATED 2026-08-10 TO THE 4.1 HEAD, and that is the point of the change.
This file predated `spie/models/hazard.py` and never moved onto it: it fitted
one logit per reported horizon under a masked BCE of its own, and offered a Cox
score as an alternative. Both are still reachable behind `loss=`, because the
Aug-7 numbers were produced by the first one and a number nobody can reproduce
is not a record. Neither is the default any more.

ONE estimation head is fixed across every arm -- the discrete-time
logistic hazard head, half-year bins to five years -- for a reason this file
was quietly violating. The head is the only part of SCNN or DeepSurv that is
about survival at all; holding it constant is what makes morphometry, slide
embeddings and the EHR comparable, and comparing them is the whole reason for
running more than one. An MLP on a two-horizon BCE cannot be put in a table
beside Table 7's `image_abmil` 0.709: different objective, different bins,
different definition of the number being printed.

The other thing 4.1's head changes is what a censored patient is worth. Under
the two-horizon objective, anyone censored before a horizon was dropped from
that horizon entirely. Under this one they contribute every complete bin they
outlived and are masked only from the bin their follow-up ends inside and
everything after -- so someone censored at three years is real training signal
for bins 0 through 5. At our censoring rate that is most of the cohort
appearing in most of the loss, rather than a quarter of it disappearing.

DISTILLATION, ADDED 2026-08-11 -- row S1 of the results table.

    eval-mlp features=pathology_features name=distil \\
        teacher=output/checkpoints/teacher_history_365d_seed101.npz \\
        imaged_history=output/history_imaged_365d_v32.npz

With `teacher` set, the objective becomes `alpha * outcome + (1 - alpha) *
distillation` against the teacher's 2- and 5-year risk, exactly as
`eval_student` does it for tissue -- same `hazard.distil`, same default alpha,
same head. Only the input block differs, which is the point: everything else
being identical is what makes "distilled morphometry" comparable to "distilled
tiles" rather than merely adjacent to it in a table.

WHY THIS ROW DECIDES WHAT THE PAPER CLAIMS. The two image arms gain about 0.13
to 0.17 C-index from distillation. If 544 hand-engineered morphometry features
do not, the finding is about the foundation-model representation and
distillation is the method that reveals it. If they do, the finding is that
clinical prognostic structure transfers into any tissue representation, and an
interpretable one needing no foundation model gets there too. Both are
publishable and they are different papers, so the row is worth running rather
than assuming.

THREE SEEDS, NOT ONE, SINCE 2026-08-11 -- and the reason is the row above.

This file fitted once, at `seed: 42`, while `eval_student` fitted at
101/202/303 and reported the mean. Both sets of rows then went into one table,
so the paper's central negative result -- morphometry gains nothing, a
difference of 0.007 -- was measured at one draw of training noise while the
positive results it is contrasted against were measured at three. That is not
a validity problem: the split is drawn once at `cohort.seed`, frozen into
`data/labels.csv`, and read by every arm here, so all nine rows are scored on
the identical biopsies. `seed` reaches parameter initialisation and the inner
early-stopping fold and nothing else. But it is a precision problem, and the
precision was worst exactly under the sentence the title rests on.

So `seeds` is a list, the reported row is the mean over it, and it is the same
list `configs/student` and `configs/image` carry. There is now ONE seed set on
the biopsy side. `cohort.seed` stays at 42 and is a different thing: moving it
redraws the held-out set and invalidates every number in the paper.
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from flax import nnx

from spie.config import ROOT, YEAR, load_config
from spie.data import dataloader
from spie.evaluate import harness as H
from spie.evaluate.eval_kfre import breslow, cox_nll_scores, risk_at, score, write
from spie.models import checkpoint as ckpt
from spie.models import hazard
from spie.models.mlp import modal_MLP

# There was a `SEED = BASE.train.seed` here, read by nothing. It is gone rather
# than left: a module-level default seed beside a `seeds` list is the ambiguity
# this change exists to remove, and an unused one is the kind that gets wired
# back in by mistake.
LOSSES = ("hazard", "bce", "cox")
SITES = ("uf", "iu", "both")

# What the arm was fitted against -- the axis `tab:main` is organised on, so it
# travels on every metrics row and in every checkpoint rather than being
# inferred from a filename.
TARGET = {False: "outcome", True: "teacher"}

# hazard emits one conditional hazard logit per bin; bce emits one logit per
# reported horizon; cox emits a single risk score and the horizons come from a
# Breslow baseline fitted after the model.
OUT_DIM = {"hazard": hazard.N_BINS, "bce": 2, "cox": 1}


def configure(argv):
    """configs/naive/config.yaml, then `key=value` overrides."""
    cfg = load_config("naive", argv)
    cfg.features = "_".join(dataloader.parse_features(cfg.features))
    if cfg.loss not in LOSSES:
        raise SystemExit(f"loss must be one of {LOSSES}, not {cfg.loss!r}")
    if cfg.site not in SITES:
        raise SystemExit(f"site must be one of {SITES}, not {cfg.site!r}")
    # file names are built from `name`, and the legacy objectives write the same
    # per-patient prediction files the hazard arms do
    if cfg.loss != "hazard" and cfg.name == "mlp":
        raise SystemExit(f"loss={cfg.loss} needs its own name= so it does not "
                         f"overwrite the hazard arms' prediction files; "
                         f"try name={cfg.loss}")
    if cfg.teacher:
        # the blend is over the 4.1 head's risks; bce emits two horizon logits
        # and cox a single score, and neither has the survival curve the
        # distillation term is defined on
        if cfg.loss != "hazard":
            raise SystemExit(f"distillation needs loss=hazard, not "
                             f"{cfg.loss!r}: the target is the teacher's risk "
                             f"at 2 and 5 years, read off the shared head's "
                             f"survival curve, which the legacy objectives do "
                             f"not emit.")
        if not cfg.imaged_history:
            raise SystemExit("teacher= needs imaged_history= as well: the "
                             "target is the teacher applied to the IMAGED "
                             "history build, anchored at the biopsy date. "
                             "See eval_student.teacher_targets.")
        if not 0.0 <= float(cfg.alpha) <= 1.0:
            raise SystemExit(f"alpha must be in [0, 1], not {cfg.alpha!r}")
        # the distilled arm and the direct arm are two rows of one table, on
        # the same features and the same seed. Under one name the second run
        # silently replaces the first's metrics and prediction files.
        if cfg.name == "mlp":
            raise SystemExit("a distilled arm needs its own name= so it does "
                             "not overwrite the direct arm it is compared "
                             "against; try name=distil")
    seeds(cfg)                      # parsed here so a bad list fails at once
    return cfg


# `H.seeds` and not a parse of our own: three evaluators fill rows of one table
# and one of them having its own idea of what `seeds` means is the defect this
# replaced, one level down.
seeds = H.seeds


def site_arg(site):
    """`both` is not a site, it is the absence of a restriction."""
    return None if site == "both" else site


# ---- the model ------------------------------------------------------------

def build(features, cohort, width, seed, out_dim):
    """One architecture for all seven arms, differing only in which blocks
    enter it.

    `modal_MLP` projects every block to `width` before they meet, so a 768-wide
    image block and a 16-wide clinical block enter the concatenation at the
    same scale. Seven arms built from three different classes would differ in
    depth and parameter count as well as in inputs, and a table comparing them
    would be reporting both at once with no way to tell which.
    """
    dims = tuple(b.shape[1] for b in cohort.blocks(features))
    return modal_MLP(dims, width, nnx.Rngs(seed), out_dim)


# ---- the distillation target ----------------------------------------------

def teacher_risks(cfg, frames):
    """The teacher's (risk 2 y, risk 5 y) for each frame, in that frame's order.

    One `(n, 2)` array per frame handed in, aligned by `bkey` and indexed like
    that frame's rows -- so a fold or an inner split is taken by indexing,
    exactly as `objective_targets` returns y and mask. A target recomputed for
    a subset could disagree with the training set's about a row and nothing
    would say so.

    A `bkey` with no teacher risk is a hard stop and not a dropped row. The
    arms in this table are held to one row set on purpose; an arm that quietly
    trained on fewer rows than the one it is printed beside is the exact defect
    the common row set exists to prevent.
    """
    from spie.evaluate.eval_student import teacher_targets

    t = teacher_targets(cfg).drop_duplicates("bkey").set_index("bkey")
    out = []
    for label, frame in frames:
        keys = frame["bkey"].astype(str)
        missing = sorted(set(keys) - set(t.index))
        if missing:
            raise SystemExit(
                f"REJECTED: {len(missing)} {label} biopsies have no teacher "
                f"risk ({missing[:5]}). Every biopsy in this cohort must "
                f"appear in the imaged history build; training on the "
                f"remainder would put this arm on a different row set than "
                f"the arm it is compared against.")
        r = t.loc[keys, ["teacher_r2", "teacher_r5"]].to_numpy(float)
        # clipped as eval_student clips it, so both students see the same
        # target and not one that differs at the extremes
        out.append(np.clip(r, 1e-6, 1 - 1e-6))
    return out


def objective(kind, cfg, distilling):
    """The loss actually optimised: the arm's objective, blended with the target.

    `target` is None for every direct-supervision arm, and an `(n, 2)` array of
    teacher risks for the distilled one. Whichever it is is fixed before the
    fit and not per batch, so `nnx.jit` traces one branch.
    """
    base = LOSS_FN[kind]
    if not distilling:
        return lambda model, blocks, y, mask, target: base(model, blocks, y, mask)

    alpha = float(cfg.alpha)

    def blended(model, blocks, y, mask, target):
        # forward once and split it, rather than calling `base` and computing
        # the same logits again for the distillation half
        logits = forward(model, blocks)
        return (alpha * hazard.loss(logits, y, mask)
                + (1.0 - alpha) * hazard.distil(logits, target[:, 0],
                                                target[:, 1]))
    return blended


def save(model, cfg, features, site, dims, out, *, seed):
    """The fitted arm, named by its feature set, cohort and loss.

    No `centre`/`scale` here, and deliberately: this arm's blocks come from
    `dataloader.load`, which fits every standardiser on the development rows
    of the committed split each time it is called. The arguments that
    determine those statistics travel instead, so a loader re-derives them by
    making the identical call rather than by trusting a copy.
    """
    tag = "_".join(features)
    # `distil` goes in the NAME because the distilled and direct arms differ in
    # neither features, site, loss nor seed -- they differ only in the target,
    # so under this stem without it they are one file and the second run
    # silently replaces the first. `seed` is in the stem for the same reason
    # one level down: three seeds of one arm are three models.
    name = ckpt.stem("mlp", tag, site, cfg.loss,
                     "distil" if cfg.teacher else None,
                     f"seed{seed}") + ".npz"
    return ckpt.save_model(
        Path(out) / name, model, standardiser="dataloader.load",
        features=list(features), site=str(site), loss=str(cfg.loss),
        common_rows=np.bool_(cfg.common_rows), dims=np.asarray(dims, np.int32),
        width=np.int32(cfg.width), out_dim=np.int32(OUT_DIM[cfg.loss]),
        seed=np.int32(seed), target=TARGET[bool(cfg.teacher)],
        alpha=np.float32(cfg.alpha if cfg.teacher else 1.0),
        teacher=str(cfg.teacher or ""))


def load_mlp(path):
    """Rebuild a saved MLP arm. Returns (model, meta).

    The blocks it expects are `dataloader.load(meta["features"],
    site=..., rows="common" if meta["common_rows"] else None)` -- the same
    call the run made, which is what makes the standardiser exact rather than
    reconstructed.
    """
    z = ckpt.open_checkpoint(path)
    meta = {k: z[k] for k in ("standardiser", "features", "site", "loss",
                              "common_rows", "dims", "width", "out_dim",
                              "seed")}
    # written since 2026-08-11; a checkpoint from before then is a direct arm,
    # which is what the default says rather than what a KeyError would
    meta["target"] = str(z["target"]) if "target" in z else TARGET[False]
    meta["alpha"] = float(z["alpha"]) if "alpha" in z else 1.0
    model = modal_MLP(tuple(int(d) for d in meta["dims"]), int(meta["width"]),
                      nnx.Rngs(0), int(meta["out_dim"]))
    return ckpt.refill(model, z, path), meta


def forward(model, blocks):
    """The model over a whole split, one row per patient.

    `modal_MLP` is written for a single patient, so the batch axis is added
    here rather than by reshaping inside the model.
    """
    in_axes = (None,) + (0,) * len(blocks)
    return nnx.vmap(lambda m, *xs: m(*xs), in_axes=in_axes)(model, *blocks)


# ---- the three objectives -------------------------------------------------

def hazard_loss_fn(model, blocks, y, mask):
    """Masked BCE over the half-year bins -- the step 4.1 head."""
    return hazard.loss(forward(model, blocks), y, mask)


def bce_loss_fn(model, blocks, y, known):
    """LEGACY: BCE at 2 and 5 years, over the patients whose status is known."""
    ce = optax.sigmoid_binary_cross_entropy(forward(model, blocks), y)
    return (ce * known).sum() / jnp.maximum(known.sum(), 1.0)


def cox_loss_fn(model, blocks, y, event):
    """LEGACY: Cox partial likelihood of the head's single score.

    `y` is unused and is here so the three objectives share one signature. Rows
    must already be sorted by descending follow-up -- `cox_nll_scores` reads the
    risk set off a cumulative sum and is silently wrong on unsorted rows, which
    is why `order_for` does the sorting once per index set rather than trusting
    the caller.
    """
    return cox_nll_scores(forward(model, blocks)[:, 0], event)


LOSS_FN = {"hazard": hazard_loss_fn, "bce": bce_loss_fn, "cox": cox_loss_fn}


def objective_targets(kind, time, event):
    """(y, mask) for the chosen objective, over every row handed in.

    Both are indexed like `time`, so a subset is taken by indexing rather than
    by recomputing -- an inner split that recomputed its own targets could
    disagree with the training set's about a boundary case and nothing would
    say so.
    """
    if kind == "hazard":
        return hazard.targets(time, event)
    if kind == "bce":
        y2, k2 = dataloader.horizon_targets(time, np.asarray(event, bool), 2)
        y5, k5 = dataloader.horizon_targets(time, np.asarray(event, bool), 5)
        return np.stack([y2, y5], 1), np.stack([k2, k5], 1)
    # cox carries the event indicator where the others carry a mask
    return None, np.asarray(event, dtype=np.float32)


def order_for(kind, idx, time):
    """`idx`, sorted by descending follow-up when the objective needs it."""
    if kind != "cox":
        return idx
    return np.asarray(idx)[np.argsort(-np.asarray(time)[idx])]


def take(blocks, idx):
    return tuple(jnp.asarray(b)[idx] for b in blocks)


# ---- the fit --------------------------------------------------------------

def fit(model, blocks, time, event, cfg, kind, target=None, *, seed):
    """Full batch, with early stopping on an inner split of the training rows.

    `target` is the teacher's `(n, 2)` risk when this is a distilled arm, and
    None when it is not. It is indexed like `time`, so the inner split takes
    its slice of it the same way it takes its slice of the labels.

    `seed` is keyword-only and has no default ON PURPOSE. Two of this file's
    tests called `fit(..., cfg, "hazard", target)` with the target positional,
    so a `seed` parameter inserted before it would have been handed a teacher
    risk array and read as a seed -- and a run whose seed is silently a
    `(n, 2)` float array is a run nobody can attribute. Keyword-only and
    required means the call site says which seed, or it does not run.

    **The early-stopping criterion is the blended objective and not its
    outcome half.** Watching one half while training the other picks the wrong
    epoch, which is the same rule `eval_student.fit` states for the tissue
    arms.

    Full batch because the largest cohort here is 208 rows of at most 1,328
    floats; nothing about this needs minibatching, and the decomposable head
    was chosen for the imaging arms where it does.

    **The inner split is what makes the number mean anything.** The alternative
    was measured on a first run: stopping on the training
    loss let it fall to 0.0037 with development AUC at 1.000, the criterion
    never fired, and the model memorised all 220 bags -- validation C 0.677 and
    calibration slope 0.30, against 0.709 and 0.84 after an event-stratified
    inner split was carved out. A training loss on a net with more parameters
    than patients falls monotonically and carries no information about when to
    stop. This file had no inner split at all until today; it ran a fixed 50
    epochs and reported whatever that left.

    The inner split comes out of the TRAINING rows only. The frozen validation
    split is never touched: there is one held-out set, it is spent once, and an
    arm stopped on the number it is then reported against has nothing left to
    pay for the choice.
    """
    time = np.asarray(time, float)
    event = np.asarray(event, bool)
    y, mask = objective_targets(kind, time, event)

    k = max(2, int(round(1 / cfg.inner_fraction)))
    n = len(time)
    if event.sum() > 4 and n >= 2 * k:
        hold = H.folds(event, k, seed)[0]
        keep = np.setdiff1d(np.arange(n), hold)
    else:
        # too few rows or too few events to carve one; stop on the training
        # loss and SAY so, rather than reporting a number whose stopping rule
        # is silently different from every other row in the table
        print("    inner split too small; stopping on the training loss")
        hold, keep = np.arange(0), np.arange(n)

    keep = order_for(kind, keep, time)
    hold = order_for(kind, hold, time)

    xb_tr, xb_ho = take(blocks, keep), take(blocks, hold)
    y_tr = None if y is None else jnp.asarray(y[keep])
    y_ho = None if y is None else jnp.asarray(y[hold])
    m_tr, m_ho = jnp.asarray(mask[keep]), jnp.asarray(mask[hold])
    t_tr = None if target is None else jnp.asarray(target[keep])
    t_ho = None if target is None else jnp.asarray(target[hold])

    loss_fn = objective(kind, cfg, target is not None)
    opt = nnx.Optimizer(
        model, optax.adamw(learning_rate=cfg.lr, weight_decay=cfg.weight_decay),
        wrt=nnx.Param)

    @nnx.jit
    def train_step(m, o, xb, yy, mm, tt):
        loss, grads = nnx.value_and_grad(loss_fn)(m, xb, yy, mm, tt)
        o.update(m, grads)          # nnx mutates in place; nothing to rebind
        return loss

    best, best_epoch, patience = np.inf, -1, 0
    best_state = jax.tree.map(np.array, nnx.state(model, nnx.Param))
    for epoch in range(cfg.epochs):
        train_loss = float(train_step(model, opt, xb_tr, y_tr, m_tr, t_tr))
        watch = (train_loss if not len(hold)
                 else float(loss_fn(model, xb_ho, y_ho, m_ho, t_ho)))

        if watch < best - cfg.min_delta:
            best, best_epoch, patience = watch, epoch, 0
            # keep the weights, not just the epoch number: stopping late and
            # reporting the last model is not early stopping
            best_state = jax.tree.map(np.array, nnx.state(model, nnx.Param))
        else:
            patience += 1
        if cfg.verbose and (epoch % 25 == 0 or epoch == cfg.epochs - 1):
            print(f"    epoch {epoch:>4}  train {train_loss:.4f}  "
                  f"inner {watch:.4f}", flush=True)
        if patience >= cfg.patience:
            break

    final = watch
    nnx.update(model, best_state)
    where = "training loss" if not len(hold) else "inner split, never validation"
    print(f"    best {best:.4f} at epoch {best_epoch}, weights restored to it "
          f"({len(keep)} fitted, {len(hold)} held; {where})")
    # returned rather than only printed so a test can assert the restored
    # weights beat the last epoch's, instead of the property being something
    # a reader has to take on trust from a log line
    return model, dict(best=best, best_epoch=best_epoch, final=final,
                       epochs_run=epoch + 1, n_fit=len(keep), n_hold=len(hold),
                       stopped_on=where)


# ---- prediction -----------------------------------------------------------

def risks(model, kind, blocks, dev=None):
    """{horizon: risk}, one entry per `H.RISK_HORIZONS`, one row per patient.

    `dev` is the development blocks-and-labels the Cox baseline hazard is
    fitted on, and is unused by the other two objectives.
    """
    logits = forward(model, blocks)
    if kind == "hazard":
        return hazard.risks_at(logits, H.RISK_HORIZONS)
    if kind == "bce":
        # TWO OUTPUTS, AND THE TABLE NOW HAS THREE AUROC HORIZONS. A two-head
        # BCE model predicts P(fail by 2y) and P(fail by 5y) and nothing else,
        # so it has no ranking at one or three years -- and the only way to
        # fill those columns would be to hand one of these two arrays to a
        # metric named for a horizon it did not come from, which is the exact
        # defect this project has now had three instances of.
        #
        # So it refuses instead. `bce` is a diagnostic objective that has never
        # been on the paper's table; `loss=hazard` is what every reported arm
        # runs, and it emits a risk at every bin boundary.
        raise SystemExit(
            f"loss=bce cannot be scored at the reported AUROC horizons "
            f"{list(H.AUC_HORIZONS)} years: its head has one output per "
            f"CALIBRATION horizon (2 and 5) and no ranking at the others. "
            f"Run this arm with loss=hazard, which predicts at every "
            f"half-year bin end, or drop the horizons from "
            f"`harness.AUC_HORIZONS` and rerun everything with them.")

    # Cox: absolute risk from a Breslow baseline fitted on development, the same
    # conversion eval_kfre.fit_predict applies to the linear arm. Scores are
    # centred on the development mean first -- a Cox score is only defined up to
    # an additive constant and the baseline absorbs it, but the partial
    # likelihood has no term holding the scale down and an arm that separates
    # development outright drives np.exp in `breslow` to inf.
    dev_blocks, dev_time, dev_event = dev
    s_dev = np.asarray(forward(model, dev_blocks))[:, 0]
    centre = s_dev.mean()
    times, cumhaz = breslow(s_dev - centre, dev_time, dev_event)
    s = np.asarray(forward(model, blocks))[:, 0] - centre
    # every horizon off the one baseline, so the four risks are one model's
    # and a horizon cannot be served by a curve fitted for another
    return {float(h): risk_at(times, cumhaz, s, h * YEAR)
            for h in H.RISK_HORIZONS}


# ---- coverage, printed so no cell can be quoted without its denominator ----

def coverage(time, event):
    """What each bin and each horizon actually rests on, for one row set.

    Printed beside every arm because the counts are small enough that the
    metric names are misleading on their own: an AUROC at two years is computed
    over whoever's two-year status is known, which is not n and is not the
    event count either.
    """
    time = np.asarray(time, float)
    event = np.asarray(event, bool)
    _, mask = hazard.targets(time, event)
    rows = []
    for j, (lo, hi) in enumerate(hazard.EDGES):
        determined = int(mask[:, j].sum())
        failed = int((event & (time >= lo) & (time < hi)).sum())
        rows.append(dict(bin=j, start_years=round(lo / YEAR, 2),
                         end_years=round(hi / YEAR, 2),
                         determined=determined, failed=failed))
    return pd.DataFrame(rows)


def counts(time, event):
    """n, events, and the per-horizon known counts, as one dict."""
    time = np.asarray(time, float)
    event = np.asarray(event, bool)
    out = dict(n=len(time), events=int(event.sum()))
    for years in (2, 5):
        h = years * YEAR
        out[f"known_{years}yr"] = int(((event & (time <= h)) | (time >= h)).sum())
        out[f"failed_by_{years}yr"] = int((event & (time <= h)).sum())
    return out


# ---- one arm --------------------------------------------------------------

def run_arm(cfg, features=None, site=None, *, seed):
    """Fit one arm on one cohort AT ONE SEED and return its rows. No writing.

    One call is one model. The seed loop is `main`'s, so this stays the unit
    `mlp_sweep` reuses and the unit a checkpoint corresponds to.

    NO CROSS-VALIDATION HAPPENS HERE, and until 2026-08-12 it did: a repeated
    k-fold inside development, at the first seed only, whose scores went on no
    table. Only held-out numbers are reported (DECIDED 2026-08-11), so it was
    the expensive part of this stage in service of a diagnostic. The intervals
    the paper prints come from `paired_bootstrap` off the prediction files.
    """
    features = dataloader.parse_features(cfg.features if features is None
                                         else features)
    site = cfg.site if site is None else site
    kind = cfg.loss
    tag = "_".join(features)

    # THREE restrictions, of two different kinds, and the kinds are the point.
    #
    #   fit    what this arm can honestly read. Per-arm, because a morphometry
    #          arm handed a biopsy with no morphometry imputes the development
    #          mean rather than skipping it -- see `modality_rows`.
    #   score  the shared denominator, so a difference between two rows of the
    #          table is the model rather than the population. Validation only.
    #   g3     the sensitivity COHORT, so it restricts both of the above.
    #
    # `common_rows` used to do the first two jobs at once, which cost Clinical
    # 12 development biopsies to buy a symmetry that only ever applied to what
    # it reports. Morphometry loses nothing here and never did: 208 is all it
    # has.
    fit_keep = dataloader.modality_rows(features, site_arg(site))
    score_keep = (dataloader.common_rows(site_arg(site))
                  if cfg.common_rows else None)
    if cfg.g3_only:
        g3 = dataloader.g3_rows(site_arg(site))
        fit_keep = set(fit_keep) & g3
        score_keep = g3 if score_keep is None else (set(score_keep) & g3)

    dev, val = dataloader.load(features, site=site_arg(site),
                               rows=fit_keep, score_rows=score_keep,
                               sheets=cfg.morphometry_sheets)
    target = TARGET[bool(cfg.teacher)]
    print(f"\n{tag} @ {site}: {dev.n} development, {val.n} validation, "
          f"width {cfg.width}, {kind} loss, seed {seed}, "
          f"target {target}")
    print(f"  development {counts(dev.time, dev.event)}")
    print(f"  validation  {counts(val.time, val.event)}")

    tdev = tval = None
    if cfg.teacher:
        tdev, tval = teacher_risks(cfg, [("development", dev.frame),
                                         ("validation", val.frame)])
        print(f"  distilling: {cfg.alpha} outcome + {round(1 - cfg.alpha, 6)} "
              f"teacher, from {Path(cfg.teacher).name}")

    blocks = tuple(dev.blocks(features))
    model = build(features, dev, cfg.width, seed, OUT_DIM[kind])
    _, info = fit(model, blocks, dev.time, dev.event, cfg, kind, tdev, seed=seed)
    if cfg.save_to:
        save(model, cfg, features, site, [b.shape[1] for b in blocks],
             ROOT / cfg.save_to, seed=seed)

    dev_arg = (blocks, np.asarray(dev.time, float), np.asarray(dev.event, bool))
    pdev = risks(model, kind, blocks, dev_arg)
    pval = risks(model, kind, tuple(val.blocks(features)), dev_arg)

    def row(split, p, cohort, teacher):
        # the stopping provenance travels with the row: an arm stopped on the
        # training loss because its cohort was too small to carve an inner
        # split is a different kind of number, and the table should say which
        out = dict(arm=tag, site=site, loss=kind, target=target, seed=seed,
                   split=split,
                   **score(H.rank_of(p), p[2.0], p[5.0],
                           cohort.time, cohort.event, cfg),
                   **{f"cohort_{k}": v
                      for k, v in counts(cohort.time, cohort.event).items()},
                   best_epoch=info["best_epoch"], epochs_run=info["epochs_run"],
                   n_hold=info["n_hold"], stopped_on=info["stopped_on"])
        # how much of the teacher's ORDERING this arm reproduces, separately
        # from whether it predicts the outcome -- eval_student's own
        # diagnostic, and the column that says whether a distilled arm that
        # did not improve failed to learn or hit the ceiling of what its input
        # can carry
        if teacher is not None:
            out["spearman_vs_teacher"] = float(
                pd.Series(p[5.0]).corr(pd.Series(teacher[:, 1]),
                                       method="spearman"))
        return out

    rows = [row("development", pdev, dev, tdev)]
    if not cfg.dev_only:
        rows.append(row("validation", pval, val, tval))

    bins = coverage(dev.time, dev.event).assign(arm=tag, site=site,
                                                split="development")
    return rows, bins, (dev, val, pdev, pval)


# Columns of a metrics row that are not measurements, so the seed mean must not
# average them. `seed` is in here: the mean over 101, 202 and 303 is 202, which
# is a number that would print in a seed column and mean nothing.
ROW_LABELS = ("arm", "site", "loss", "target", "seed", "split", "stopped_on")


def seed_mean(table):
    """One row per split, every numeric column averaged over the seeds.

    This is the row that goes on the table, and it is the mean of the arm's
    C-index across seeds -- NOT the C-index of the arm's mean risk. The two are
    different numbers and `eval_student` reports the first, so this reports the
    first as well. The mean-risk file written beside it is for figures, where a
    single curve per arm is the point.
    """
    keep = [c for c in table.columns if c not in ROW_LABELS]
    out = table.groupby("split", sort=False)[keep].mean(numeric_only=True)
    return out.reset_index()


def main():
    cfg = configure(sys.argv[1:])
    out = ROOT / cfg.outdir
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{cfg.name}_{cfg.features}_{cfg.site}"

    fit_seeds = seeds(cfg)
    rows, bins = [], None
    pdev, pval = [], []                 # one (risk 2y, risk 5y) pair per seed
    dev = val = None
    for seed in fit_seeds:
        r, b, (dev, val, d, v) = run_arm(cfg, seed=seed)
        rows += r
        pdev.append(d)
        pval.append(v)
        # The bin coverage is a property of the ROW SET, not of the fit -- the
        # same development biopsies at every seed, so three copies would be
        # three identical tables. Keep the first.
        bins = b if bins is None else bins

    table = pd.DataFrame(rows)
    print(f"\n{'arm':<26}{'target':<10}{'split':<13}{'seed':>6}{'n':>5}{'C':>8}"
          f"{'AUC 2y':>9}{'AUC 5y':>9}{'slope':>8}{'n2y':>6}{'n5y':>6}"
          f"{'rho':>8}")
    for r in table.itertuples():
        rho = getattr(r, "spearman_vs_teacher", float("nan"))
        print(f"{r.arm:<26}{r.target:<10}{r.split:<13}{r.seed:>6}{r.n:>5}"
              f"{r.c_index:>8.3f}{r.auc_2yr:>9.3f}{r.auc_5yr:>9.3f}"
              f"{r.slope:>8.2f}{r.n_2yr:>6}{r.n_5yr:>6}"
              f"{'' if rho != rho else f'{rho:>8.3f}'}")

    # THE ROW THAT GOES ON THE TABLE, printed as such. Every earlier version of
    # this file printed one fit and the paper transcribed it; printing three
    # fits and leaving the reader to average them is how a single seed's number
    # ends up on a page labelled as a mean.
    means = seed_mean(table)
    print(f"\nmean over seeds {fit_seeds} -- THIS is the reported row:")
    for r in means.itertuples():
        spread = table[table.split == r.split].c_index
        print(f"  {r.split:<13}C {r.c_index:.3f}  "
              f"[{spread.min():.3f}, {spread.max():.3f}]  "
              f"AUC 2y {r.auc_2yr:.3f}  AUC 5y {r.auc_5yr:.3f}")

    if cfg.dev_only:
        print("\ndev_only: validation was not scored and not written, so this run"
              "\nis not a look. The development row is in-sample and is a"
              "\nmemorisation diagnostic, not a result.\n")
        return

    # The figure convention, `predictions_validation_<name>.csv` with
    # patient_id, risk_2yr, risk_5yr, is what `figures.py` reads and what
    # `eval_kfre` and `eval_student` both write. Seeds are averaged into it for
    # the reason `eval_student.write_figure_inputs` gives: the table beside the
    # figure averages them, and a figure that disagreed with its own table
    # would be worse than no figure. Every seed scored the same rows in the
    # same order, so this is an elementwise mean and not a join.
    def mean_risk(per_seed):
        """Elementwise mean over seeds, per horizon. Keyed as `risks` returns."""
        return {float(h): np.mean([p[float(h)] for p in per_seed], axis=0)
                for h in H.RISK_HORIZONS}

    for split, frame, per_seed in (("validation", val.frame, pval),
                                   ("development", dev.frame, pdev)):
        m = mean_risk(per_seed)
        # `rank_of` and not a separate quantity: this arm predicts a risk at
        # every reported horizon, so what it ranks by at h IS its risk at h
        write(frame, H.rank_of(m), m[2.0], m[5.0],
              out / f"predictions_{split}_{tag}.csv")

    # ...and the per-seed risks, unaveraged, so anything wanting a paired
    # interval over seeds has them without refitting or reloading a checkpoint.
    # The mean of three C-indices is not the C-index of the mean risk, and the
    # table reports the first; without this file nothing on disk could compute
    # it a second time.
    stacked = []
    for seed, d, v in zip(fit_seeds, pdev, pval):
        for split, cohort, p in (("development", dev, d), ("validation", val, v)):
            stacked.append(pd.DataFrame({
                "seed": seed, "split": split,
                "patient_id": cohort.frame["patient_id"].values,
                # the column names `eval_kfre.write` uses, because
                # `paired_bootstrap` reads the per-seed file and the mean file
                # through ONE `risk_column` mapping
                **{f"rank_{h}yr": r for h, r in H.rank_of(p).items()},
                "risk_2yr": p[2.0], "risk_5yr": p[5.0]}))
    pd.concat(stacked, ignore_index=True).to_csv(
        out / f"mlp_predictions_{tag}.csv", index=False)

    table.to_csv(out / f"mlp_metrics_{tag}.csv", index=False)
    bins.to_csv(out / f"mlp_bins_{tag}.csv", index=False)

    print("\nthe development row is in-sample and is a memorisation diagnostic,"
          "\nnot a result. Only the validation row goes on a table, and it is"
          "\nthe MEAN over seeds printed above rather than any single row of"
          f"\nthe file -- {len(fit_seeds)} seeds, {len(table)} rows.")
    print(f"\nwrote {out / f'mlp_metrics_{tag}.csv'}\n")


if __name__ == "__main__":
    main()
