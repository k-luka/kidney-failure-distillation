"""Step 4.5, part 2: distil the teacher's scalar risk into a biopsy-only student.

The teacher reads a year of labs and scores 0.89. The student reads tissue and
nothing else. This trains the student to reproduce the teacher's 2- and 5-year
risk, and then asks the only question that matters: **does borrowing the
teacher's target beat training on the outcome directly?**

    eval-student                          # distillation, then the comparison
    eval-student alpha=0.0                # pure distillation, no outcome loss
    eval-student alpha=1.0                # pure outcome -- reproduces 4.4

WHY REGRESSION AND NOT MORE MACHINERY

Predicting the teacher's risk is plain regression. No
censoring -- the teacher emits a number for every biopsy, including the ones
whose 2-year status is unknown, which is precisely the rows a direct-supervision
loss has to mask out. That is the mechanism by which distillation can add
anything at 296 biopsies and 27 validation events: it converts censored rows
from *masked* into *supervised*.

THE CEILING, WHICH HAS TO BE MEASURED AND NOT ASSUMED

Much of the teacher's power is eGFR level and its slope,
which is not visible in tissue. So a student that fails to match the teacher has
not necessarily failed -- it may have hit the ceiling of what histology can
carry. `spearman_vs_teacher` is the first read on that: it says how much of the
teacher's ORDERING the student reproduces, separately from whether it predicts
the outcome. A student that tracks the outcome but not the teacher, or the
teacher but not the outcome, are different findings and the two columns keep
them apart. A proper image-recoverable ceiling is a further step and is not
measured here.

WHAT IS COMPARED

    student_distil    trained on the teacher's risk (alpha blends in outcome)
    student_direct    trained on the KRT outcome alone -- this IS 4.4's arm,
                      re-run here so both sides share a split and a seed
    teacher_applied   the teacher's own risk on these biopsies, which is the
                      target and therefore the student's upper bound
"""

from __future__ import annotations

import sys
import time as _time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from flax import nnx

from spie.config import YEAR, load_config
from spie.data import bags as bg
from spie.data.dataloader import hold_to_common
from spie.evaluate import harness as H
from spie.evaluate.eval_kfre import score, write
from spie.evaluate.eval_teacher import load_teacher
from spie.models import checkpoint as ckpt
from spie.models import hazard
from spie.models.abmil import ABMIL_aligned, ABMIL_hazard


# ------------------------------------------------------- the teacher's target

def teacher_targets(cfg):
    """The teacher's 2- and 5-year risk for every imaged biopsy.

    Read from the IMAGED history build, which is anchored at the biopsy date --
    see `history.imaged_cohort`. Anchoring at the G3 date instead would let
    labs drawn after the tissue was taken into the target, which is the one
    mistake that would make every number below meaningless.

    The teacher's own standardiser is used, not one refitted here. It was
    fitted on the teacher's training rows, and rescaling the imaged cohort to
    its own centre would feed the teacher inputs on a different scale than it
    was trained on -- which reads as the teacher being worse on imaged
    patients rather than as the corruption it is.
    """
    path = Path(cfg.imaged_history)
    if not path.exists():
        raise SystemExit(
            f"REJECTED: no imaged history at {path}. Run "
            f"`build-history --imaged --window {cfg.window}` first.")
    z = np.load(path, allow_pickle=False)
    if not bool(z["imaged"]):
        raise SystemExit(
            f"REJECTED: {path} is not an imaged build. Its teacher-cohort rows "
            f"are the ones the teacher TRAINED on; scoring them would make the "
            f"distillation target in-sample.")

    model, meta = load_teacher(cfg.teacher)
    labs = [str(s) for s in z["labs"]]
    want = [str(s) for s in meta["labs"]]
    if labs != want:
        raise SystemExit(
            f"REJECTED: the imaged build's lab order does not match the "
            f"teacher checkpoint's.\n  build:   {labs}\n  teacher: {want}")
    if int(z["window"]) != int(meta["window"]):
        raise SystemExit(
            f"REJECTED: imaged build is a {int(z['window'])}d window, the "
            f"teacher was trained on {int(meta['window'])}d.")

    x = np.asarray(z["x"], "float32")
    m = np.asarray(z["m"], "float32")
    gap = np.asarray(z["gap"], "float32")
    vis = np.asarray(z["visit_mask"], "float32")
    static = np.asarray(z["static"], "float32")
    zz = np.where(m > 0, (x - meta["centre"]) / meta["scale"], 0.0).astype("float32")
    gg = np.where(vis > 0, gap / float(meta["gap_scale"]), 0.0).astype("float32")

    out, embs = [], []
    for s in range(0, len(zz), 2048):
        sl = slice(s, s + 2048)
        args = (jnp.asarray(zz[sl]), jnp.asarray(m[sl]), jnp.asarray(gg[sl]),
                jnp.asarray(vis[sl]))
        out.append(np.asarray(model(*args, jnp.asarray(static[sl]),
                                    deterministic=True)))
        # the teacher's POOLED vector, which arm 3 aligns to. StaticOnly has no
        # history embedding and says so by raising; that arm cannot be distilled
        # from and the failure should be loud.
        pooled, _ = model.embed(*args, deterministic=True)
        embs.append(np.asarray(pooled))
    logits = np.concatenate(out)
    teacher_emb = np.concatenate(embs)
    # EVERY reported horizon, not only the two the distillation loss uses. The
    # teacher is a row on the results table as well as the target of three
    # arms, and `teacher_applied` is scored from these columns -- so a horizon
    # missing here is a blank cell in the table that no refit can fill in,
    # because this frame is what the whole student stage is scored against.
    # `distil` still matches on 2 and 5 alone; those are the horizons the
    # teacher is calibrated at.
    r = hazard.risks_at(logits, H.RISK_HORIZONS)

    excluded = bool(z["excluded_aki"]) if "excluded_aki" in z.files else False
    t = pd.DataFrame({
        "bkey": [str(s) for s in z["bkey"]],
        "patient_id": [str(s) for s in z["patient_id"]],
        **{f"teacher_r{h:g}": r[float(h)] for h in H.RISK_HORIZONS},
        "visits": vis.sum(1).astype(int),
    })
    # as COLUMNS, not DataFrame.attrs: attrs does not reliably survive a merge,
    # and this frame is merged with the tile rows before anything reads it.
    # 128 columns over 296 rows is nothing.
    for j in range(teacher_emb.shape[1]):
        t[f"temb_{j}"] = teacher_emb[:, j]
    t["cohort_excluded_aki"] = excluded
    print(f"\nteacher applied to {len(t):,} biopsies "
          f"({t.patient_id.nunique():,} patients), from {path.name}")
    for h in H.RISK_HORIZONS:
        v = r[float(h)]
        print(f"  teacher {h:g}-year risk: median {np.median(v):.4f}, "
              f"IQR {np.percentile(v, 25):.4f}-{np.percentile(v, 75):.4f}")
    print(f"  biopsies with NO history in the window: "
          f"{int((t.visits == 0).sum()):,} -- the teacher still emits a number "
          f"for them, from statics alone")
    print(f"  teacher embedding: {teacher_emb.shape[1]} dims, "
          f"the target for the alignment arm")
    return t


# ------------------------------------------------------------- the student

def rows(cfg, targets):
    """Imaged biopsies with tiles, a frozen split, and a teacher target."""
    from spie.evaluate.eval_image import rows as image_rows

    lab = image_rows(cfg)
    n0 = len(lab)
    lab = lab.merge(targets, on="bkey", how="inner", suffixes=("", "_t"))
    print(f"\n  {n0:>6,}  imaged biopsies with tiles")
    print(f"  {len(lab):>6,}  after joining the teacher's risk")
    if len(lab) < n0:
        # The guard exists because a mismatch normally means a bug. Under a
        # deliberate cohort exclusion the shrink is the POINT, so the npz
        # carries `excluded_aki` and the guard reads it rather than being
        # loosened for both cases. Refusing an intended exclusion and
        # accepting an accidental one are both failures; this tells them apart.
        if bool(targets["cohort_excluded_aki"].iloc[0]):
            print(f"  {n0 - len(lab):>6,}  dropped by the cohort's AKI "
                  f"exclusion, which is intended")
        else:
            raise SystemExit(
                f"REJECTED: {n0 - len(lab)} biopsies have tiles but no teacher "
                f"target, and the imaged build carries no exclusion flag. Every "
                f"imaged biopsy must appear in it; a silent inner join here "
                f"would quietly shrink the cohort.")
    return lab


def fixed_batch(reader, scan_lists, max_tiles, rng=None):
    """(tiles, mask) padded to EXACTLY max_tiles, so the shape never varies.

    `bg.pad_batch` pads to whichever bag in the batch happens to be longest, so
    consecutive batches have different tile counts -- and `nnx.jit` compiles a
    fresh kernel per shape. Measured: the first student run produced zero
    completed fits in 11 minutes on an L4, because it was recompiling rather
    than training. Padding to a constant width means one compilation for the
    whole run.

    Padding up is masked and harmless: added tiles take exactly zero attention
    weight, which `test_abmil` pins.

    Cutting DOWN is not harmless, and `rng` is what decides how. Measured
    2026-08-10: at max_tiles=512, 84% of biopsies are over the cap and 67% of
    all tiles fall outside it (median biopsy 1,038 tiles, max 10,618). With no
    rng `pad_batch` keeps the FIRST 512 in scan order, which is a position on
    the slide, not a sample of it. Training must therefore pass an rng -- the
    random subsample is 4.4's documented augmentation and eval_image passes one
    here. Evaluation passes none, so a reported score is reproducible.
    """
    x, m = bg.pad_batch([reader.bag(s) for s in scan_lists], max_tiles, rng)
    n, w, d = x.shape
    if w < max_tiles:
        x = np.concatenate([x, np.zeros((n, max_tiles - w, d), x.dtype)], axis=1)
        m = np.concatenate([m, np.zeros((n, max_tiles - w), m.dtype)], axis=1)
    return x, m


EMB = "temb_"


def align_loss(proj, target):
    """1 - cosine similarity, averaged over the batch.

    Cosine and not squared error: the teacher's pooled vector has no meaningful
    scale -- it feeds a linear head that can absorb any rescaling -- so matching
    its MAGNITUDE would spend the student's capacity on an artefact of the
    teacher's initialisation.
    """
    a = proj / jnp.maximum(jnp.linalg.norm(proj, axis=-1, keepdims=True), 1e-8)
    b = target / jnp.maximum(jnp.linalg.norm(target, axis=-1, keepdims=True), 1e-8)
    return jnp.mean(1.0 - jnp.sum(a * b, axis=-1))


def loss_fn(model, tiles, tmask, y, mask, t2, t5, alpha, deterministic=False):
    """alpha * outcome + (1 - alpha) * distillation.

    Both halves come from `spie.models.hazard`, and the distillation half is
    shared with the morphometry student in `eval_mlp` -- see `hazard.distil`
    for what it is and why it is on the cloglog scale. The results table sets
    a distilled tissue row beside a distilled morphometry row, so the two arms
    have to be distilling the same quantity for that to be a comparison.
    """
    logits = model(tiles, tmask, deterministic=deterministic)
    outcome = hazard.loss(logits, y, mask)
    distil = hazard.distil(logits, t2, t5)
    return alpha * outcome + (1.0 - alpha) * distil, (outcome, distil)


def aligned_loss_fn(model, tiles, tmask, y, mask, t2, t5, temb, alpha, beta,
                    deterministic=False):
    """The scalar objective plus beta * (1 - cosine) against the teacher vector.

    Added to the scalar loss rather than replacing it. The scalar arm is the
    one result we have that survives cross-validation, so arm 3 is built to be
    able to improve on it and not to gamble it.
    """
    logits, proj = model.aligned(tiles, tmask, deterministic=deterministic)
    outcome = hazard.loss(logits, y, mask)
    distil = hazard.distil(logits, t2, t5)
    return (alpha * outcome + (1.0 - alpha) * distil
            + beta * align_loss(proj, temb)), (outcome, distil)


def student_model(cfg, seed, teacher_dim=0):
    """The architecture one seed of one arm is fitted with.

    Lifted out of `fit` so that "the config reaches the model" is a testable
    sentence rather than a line in the middle of a training loop that only a
    GPU run can exercise. `head_depth` was added on 2026-08-13 and a config key
    that never reaches its constructor is the quietest possible failure: the
    experiment runs, costs its GPU time, writes a table, and measures nothing.

    `teacher_dim` of 0 means the scalar arms, which have no projection.
    """
    if teacher_dim:
        return ABMIL_aligned(cfg.tile_dim, cfg.width, teacher_dim,
                             nnx.Rngs(seed), dropout=cfg.dropout,
                             head_depth=cfg.head_depth)
    return ABMIL_hazard(cfg.tile_dim, cfg.width, nnx.Rngs(seed),
                        dropout=cfg.dropout, head_depth=cfg.head_depth)


def fit(tr, reader, cfg, alpha, seed, mu, sd, beta=0.0):
    """One student on the frame given. Early stopping on an inner split of it.

    Takes the training frame explicitly rather than filtering `split` itself,
    so the cross-validation below can hand it a fold instead of the whole
    development set. A function that decides its own training rows cannot be
    cross-validated.
    """
    tr = tr.reset_index(drop=True)
    y, mask = hazard.targets(tr.time_days.to_numpy(float),
                             tr.event.to_numpy(bool))
    t2 = np.clip(tr.teacher_r2.to_numpy(float), 1e-6, 1 - 1e-6)
    t5 = np.clip(tr.teacher_r5.to_numpy(float), 1e-6, 1 - 1e-6)

    parts = H.folds(tr.event.to_numpy(bool),
                    max(2, round(1 / cfg.inner_fraction)), seed)
    hold = parts[0]
    keep = np.setdiff1d(np.arange(len(tr)), hold)
    print(f"    fit on {len(keep)}, early-stop on {len(hold)} "
          f"({int(tr.event.to_numpy(bool)[hold].sum())} events)")

    emb_cols = [c for c in tr.columns if c.startswith(EMB)]
    if beta > 0 and not emb_cols:
        raise SystemExit(
            "REJECTED: alignment asked for but the teacher embedding "
            "columns are absent. teacher_targets must run first.")
    temb = tr[emb_cols].to_numpy("float32") if beta > 0 else None
    model = student_model(cfg, seed, len(emb_cols) if beta > 0 else 0)
    opt = nnx.Optimizer(
        model, optax.adamw(learning_rate=cfg.lr, weight_decay=cfg.weight_decay),
        wrt=nnx.Param)

    def batch_of(idx, sample_rng=None):
        tiles, tmask = fixed_batch(reader, tr.scan_ids.iloc[idx], cfg.max_tiles,
                                   sample_rng)
        tiles = (tiles - mu) / sd * tmask[..., None]
        return jnp.asarray(tiles), jnp.asarray(tmask)

    @nnx.jit
    def step(m, o, tiles, tmask, yy, kk, a2, a5):
        (loss, parts_), grads = nnx.value_and_grad(loss_fn, has_aux=True)(
            m, tiles, tmask, yy, kk, a2, a5, alpha, False)
        o.update(m, grads)
        return loss, parts_

    @nnx.jit
    def step_aligned(m, o, tiles, tmask, yy, kk, a2, a5, te):
        (loss, parts_), grads = nnx.value_and_grad(aligned_loss_fn, has_aux=True)(
            m, tiles, tmask, yy, kk, a2, a5, te, alpha, beta, False)
        o.update(m, grads)
        return loss, parts_

    rng = np.random.default_rng(seed)
    best, best_state, since = np.inf, None, 0
    t0 = _time.time()
    for epoch in range(cfg.epochs):
        order = rng.permutation(keep)
        for s in range(0, len(order), cfg.batch_size):
            i = order[s:s + cfg.batch_size]
            tiles, tmask = batch_of(i, rng)
            if beta > 0:
                step_aligned(model, opt, tiles, tmask, jnp.asarray(y[i]),
                             jnp.asarray(mask[i]), jnp.asarray(t2[i]),
                             jnp.asarray(t5[i]), jnp.asarray(temb[i]))
            else:
                step(model, opt, tiles, tmask, jnp.asarray(y[i]),
                     jnp.asarray(mask[i]), jnp.asarray(t2[i]), jnp.asarray(t5[i]))
        # held-out criterion is the SAME blended objective being optimised;
        # stopping on one half while training the other picks the wrong epoch
        hv = []
        for s in range(0, len(hold), cfg.eval_batch):
            i = hold[s:s + cfg.eval_batch]
            # deterministic: the early-stopping criterion must not wobble
            # because a different random 512 tiles were drawn this epoch
            tiles, tmask = batch_of(i)
            if beta > 0:
                l, _ = aligned_loss_fn(
                    model, tiles, tmask, jnp.asarray(y[i]), jnp.asarray(mask[i]),
                    jnp.asarray(t2[i]), jnp.asarray(t5[i]),
                    jnp.asarray(temb[i]), alpha, beta, True)
            else:
                l, _ = loss_fn(model, tiles, tmask, jnp.asarray(y[i]),
                               jnp.asarray(mask[i]), jnp.asarray(t2[i]),
                               jnp.asarray(t5[i]), alpha, True)
            hv.append(float(l))
        hl = float(np.mean(hv))
        if hl < best - cfg.min_delta:
            best, since = hl, 0
            best_state = jax.tree.map(np.array, nnx.state(model, nnx.Param))
        else:
            since += 1
        # every epoch, not every tenth: without it there is no way to compute a
        # rate while a job is in flight, which is exactly what was asked for and
        # could not be answered on the first run.
        print(f"      epoch {epoch:>3}  held-out {hl:.5f}"
              f"{'  *' if since == 0 else ''}  "
              f"{_time.time() - t0:.0f}s", flush=True)
        if since >= cfg.patience:
            break
    if best_state is not None:
        nnx.update(model, jax.tree.map(jnp.asarray, best_state))
    print(f"    stopped at epoch {epoch}, held-out {best:.5f}, "
          f"{_time.time() - t0:.0f}s")
    return model


def scored(risk, t, e):
    """Every metric this file reports, each on the risk ITS horizon ranks.

    `risk` is {horizon: risk at that horizon} over `H.RISK_HORIZONS`, and it
    is one argument rather than two so that a horizon cannot be added to the
    table without an arm being asked for its ranking there.

    THIS FILE USED TO SCORE ALL OF THEM ON `p5`. `default_metrics` returns
    callables of one prediction array, so the loop that filled a row handed it
    the five-year risk and `auc_2yr` came back as the two-year AUC OF THE
    FIVE-YEAR RISK -- measured on the 2026-08-11 run, 0.786 reported against
    0.819 correct for distilled tiles and 0.621 against 0.714 for direct, so
    the distillation gain on that metric read 0.165 where it is 0.105.
    `c_index`, `uno_c` and `brier_5yr` were unaffected: all three rank on the
    five-year risk anyway, which is exactly what made the defect invisible.

    It is the SECOND time this project has scored a two-year AUC on a five-year
    risk -- `paired_bootstrap` had it until 2026-08-11 -- and both instances had
    the same cause, a metric named for a horizon being handed a risk chosen by
    the caller. So the binding lives in one place now: `eval_kfre.score`, which
    takes both columns and is what `eval_mlp` and `eval_image` already used.
    Those two were never wrong.

    `n_2yr` and `n_5yr` come with it, and they matter more than they look. On
    the held-out 75 the five-year AUC rests on 25 cases against 13 controls --
    37 of the 75 are censored before the horizon and are in neither group. A
    column reporting an AUC without them is reporting a number whose
    denominator is invisible.
    """
    p5 = risk[5.0]
    row = dict(score(H.rank_of(risk), risk[2.0], p5, t, e, None))
    # the name this file has always written, and what the tables read
    row["harrell_c"] = row.pop("c_index")
    row["uno_c"] = float(H.uno_c(p5, t, e, tau=5 * YEAR))
    row["brier_5yr"] = float(H.brier(p5, t, e, 5 * YEAR))
    return row


def predict(model, lab, reader, cfg, mu, sd):
    """Score whole bags. NO cap, and no fixed shape.

    bags.py states the rule this restores: "scoring must see the whole bag or
    the reported number is an average over an arbitrary sample rather than a
    prediction about a patient." `fixed_batch` was applied here as well as in
    training, so every reported tile score was computed on the first 512 tiles
    of a median-1,038-tile biopsy -- a position on the slide.

    The fixed shape exists to stop `nnx.jit` recompiling per batch. Nothing
    here is jitted: the model is called directly in eval mode, so a variable
    tile count costs nothing but a retrace of an already-cheap forward pass.
    eval_image scores whole bags for the same reason.
    """
    out = []
    for s in range(0, len(lab), cfg.eval_batch):
        sub = lab.iloc[s:s + cfg.eval_batch]
        tiles, tmask = bg.pad_batch([reader.bag(x) for x in sub.scan_ids])
        tiles = (tiles - mu) / sd * tmask[..., None]
        out.append(np.asarray(model(jnp.asarray(tiles), jnp.asarray(tmask),
                                    deterministic=True)))
    logits = np.concatenate(out)
    return hazard.risks_at(logits, H.RISK_HORIZONS)


def save(model, cfg, arm, seed, alpha, beta, mu, sd, out):
    """This student's weights, under a name that says which student it is.

    Three arms, three seeds and two representations share one output
    directory, so every one of those goes in the filename: `student_distil`
    at seed 202 on tiles and the same arm on slides are different models and
    must not be one file.

    The tile standardiser travels with the weights for the reason the
    teacher's does -- it was fitted on this run's development bags, and a
    re-derived one would feed the student differently-scaled tiles than it saw
    in training.
    """
    name = ckpt.stem(arm, cfg.representation, f"seed{seed}") + ".npz"
    return ckpt.save_model(
        Path(out) / name, model, centre=mu, scale=sd,
        arm=arm, representation=cfg.representation, aligned=np.bool_(beta > 0),
        tile_dim=np.int32(cfg.tile_dim), width=np.int32(cfg.width),
        # The parameters are stored POSITIONALLY, so the loader has to rebuild
        # the same architecture before it can refill them. A depth-2 head has
        # two more arrays than a depth-1 one, and without this key the loader
        # would build the shallow head and refuse the file with a leaf-count
        # error that says nothing about why -- or worse, on some future
        # architecture, match by count and load the wrong layers.
        head_depth=np.int32(cfg.head_depth),
        dropout=np.float32(cfg.dropout), max_tiles=np.int32(cfg.max_tiles),
        alpha=np.float32(alpha), beta=np.float32(beta), seed=np.int32(seed),
        teacher=str(cfg.teacher))


def load_student(path):
    """Rebuild a saved student. Returns (model, meta).

    This is what makes a figure a re-score rather than a retrain: the arm the
    paper reports can be reloaded and applied to new rows without fitting it
    again, which was impossible for every arm but the teacher until these
    checkpoints existed.
    """
    z = ckpt.open_checkpoint(path)
    meta = {k: z[k] for k in ("centre", "scale", "arm", "representation",
                              "aligned", "tile_dim", "width", "dropout",
                              "max_tiles", "alpha", "beta", "seed", "teacher")}
    if bool(meta["aligned"]):
        raise SystemExit(
            f"REFUSING TO LOAD: {path} is an alignment arm, whose projection "
            f"head width is not recorded. Reload it from eval_student itself.")
    # Absent on every checkpoint written before 2026-08-13, and those are all
    # depth 1: the key was added in the same commit as the option, so a file
    # without it cannot be a deep-headed one. This is the only default in this
    # loader, and it is safe for that reason and not as a convenience.
    meta["head_depth"] = z["head_depth"] if "head_depth" in z else np.int32(1)
    model = ABMIL_hazard(int(meta["tile_dim"]), int(meta["width"]),
                         nnx.Rngs(0), dropout=float(meta["dropout"]),
                         head_depth=int(meta["head_depth"]))
    return ckpt.refill(model, z, path), meta


def write_figure_inputs(per, cfg, outdir):
    """One `predictions_validation_<arm>.csv` per arm, the shape figures.py reads.

    `figures.py` draws any arm against any other by reading
    `output/predictions_validation_<name>.csv` with the three columns
    `eval-kfre` and `eval-mlp` write. The student wrote only its own stacked
    per-row file, so its arms could not be drawn against KFRE-4 at all without
    a second schema in the figure code. This writes the convention instead.

    Seeds are averaged, because the metrics table above averages them too and a
    figure that disagreed with the table beside it would be worse than no
    figure. The representation is in the name because tiles and WSI are
    separate runs that would otherwise overwrite each other.
    """
    cols = [f"rank_{h}yr" for h in H.AUC_HORIZONS] + ["risk_2yr", "risk_5yr"]
    for name, g in per.groupby("arm"):
        m = g.groupby("patient_id", sort=False)[cols].mean()
        # a patient biopsied twice would be averaged across two pieces of
        # tissue here, which is a rule nobody has agreed to. Today the frozen
        # validation split has no such patient; if that changes, this stops.
        biopsies = g[g.seed == g.seed.iloc[0]].bkey.nunique()
        if biopsies != len(m):
            raise SystemExit(
                f"REFUSING TO WRITE: {biopsies} validation biopsies collapse "
                f"to {len(m)} patients, so at least one patient carries two. "
                f"Decide whether the figure averages them or keeps the first "
                f"before writing a file that silently averages.")
        m = m.reset_index()
        path = outdir / f"predictions_validation_{name}_{cfg.representation}.csv"
        rank = {h: m[f"rank_{h}yr"].to_numpy() for h in H.AUC_HORIZONS}
        write(m, rank, m.risk_2yr.to_numpy(), m.risk_5yr.to_numpy(), path)
        print(f"wrote {path}")


def main(argv=None):
    cfg = load_config("student", sys.argv[1:] if argv is None else argv)
    targets = teacher_targets(cfg)
    lab = rows(cfg, targets)
    # one code path, two representations. A second training loop for WSI would
    # confound the tile-vs-slide comparison with an implementation difference.
    if cfg.representation == "wsi":
        reader = bg.SlideReader(cfg.slide_dim)
        cfg.tile_dim, cfg.max_tiles = cfg.slide_dim, cfg.max_slides
        print(f"\nrepresentation: WSI -- {cfg.slide_dim}-d slide embeddings, "
              f"up to {cfg.max_slides} slides per biopsy. No tile cap applies.")
    elif cfg.representation == "tiles":
        reader = bg.BagReader(cfg.tile_dim)
        print(f"\nrepresentation: tiles -- {cfg.tile_dim}-d, "
              f"capped at {cfg.max_tiles} per biopsy")
    else:
        raise SystemExit(
            f"representation must be 'tiles' or 'wsi', not "
            f"{cfg.representation!r}")
    dev = lab[lab.split == "development"]
    # scan_ids.tolist() is ALREADY a list of per-biopsy scan lists, which
    # is what standardiser iterates. Wrapping it in another list handed it
    # one item that was a list-of-lists, and BagReader keys its cache on a
    # sorted tuple -- unhashable. Same call shape as eval_image line 200.
    mu, sd = bg.standardiser(reader, dev.scan_ids.tolist())

    val = lab[lab.split == "validation"].reset_index(drop=True)
    # Every arm in the table is scored on one row set, and morphometry is the
    # arm that binds it: it is missing for 13 of 296 biopsies, so the naive
    # arms sit on 75 where this one would otherwise sit on 76. Fitting is left
    # alone -- see hold_to_common.
    if cfg.common_rows:
        val = hold_to_common(val, label="validation")
    t, e = val.time_days.to_numpy(float), val.event.to_numpy(bool)
    # Checked HERE and not where it is read, which is after every fit. The
    # `teacher_applied` row scores EVERY reported horizon and reads these
    # columns at the very end of the stage; a missing one would throw away the
    # GPU time rather than the first second of it. Same lesson as the path
    # checks in run_all.sh, and it has cost this project three runs.
    #
    # Derived from `H.RISK_HORIZONS` rather than listed, so adding a horizon to
    # the table cannot leave this guard checking the old set -- which is the
    # exact way a stale imaged build would get through: it carries `teacher_r2`
    # and `teacher_r5` and not the two that arrived on 2026-08-12.
    want = [f"teacher_r{h:g}" for h in H.RISK_HORIZONS]
    missing = [c for c in want if c not in val.columns]
    if missing:
        raise SystemExit(
            f"the held-out frame has no {', '.join(missing)}, so the "
            f"teacher_applied row cannot be scored on every reported horizon "
            f"({', '.join(str(h) for h in H.RISK_HORIZONS)} years). `rows()` "
            f"merges them in from `teacher_targets`; a run reaching here "
            f"without them has a stale imaged build or a merge that dropped "
            f"the suffix. Columns present: {sorted(val.columns)[:12]}")
    # `H.seeds` since 2026-08-11, not a parse of our own. This file already
    # fitted three seeds; `eval_mlp` and `eval_image` read a scalar `seed: 42`
    # and fitted one, and rows from all three went into one table. One
    # implementation is what stops that recurring.
    seeds = H.seeds(cfg)

    out_rows, per_row = [], []
    for seed in seeds:
        for name, alpha, beta in (("student_distil", cfg.alpha, 0.0),
                                  ("student_direct", 1.0, 0.0),
                                  ("student_aligned", cfg.alpha, cfg.beta)):
            if beta > 0 and not cfg.align:
                continue
            print(f"\n=== {name} seed={seed} alpha={alpha} beta={beta} ===")
            model = fit(lab[lab.split == "development"], reader, cfg,
                        alpha, seed, mu, sd, beta)
            if cfg.save_to:
                save(model, cfg, name, seed, alpha, beta, mu, sd, cfg.save_to)
            r = predict(model, val, reader, cfg, mu, sd)
            row = {"arm": name, "seed": seed, "alpha": alpha, "beta": beta,
                   "n": len(val), "events": int(e.sum())}
            row.update(scored(r, t, e))
            # agreement with the target is the distillation's OWN diagnostic,
            # separate from whether it predicts the outcome well
            row["spearman_vs_teacher"] = float(pd.Series(r[5.0]).corr(
                val.teacher_r5, method="spearman"))
            out_rows.append(row)
            # per-row predictions, so a site or subgroup breakdown can be cut
            # later without retraining. Asked for a UF/IU split and could not
            # give one: only aggregates were being written.
            # risk_2yr was computed and dropped on the floor here, so the
            # two-year panel of every figure was undrawable from this file and
            # only the five-year one could be made. `predict` returns every
            # reported horizon; keep every one of them, for the same reason.
            #
            # THE SAME COLUMN NAMES `eval_kfre.write` uses, because
            # `paired_bootstrap` reads this file for the per-seed intervals and
            # the mean file for the ensembled ones. One naming or the loader
            # needs a rule per file kind, which is the shape of every mismatch
            # this project has hit: `rank_Nyr` is what an AUROC at N years
            # ranks on, `risk_2yr` and `risk_5yr` are the two probabilities.
            per_row.append(pd.DataFrame({
                "arm": name, "seed": seed, "bkey": val.bkey.values,
                "patient_id": val.patient_id.values,
                "cohort": val.cohort.values, "split": "validation",
                "time_days": t, "event": e.astype(int),
                **{f"rank_{h}yr": v for h, v in H.rank_of(r).items()},
                "risk_2yr": r[2.0], "risk_5yr": r[5.0],
                "teacher_r5": val.teacher_r5.values,
                "kfre4_risk_2y": val.get("kfre4_risk_2y", pd.Series(index=val.index)).values,
                "kfre4_risk_5y": val.get("kfre4_risk_5y", pd.Series(index=val.index)).values,
            }))
            print(f"  C={row.get('harrell_c', float('nan')):.4f}  "
                  f"AUC5={row.get('auc_5yr', float('nan')):.4f}  "
                  f"rho(teacher)={row['spearman_vs_teacher']:.3f}")

    # the target itself, and the standing comparator
    row = {"arm": "teacher_applied", "seed": -1, "alpha": np.nan,
           "n": len(val), "events": int(e.sum())}
    # the teacher carries every horizon too -- `teacher_targets` emits one
    # column per `H.RISK_HORIZONS` from the same forward pass, and they were
    # going unread here for the same reason `risk_2yr` was
    row.update(scored({float(h): val[f"teacher_r{h:g}"].to_numpy(float)
                       for h in H.RISK_HORIZONS}, t, e))
    row["spearman_vs_teacher"] = 1.0
    out_rows.append(row)

    res = pd.DataFrame(out_rows)
    outdir = Path(cfg.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    # The representation is in the filename because the two runs that fill the
    # table are `representation=tiles` then `representation=wsi`, back to back,
    # into one outdir -- which is exactly what scripts/run_all.sh does. Under
    # one fixed name the second run silently replaced the first one's metrics
    # table while both runs' prediction files survived, so the table and the
    # predictions beside it were on different representations.
    table = outdir / f"student_{cfg.representation}.csv"
    preds = outdir / f"student_predictions_{cfg.representation}.csv"
    res.to_csv(table, index=False)
    if per_row:
        per = pd.concat(per_row, ignore_index=True)
        per.to_csv(preds, index=False)
        print(f"wrote {preds}")
        write_figure_inputs(per, cfg, outdir)

    print(f"\n{'arm':<18}{'C mean':>9}{'min':>8}{'max':>8}{'AUC5':>8}"
          f"{'rho':>8}")
    for arm, g in res.groupby("arm"):
        print(f"{arm:<18}{g.harrell_c.mean():>9.4f}{g.harrell_c.min():>8.4f}"
              f"{g.harrell_c.max():>8.4f}{g.auc_5yr.mean():>8.4f}"
              f"{g.spearman_vs_teacher.mean():>8.3f}")
    print(f"\nwrote {table}")
    print("\nThe comparison that matters is student_distil vs student_direct on "
          "the SAME split and seeds. teacher_applied is the target, and so the "
          "student's ceiling rather than a competitor.")


if __name__ == "__main__":
    main()
