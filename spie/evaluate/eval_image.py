"""Step 4.4 -- the direct-supervision imaging baseline. The control.

GigaPath tile embeddings, gated attention pooling, the step 4.1 hazard head,
trained on the imaged cohort. The plan calls this "not a formality": it is what
every 4.5 distillation number is read against, and without it there is no way
to say the distillation did anything.

Three arms, all on the SAME rows, the same discipline step 4.3 used:

    image_abmil   attention over tiles
    image_mean    the identical encoder and head, mean over tiles instead --
                  so "attention helped" is a measurement rather than a claim
    kfre4         published KFRE as the reference, recomputed here

**The imaging arm is the only one with full coverage, and that is the point.**
All 296 biopsies have at least one slide (job 38980662). Morphometry reaches
283. KFRE reaches 155 of 295 imaged patients. So this file reports two row
sets: every biopsy, and the subset KFRE can also score. The first is what the
arm can do; the second is the only honest head-to-head.

**Bags are subsampled while fitting and never while scoring.** Sampling tiles
is regularisation, not data -- it makes more views of 296
biopsies, not more biopsies. A score computed on a random subsample would also
not be reproducible, which is reason enough on its own.

**Early stopping is on the development loss, not on validation.** There is one
held-out set and it is spent once. An arm stopped on the number it is then
reported against has no held-out set left.

A SEED LIST, NOT ONE SEED, SINCE 2026-08-11. This file fitted once at
`seed: 42` while `eval_student` fitted at 101/202/303, and the paper put rows
from both in one table. Neither the split nor the row set moves with `seed` --
the split is drawn once at `cohort.seed` and frozen into `data/labels.csv`,
which this file reads and never redraws -- so that was a precision mismatch and
not a validity one. It is still not something a caption should have to explain,
so `seeds` is now the same list `configs/naive` and `configs/student` carry, one
fit per seed, and the reported row is their mean. HOW MANY is in
`configs/image/config.yaml` and deliberately not here: this sentence said
"three" until 2026-08-12, by which time the file carried twenty.

NO CROSS-VALIDATION. It ran here until 2026-08-12 -- 5 folds x 3 repeats x 2
arms, the expensive part of this stage -- and went on no table, because only
held-out numbers are reported (DECIDED 2026-08-11). Intervals come from
`paired_bootstrap`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from flax import nnx

from spie.config import LABELS, ROOT, YEAR, load_config
from spie.data import bags as bg
from spie.data.dataloader import hold_to_common, hold_to_g3
from spie.evaluate import harness as H
from spie.evaluate.eval_kfre import kfre_rank, score
from spie.models import checkpoint as ckpt
from spie.models import hazard
from spie.models.abmil import ABMIL_hazard, MeanPool_hazard
from spie.models.kfre import kfre4_from

ARMS = {"abmil": ABMIL_hazard, "mean": MeanPool_hazard}


def rows(cfg):
    """The imaged cohort with its tile bags located, plus the KFRE reference."""
    lab = bg.biopsy_scans()
    lab["kfre4_risk_2y"] = kfre4_from(lab, 2)
    lab["kfre4_risk_5y"] = kfre4_from(lab, 5)

    # The G3a+ sensitivity cohort, applied before anything counts rows so that
    # every number printed below describes the cohort actually fitted. Both
    # splits, unlike common_rows -- see `dataloader.hold_to_g3`. eval_student's
    # `rows` delegates here, so this one line restricts the direct and the
    # distilled tissue experiments together, and the teacher_applied row it
    # writes beside them, which is what makes the three comparable under the
    # restriction.
    if cfg.g3_only:
        lab = hold_to_g3(lab, label="imaged cohort")

    empty = lab[lab.n_scans == 0]
    if len(empty):
        print(f"{len(empty)} biopsies have no scan in the record set: "
              f"{empty.bkey.tolist()[:5]}")
        if (empty.split == "validation").any():
            raise SystemExit(
                "REJECTED: a validation biopsy has no tiles. A held-out set "
                "the arm cannot score is not a held-out set.")
    lab = lab[lab.n_scans > 0].reset_index(drop=True)
    print(f"\n{len(lab)} biopsies with tiles "
          f"({lab.patient_id.nunique()} patients, {int(lab.event.sum())} events)")
    print(lab.groupby(["cohort", "split"]).agg(
        n=("bkey", "size"), events=("event", "sum"),
        median_scans=("n_scans", "median")).to_string())
    return lab


def fit(model, reader, scans, time, event, cfg, mu, sd, rng, *, seed):
    """Full training loop over bags, minibatched by patient.

    `seed` is keyword-only and required: it draws the inner early-stopping fold,
    and it is a different thing from `rng`, which is minibatch order. Both come
    from the same seed at every call site, and passing it rather than reading
    `cfg.seed` is what lets one process fit the same arm at three seeds.

    Minibatching by patient is exactly what step 4.1 chose the discrete-time
    head FOR: the loss is decomposable over samples, so a batch of eight bags
    is eight patients' worth of gradient rather than eight patients standing in
    for a global risk set the way a Cox partial likelihood would need.

    **Early stopping watches an INNER split carved out of the training rows.**
    The first version of this watched the training loss, and the run showed
    exactly why that is useless: the loss fell to 0.0037 and development AUC
    reached 1.000 at both horizons, so the criterion never fired and the model
    memorised all 220 bags. A training loss on a network with more parameters
    than patients decreases monotonically and says nothing about when to stop.

    The inner split is stratified on event and comes out of the TRAINING rows
    only. The frozen validation split is not touched: there is one held-out set,
    it is spent once, and an arm stopped on the number it is then reported
    against has no held-out set left to pay for the choice.
    """
    y, mask = hazard.targets(time, event)

    inner = int(round(cfg.inner_fraction * len(scans)))
    if inner >= cfg.batch_size and event.sum() > 4:
        parts = H.folds(event, max(2, round(1 / cfg.inner_fraction)), seed)
        hold = parts[0]
        keep = np.setdiff1d(np.arange(len(scans)), hold)
    else:
        # too few rows to carve one; stop on the training loss and SAY so
        print("    inner split too small; stopping on the training loss")
        hold, keep = np.arange(0), np.arange(len(scans))

    train_scans = [scans[i] for i in keep]
    hold_scans = [scans[i] for i in hold]
    y_tr, mask_tr = y[keep], mask[keep]
    y_ho, mask_ho = y[hold], mask[hold]
    scans, y, mask = train_scans, y_tr, mask_tr
    n = len(scans)
    # `wrt` is required from flax 0.11 on, and eval_mlp already passes it
    opt = nnx.Optimizer(
        model, optax.adamw(learning_rate=cfg.lr, weight_decay=cfg.weight_decay),
        wrt=nnx.Param)

    def loss_fn(m, tiles, tmask, yy, mm):
        logits = m(tiles, tmask, deterministic=False)
        return hazard.loss(logits, yy, mm)

    def held_loss():
        """Masked BCE on the inner split, whole bags and in eval mode."""
        if not len(hold_scans):
            return None
        total, seen = 0.0, 0
        for s in range(0, len(hold_scans), cfg.eval_batch):
            sl = slice(s, s + cfg.eval_batch)
            tiles, tmask = bg.pad_batch([reader.bag(x) for x in hold_scans[sl]])
            tiles = (tiles - mu) / sd * tmask[..., None]
            logits = model(jnp.asarray(tiles), jnp.asarray(tmask),
                           deterministic=True)
            total += float(hazard.loss(logits, jnp.asarray(y_ho[sl]),
                                       jnp.asarray(mask_ho[sl])))
            seen += 1
        return total / max(seen, 1)

    best, best_epoch, patience = np.inf, -1, 0
    best_state = nnx.state(model, nnx.Param)
    for epoch in range(cfg.epochs):
        order = rng.permutation(n)
        total, seen = 0.0, 0
        for s in range(0, n, cfg.batch_size):
            idx = order[s:s + cfg.batch_size]
            raw = [reader.bag(scans[i]) for i in idx]
            tiles, tmask = bg.pad_batch(raw, cfg.max_tiles, rng)
            tiles = (tiles - mu) / sd * tmask[..., None]
            args = (jnp.asarray(tiles), jnp.asarray(tmask),
                    jnp.asarray(y[idx]), jnp.asarray(mask[idx]))
            batch_loss, grads = nnx.value_and_grad(loss_fn)(model, *args)
            opt.update(model, grads)      # nnx mutates in place
            total += float(batch_loss)
            seen += 1
        train_loss = total / max(seen, 1)
        watch = held_loss()
        watch = train_loss if watch is None else watch

        if watch < best - cfg.min_delta:
            best, best_epoch, patience = watch, epoch, 0
            # keep the weights, not just the epoch number: stopping late and
            # reporting the last model is not early stopping
            best_state = jax.tree.map(np.array, nnx.state(model, nnx.Param))
        else:
            patience += 1
        if cfg.verbose and (epoch % 10 == 0 or epoch == cfg.epochs - 1):
            print(f"    epoch {epoch:>3}  train {train_loss:.4f}  "
                  f"inner {watch:.4f}", flush=True)
        if patience >= cfg.patience:
            break

    nnx.update(model, best_state)
    print(f"    best inner loss {best:.4f} at epoch {best_epoch}; "
          f"weights restored to it. Inner split, never validation.")
    return model


def predict(model, reader, scans, cfg, mu, sd):
    """{horizon: risk} for every bag, every reported horizon, whole bags and in
    eval mode."""
    out = {float(h): [] for h in H.RISK_HORIZONS}
    for s in range(0, len(scans), cfg.eval_batch):
        raw = [reader.bag(x) for x in scans[s:s + cfg.eval_batch]]
        tiles, tmask = bg.pad_batch(raw)          # no cap, no rng: whole bags
        tiles = (tiles - mu) / sd * tmask[..., None]
        logits = model(jnp.asarray(tiles), jnp.asarray(tmask),
                       deterministic=True)
        for h, v in hazard.risks_at(logits, H.RISK_HORIZONS).items():
            out[h].append(v)
    return {h: np.concatenate(v) for h, v in out.items()}


def build(kind, cfg, seed):
    return ARMS[kind](cfg.tile_dim, cfg.width, nnx.Rngs(seed), cfg.dropout)


def save(model, cfg, kind, seed, mu, sd, out):
    """The fitted arm, with the tile standardiser it was fitted under.

    `kind` is in the name because abmil and mean share this directory and are
    different models. One file per (arm, seed), and every one of them is a
    reported fit.
    """
    return ckpt.save_model(
        Path(out) / (ckpt.stem("image", kind, f"seed{seed}") + ".npz"), model,
        centre=mu, scale=sd, arm=kind, tile_dim=np.int32(cfg.tile_dim),
        width=np.int32(cfg.width), dropout=np.float32(cfg.dropout),
        max_tiles=np.int32(cfg.max_tiles), seed=np.int32(seed))


def load_image(path):
    """Rebuild a saved direct-supervision arm. Returns (model, meta)."""
    z = ckpt.open_checkpoint(path)
    meta = {k: z[k] for k in ("centre", "scale", "arm", "tile_dim", "width",
                              "dropout", "max_tiles", "seed")}
    model = ARMS[str(meta["arm"])](int(meta["tile_dim"]), int(meta["width"]),
                                   nnx.Rngs(0), float(meta["dropout"]))
    return ckpt.refill(model, z, path), meta


def run_arm(kind, reader, dev, val, cfg, *, seed):
    """One arm at one seed. The seed loop is `main`'s."""
    rng = np.random.default_rng(seed)
    mu, sd = bg.standardiser(reader, dev.scan_ids.tolist())
    model = build(kind, cfg, seed)
    print(f"  {kind}: fitting on {len(dev)} bags, seed {seed}", flush=True)
    fit(model, reader, dev.scan_ids.tolist(),
        dev.time_days.to_numpy(float), dev.event.to_numpy(bool),
        cfg, mu, sd, rng, seed=seed)
    if cfg.save_to:
        save(model, cfg, kind, seed, mu, sd, ROOT / cfg.save_to)
    return (predict(model, reader, dev.scan_ids.tolist(), cfg, mu, sd),
            predict(model, reader, val.scan_ids.tolist(), cfg, mu, sd))


def report_row(arm, split, rank, p2, p5, t, e, cfg, seed):
    """One measured row. `seed` is -1 for an arm that has none, as in
    `eval_student`'s `teacher_applied` row: KFRE is published coefficients and
    is not fitted here, so leaving its seed blank would put a NaN in an integer
    column and inviting a reader to average it would be worse.

    `rank` is the horizon-to-ranking mapping `score` takes, and it comes from
    the CALLER rather than from `p5` here, because the two arms in this file
    build it differently: a hazard-head arm ranks at each horizon by its own
    risk there, and KFRE has one ordering at every horizon.
    """
    p5 = np.asarray(p5, float)
    ok = np.isfinite(p5)
    row = dict(arm=arm, seed=seed, split=split,
               **score(rank, p2, p5, t, e, cfg))
    row.update(p5_mean=float(np.mean(p5[ok])) if ok.any() else np.nan,
               p5_sd=float(np.std(p5[ok])) if ok.any() else np.nan)
    return row


def main():
    cfg = load_config("image", sys.argv[1:])
    out = ROOT / cfg.outdir
    out.mkdir(parents=True, exist_ok=True)

    lab = rows(cfg)
    dev = lab[lab.split == "development"].reset_index(drop=True)
    val = lab[lab.split == "validation"].reset_index(drop=True)
    # One row set for every arm in the table; morphometry is what binds it.
    # Scoring only -- the fit still sees every biopsy it can read. Note this is
    # a different restriction from `validation_common` below, which is the
    # subset KFRE can score at all.
    if cfg.common_rows:
        val = hold_to_common(val, label="validation")
    reader = bg.BagReader(cfg.tile_dim)

    tdev, edev = dev.time_days.to_numpy(float), dev.event.to_numpy(bool)
    tval, eval_ = val.time_days.to_numpy(float), val.event.to_numpy(bool)

    # One fit per (arm, seed); the reported number is the mean over seeds, and
    # `seed_mean` below prints it so a single row cannot be transcribed as one.
    fit_seeds = H.seeds(cfg)
    table, preds = [], {}
    # (rank, p2, p5) per arm, which is exactly what `report_row` takes, so the
    # common-row block below slices the three together and cannot pair one
    # arm's ranking with another's risk.
    for seed in fit_seeds:
        for kind in cfg.arms:
            rd, rv = run_arm(kind, reader, dev, val, cfg, seed=seed)
            name = f"image_{kind}"
            preds[(name, seed)] = (H.rank_of(rv), rv[2.0], rv[5.0])
            table.append(report_row(name, "development", H.rank_of(rd),
                                    rd[2.0], rd[5.0], tdev, edev, cfg, seed))
            table.append(report_row(name, "validation", *preds[(name, seed)],
                                    tval, eval_, cfg, seed))

    k2 = val.kfre4_risk_2y.to_numpy(float)
    k5 = val.kfre4_risk_5y.to_numpy(float)
    # one ordering at every horizon, from the published linear predictor --
    # see `eval_kfre.kfre_rank`. Not `rank_of`: there is no published baseline
    # survival at one or three years, so KFRE has no risk to rank by there.
    preds[("kfre4", -1)] = (kfre_rank(k5), k2, k5)
    dev_k5 = dev.kfre4_risk_5y.to_numpy(float)
    table.append(report_row("kfre4", "development", kfre_rank(dev_k5),
                            dev.kfre4_risk_2y.to_numpy(float),
                            dev_k5, tdev, edev, cfg, -1))
    table.append(report_row("kfre4", "validation", *preds[("kfre4", -1)],
                            tval, eval_, cfg, -1))

    ok = np.isfinite(k5)
    print(f"\nKFRE scores {int(ok.sum())} of {len(val)} validation bags; the "
          f"common-row block is over those {int(ok.sum())}")
    for (name, seed), (rank, p2, p5) in preds.items():
        table.append(report_row(name, "validation_common",
                                {h: np.asarray(r, float)[ok]
                                 for h, r in rank.items()},
                                np.asarray(p2)[ok], np.asarray(p5)[ok],
                                tval[ok], eval_[ok], cfg, seed))

    tab = pd.DataFrame(table)
    tab.to_csv(out / "image_metrics.csv", index=False)
    print(f"\n{'arm':<14}{'split':<20}{'seed':>6}{'n':>5}{'C':>8}{'AUC2y':>8}"
          f"{'AUC5y':>8}{'slope':>8}{'CITL5y':>9}{'risk5y':>9}{'sd':>7}")
    for r in tab.itertuples():
        print(f"{r.arm:<14}{r.split:<20}{r.seed:>6}{r.n:>5}{r.c_index:>8.3f}"
              f"{r.auc_2yr:>8.3f}{r.auc_5yr:>8.3f}{r.slope:>8.2f}"
              f"{r.citl_5yr:>+9.3f}{r.p5_mean:>9.3f}{r.p5_sd:>7.3f}")

    print(f"\nmean over seeds {fit_seeds} -- THESE are the reported rows "
          f"(kfre4 is not fitted and its seed is -1):")
    print(f"{'arm':<14}{'split':<20}{'C':>8}{'min':>8}{'max':>8}{'AUC2y':>8}"
          f"{'AUC5y':>8}{'fits':>6}")
    for (name, split), g in tab.groupby(["arm", "split"], sort=False):
        print(f"{name:<14}{split:<20}{g.c_index.mean():>8.3f}"
              f"{g.c_index.min():>8.3f}{g.c_index.max():>8.3f}"
              f"{g.auc_2yr.mean():>8.3f}{g.auc_5yr.mean():>8.3f}{len(g):>6}")

    print(f"\nwrote {out / 'image_metrics.csv'}")


if __name__ == "__main__":
    main()
