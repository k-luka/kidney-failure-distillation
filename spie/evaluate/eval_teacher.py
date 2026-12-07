"""Step 4.5, part 1: train the teacher and find out whether it beats KFRE.

The teacher is a history encoder over the ~119,000 non-imaged patients. It
exists because of one number: uACR is measured for 21.2% of them in the year
before their anchor, so a complete-case model like KFRE can be fitted on 16,706
of them and a model with masked inputs can be fitted on all 119,171. Whether
that asymmetry actually buys accuracy is what this file measures.

    eval-teacher                                  # the full encoder, 365 d
    eval-teacher arm=last_visit                   # the snapshot control
    eval-teacher history=.../history_1095d_v32.npz

THE COMPARISON THAT MATTERS IS NOT THE HEADLINE C-INDEX

A teacher scoring 0.85 on all 119,171 patients and a KFRE scoring 0.85 on the
16,706 with a full covariate set are not comparable: the second is graded on an
easier, better-measured subset. So every run reports both

    on KFRE-computable rows   teacher vs published KFRE-4, head to head
    on the rest               teacher only, because KFRE has no number here

and it is the second block that carries the argument. Coverage is the claim --
"scores every patient" -- and a model is allowed to be somewhat worse per
patient while being better overall by answering at all.

THREE CONTROLS, because "the history helped" is a claim and not an observation

    static_only   age, sex, site. If this is close, the model found base rates.
    last_visit    the single visit nearest the anchor, which is what a KFRE
                  reads. If this is close, the TRAJECTORY adds nothing over the
                  snapshot -- a finding about CKD, not a bug.
    history       the full attention encoder over every visit.
"""

from __future__ import annotations

import hashlib
import sys
import time as _time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from flax import nnx

from spie.config import BASE, YEAR, data_root, load_config
from spie.evaluate import harness as H
from spie.models import checkpoint as ckpt
from spie.models import hazard
from spie.models.history_encoder import ARMS, Standardiser


# ---------------------------------------------------------------- the data

class Data:
    """The npz `build-history` wrote, plus the split and the standardiser."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.path = Path(path)
        for k in ("x", "m", "gap", "visit_mask", "static"):
            setattr(self, k, np.asarray(z[k], "float32"))
        self.time = np.asarray(z["time_days"], "float64")
        self.event = np.asarray(z["event"]).astype(bool)
        self.site = np.asarray(z["site"]).astype(str)
        self.patient_id = np.asarray(z["patient_id"]).astype(str)
        self.kfre4 = np.asarray(z["kfre4"]).astype(bool)
        self.kfre8 = np.asarray(z["kfre8"]).astype(bool)
        self.labs = [str(s) for s in z["labs"]]
        self.window = int(z["window"])
        self.build = str(z["build"])
        print(f"\n{path}")
        print(f"  {len(self.time):>8,}  patients, {int(self.event.sum()):>7,} events "
              f"({self.event.mean():.2%})")
        print(f"  {self.x.shape[1]:>8,}  visit slots x {len(self.labs)} labs, "
              f"{self.window} d window")
        print(f"  {int(self.kfre4.sum()):>8,}  have a computable KFRE-4 "
              f"({self.kfre4.mean():.1%}) -- the rest are the coverage argument")

    def split(self, seed, val_fraction):
        """70/30 within site, stratified on event, seeded and fingerprinted.

        The same rule `eval_kfre.internal_split` uses, for the same two
        reasons: a validation slice that is 90% one hospital measures the
        hospital, and events are the scarce thing. The fingerprint is here so a
        rerun that moves patients between sides is visible in the output rather
        than only in the numbers it changes.
        """
        rng = np.random.default_rng(seed)
        val = np.zeros(len(self.time), bool)
        for s in np.unique(self.site):
            for e in (True, False):
                idx = np.where((self.site == s) & (self.event == e))[0]
                val[rng.permutation(idx)[:round(len(idx) * val_fraction)]] = True
        pairs = ",".join(sorted(
            f"{p}:{'validation' if v else 'development'}"
            for p, v in zip(self.patient_id, val)))
        return ~val, val, hashlib.sha256(pairs.encode()).hexdigest()[:16]


def standardise(d, train):
    """Centre and scale from TRAINING rows only, applied to everything.

    Fitted on the training slice because a scale computed over all rows has
    seen the validation set -- a mild leak, but a free one to avoid.
    """
    s = Standardiser(d.x[train], d.m[train])
    z, g = s(d.x, d.m, d.gap)
    # padded slots carry gap = -1, which would otherwise enter the encoder as a
    # real recency. The visit mask zeroes their attention weight, but zeroing
    # the value too keeps the token itself meaningless rather than distinctive.
    g = np.where(d.visit_mask > 0, g, 0.0).astype("float32")
    return z, g, s


# ---------------------------------------------------------------- training

def batches(n, size, rng):
    idx = rng.permutation(n)
    for s in range(0, n, size):
        yield idx[s:s + size]


def teacher_model(cfg, n_labs, n_static, seed):
    """The architecture one seed of one arm is fitted with.

    Lifted out of `fit` for the reason `eval_student.student_model` was: "the
    config reaches the model" is then a testable sentence rather than a line in
    the middle of a training loop that only a GPU run can exercise. A
    `head_depth` that never reaches its constructor is the quietest failure
    available -- the teacher retrains, every student refits against it, and the
    table compares two identical architectures.
    """
    return ARMS[cfg.arm](n_labs=n_labs, n_static=n_static, width=cfg.width,
                         rngs=nnx.Rngs(seed), dropout=cfg.dropout,
                         head_depth=cfg.head_depth)


def fit(d, z, g, train, cfg, seed):
    """Train one arm, early-stopping on an inner split carved from `train`.

    Watching the training loss is what broke 4.4 -- it fell to 0.0037 while the
    model memorised every bag and the criterion never fired. So the criterion
    here is a masked BCE on rows the optimiser never sees, and the best weights
    are restored at the end rather than the last ones kept.

    The inner split comes out of TRAINING rows. The validation split is spent
    once, on the number finally reported; an arm stopped on the set it is then
    graded against has no held-out data left to pay for the choice.
    """
    y, mask = hazard.targets(d.time, d.event)
    tr_idx = np.where(train)[0]
    parts = H.folds(d.event[tr_idx], max(2, round(1 / cfg.inner_fraction)), seed)
    hold = tr_idx[parts[0]]
    keep = tr_idx[np.setdiff1d(np.arange(len(tr_idx)), parts[0])]
    print(f"  fit on {len(keep):,}, early-stop on {len(hold):,} "
          f"({int(d.event[hold].sum()):,} events)")

    model = teacher_model(cfg, len(d.labs), d.static.shape[1], seed)
    opt = nnx.Optimizer(
        model, optax.adamw(learning_rate=cfg.lr, weight_decay=cfg.weight_decay),
        wrt=nnx.Param)

    def loss_fn(m, zz, mm, gg, vv, ss, yy, kk):
        return hazard.loss(m(zz, mm, gg, vv, ss, deterministic=False), yy, kk)

    @nnx.jit
    def step(m, o, zz, mm, gg, vv, ss, yy, kk):
        loss, grads = nnx.value_and_grad(loss_fn)(m, zz, mm, gg, vv, ss, yy, kk)
        o.update(m, grads)
        return loss

    def block(i):
        return (jnp.asarray(z[i]), jnp.asarray(d.m[i]), jnp.asarray(g[i]),
                jnp.asarray(d.visit_mask[i]), jnp.asarray(d.static[i]))

    ho = block(hold)
    y_ho, k_ho = jnp.asarray(y[hold]), jnp.asarray(mask[hold])

    @nnx.jit
    def held(m):
        return hazard.loss(m(*ho, deterministic=True), y_ho, k_ho)

    rng = np.random.default_rng(seed)
    best, best_state, since, t0 = np.inf, None, 0, _time.time()
    for epoch in range(cfg.epochs):
        for b in batches(len(keep), cfg.batch_size, rng):
            i = keep[b]
            step(model, opt, *block(i), jnp.asarray(y[i]), jnp.asarray(mask[i]))
        hl = float(held(model))
        if hl < best - cfg.min_delta:
            best, since = hl, 0
            best_state = nnx.state(model, nnx.Param)
            best_state = jax.tree.map(np.array, best_state)
        else:
            since += 1
        if epoch % max(1, cfg.epochs // 10) == 0 or since >= cfg.patience:
            print(f"    epoch {epoch:>3}  held-out loss {hl:.5f}"
                  f"{'  *' if since == 0 else ''}")
        if since >= cfg.patience:
            print(f"    stopped at epoch {epoch}, best {best:.5f}")
            break
    if best_state is not None:
        nnx.update(model, jax.tree.map(jnp.asarray, best_state))
    print(f"  trained in {_time.time() - t0:.0f}s")
    return model


def predict(model, d, z, g, idx, batch=4096):
    """5-year risk for `idx`, in eval mode and in blocks that fit in memory."""
    out = []
    for s in range(0, len(idx), batch):
        i = idx[s:s + batch]
        logits = model(jnp.asarray(z[i]), jnp.asarray(d.m[i]), jnp.asarray(g[i]),
                       jnp.asarray(d.visit_mask[i]), jnp.asarray(d.static[i]),
                       deterministic=True)
        out.append(np.asarray(logits))
    logits = np.concatenate(out)
    r2, r5 = hazard.risks(logits)
    return r2, r5


# ---------------------------------------------------------------- reporting

def kfre_frame(d, idx):
    """The refit table reindexed onto `idx`, in order.

    Read off the same build the history was made from, so the two cannot
    describe different rows.
    """
    path = data_root() / BASE.data.structured_builds.current[d.build] / "KFRE_refit.csv"
    t = pd.read_csv(path, dtype={"patient_id": str}, low_memory=False)
    t = t.set_index("patient_id").reindex(d.patient_id[idx])
    if t["age"].isna().all():
        raise SystemExit(
            f"REFUSING TO SCORE: no patient_id in {path} matched the history "
            f"tensors. The two must describe the same rows, or the KFRE "
            f"comparison is between different patients.")
    return t


def kfre_scores(d, dev_idx, val_idx):
    """Four KFRE comparators on this seed's split: published and refit, four
    variables and eight.

    One comparator was not enough. "The teacher beats KFRE" is only worth
    stating against the strongest KFRE the patient in front of you could
    actually be given, and that is the eight-variable form where its four extra
    chemistries exist and the refit where local coefficients are available.

    The refits are fitted on THIS split's development side rather than borrowed
    from the stage 3 table. A comparator fitted on a different partition of the
    same patients is not on the same footing as the teacher beside it, and the
    stage 3 partition is a different one.

    Each arm returns the mask of rows it can score, and the two masks differ by
    a lot: eight variables are computable for a small fraction of the patients
    four are computable for. That is the coverage argument arriving inside the
    comparison rather than beside it.
    """
    from spie.evaluate.eval_kfre import choose_ridge, fit_predict
    from spie.models.kfre import KFRE8_LABS, design, kfre4_from, kfre8_from

    kcfg = load_config("kfre", [])
    dev, val = kfre_frame(d, dev_idx), kfre_frame(d, val_idx)
    # kfre4_from / kfre8_from rather than the coefficients inline: one
    # implementation, and it is the one that already knows male=1 and the uACR
    # clip.
    published = {"kfre4": kfre4_from, "kfre8": kfre8_from}
    out = {}
    for name, labs in (("kfre4", ()), ("kfre8", KFRE8_LABS)):
        ok_dev, ok_val = getattr(d, name)[dev_idx], getattr(d, name)[val_idx]
        if not ok_val.any():
            continue
        risk = np.full(len(val_idx), float("nan"))
        risk[ok_val] = published[name](val[ok_val], 5)
        out[f"{name}_published"] = (risk, ok_val)

        Xtr, Xte = design(dev[ok_dev], labs), design(val[ok_val], labs)
        keep = np.isfinite(Xtr).all(1)
        ttr, etr = d.time[dev_idx][ok_dev][keep], d.event[dev_idx][ok_dev][keep]
        if keep.sum() < 200 or etr.sum() < 25:
            print(f"  {name}_refit skipped: {int(keep.sum()):,} development "
                  f"rows and {int(etr.sum()):,} events is not a fit")
            continue
        ridge, _ = choose_ridge(Xtr[keep], ttr, etr, kcfg)
        refit = np.full(len(val_idx), float("nan"))
        refit[ok_val] = fit_predict(Xtr[keep], ttr, etr, Xte, kcfg, ridge)[1]
        out[f"{name}_refit"] = (refit, ok_val)
    return out


def report(name, risk, t, e, metrics):
    """Discrimination, plus the calibration columns the ridge episode taught us.

    Rank metrics alone are what let an over-shrunk KFRE refit through with a
    calibration slope of 20 and a C-index that never moved. The teacher emits a
    probability, so the same two columns are cheap here and are the ones that
    say whether its risks can be read as risks rather than only ranked.

    `risk` IS A FIVE-YEAR RISK -- that is what `predict` returns and what every
    caller passes -- which is why the five-year AUC is bound here explicitly
    and no other horizon's is. Until 2026-08-12 `metrics` carried an `auc_2yr`
    that this loop handed the same five-year array, so this file printed a
    two-year AUC of the five-year risk for every arm in its table. That column
    is gone rather than fixed in place: the horizons the paper reports go
    through `eval_kfre.score`, which is handed the ranking for each of them.
    """
    from spie.evaluate.eval_kfre import calibration_slope

    row = {"arm": name, "n": len(t), "events": int(e.sum())}
    for k, fn in metrics.items():
        try:
            row[k] = float(fn(risk, t, e))
        except Exception as exc:                       # noqa: BLE001
            row[k] = float("nan")
            print(f"    {k} unavailable: {exc}")
    row["auc_5yr"] = float(H.auc_at(risk, t, e, 5))
    row["n_5yr"] = H.known_n(t, e, 5)
    ok = np.isfinite(risk)
    if ok.sum() > 10:
        row["citl_5yr"] = float(np.mean(risk[ok])
                                - H.km_failure(t[ok], e[ok], 5 * YEAR))
        # The linear predictor is cloglog(risk), which is -inf at risk EXACTLY
        # zero -- and a neural head saturates there for the healthiest
        # patients, unlike a KFRE whose risk is bounded away from 0. Filtering
        # on the risk alone left the slope blank on the two largest subsets,
        # which is where it was most wanted. Filter on the predictor itself.
        # cfg is unused by calibration_slope; None rather than inventing a
        # config object to satisfy a signature.
        lp = H.linear_predictor(risk[ok])
        good = np.isfinite(lp)
        row["slope_n"] = int(good.sum())
        row["slope_dropped"] = int((~good).sum())
        if good.sum() > 10:
            row["slope"] = calibration_slope(
                lp[good], t[ok][good], e[ok][good], None)
    return row


def save(model, scaler, cfg, d, seed, fingerprint, out):
    """Weights plus everything needed to apply them to a different cohort.

    The standardiser travels WITH the weights. It was fitted on this run's
    training rows, and a student that re-derived centre and scale from the
    imaged cohort would feed the teacher differently-scaled inputs than it was
    trained on -- a silent corruption that looks like the teacher simply being
    worse on imaged patients.

    The lab list and the split fingerprint travel too, so `eval_student` can
    refuse a checkpoint built against a different feature order or a different
    split rather than quietly mismatching columns.

    The write itself is `checkpoint.save_model`, which is this function's own
    body factored out for the other arms to share. The keys are unchanged, so
    checkpoints written before that move still load.
    """
    return ckpt.save_model(
        Path(out) / f"teacher_{cfg.arm}_{d.window}d_seed{seed}.npz", model,
        centre=scaler.centre, scale=scaler.scale,
        gap_scale=np.float32(scaler.gap_scale),
        labs=list(d.labs), arm=cfg.arm,
        # Positional parameters again, so the loader has to rebuild the same
        # architecture before it can refill them: a depth-2 head carries two
        # more arrays than a depth-1 one. Without this key `load_teacher`
        # builds the shallow head and the file is refused on a leaf count,
        # which is a message about arrays and not about depth.
        head_depth=np.int32(cfg.head_depth),
        window=np.int32(d.window), width=np.int32(cfg.width),
        n_static=np.int32(d.static.shape[1]), seed=np.int32(seed),
        split=fingerprint)


def load_teacher(path):
    """Rebuild a saved teacher. Returns (model, meta).

    Shapes are checked leaf by leaf by `checkpoint.refill`. A checkpoint from a
    different width or a different lab list would otherwise load without
    complaint and produce confident nonsense, which is the worst failure
    available here -- the student would train happily against a corrupted
    target.
    """
    z = ckpt.open_checkpoint(path)
    meta = {k: z[k] for k in ("centre", "scale", "gap_scale", "labs", "arm",
                              "window", "width", "n_static", "seed", "split")}
    # Absent on every checkpoint written before 2026-08-13, and those are all
    # depth 1: the key was added in the same commit as the option, so a file
    # without it cannot be a deep-headed one. That is what makes the default
    # safe, rather than it being a convenience.
    meta["head_depth"] = z["head_depth"] if "head_depth" in z else np.int32(1)
    model = ARMS[str(meta["arm"])](
        n_labs=len(meta["labs"]), n_static=int(meta["n_static"]),
        width=int(meta["width"]), rngs=nnx.Rngs(0),
        head_depth=int(meta["head_depth"]))
    return ckpt.refill(model, z, path), meta


def run(cfg, d, seed):
    train, val, fingerprint = d.split(seed, cfg.val_fraction)
    print(f"\n=== arm={cfg.arm} seed={seed} window={d.window}d "
          f"split={fingerprint} ===")
    print(f"  development {int(train.sum()):,} / validation {int(val.sum()):,} "
          f"({int(d.event[val].sum()):,} validation events)")

    z, g, scaler = standardise(d, train)
    model = fit(d, z, g, train, cfg, seed)
    if cfg.save_to:
        save(model, scaler, cfg, d, seed, fingerprint, Path(cfg.save_to))

    vi = np.where(val)[0]
    _, risk5 = predict(model, d, z, g, vi)
    t, e = d.time[vi], d.event[vi]
    metrics = H.default_metrics(tau_years=5.0, probability=True)

    arms = kfre_scores(d, np.where(train)[0], vi)
    ok = d.kfre4[vi]
    rows = []
    base = {"seed": seed, "window": d.window, "model": cfg.arm,
            "split": fingerprint}

    rows.append({**base, "subset": "all", **report("teacher", risk5, t, e, metrics)})
    # `kfre_computable` keeps its name so this file's earlier outputs stay
    # comparable; the eight-variable subset is a strict subset of it and is
    # reported separately because its denominator is a different population.
    for sub, m in (("kfre_computable", ok), ("kfre8_computable", d.kfre8[vi])):
        if not m.any():
            continue
        rows.append({**base, "subset": sub,
                     **report("teacher", risk5[m], t[m], e[m], metrics)})
        for name, (risk, scoreable) in arms.items():
            # an arm belongs in a block only if it can score every row of it,
            # or the row set silently changes between two lines of one table
            if (m & ~scoreable).any():
                continue
            rows.append({**base, "subset": sub,
                         **report(name, risk[m], t[m], e[m], metrics)})
    if (~ok).any():
        # the coverage argument, in one row: KFRE has no number for these
        rows.append({**base, "subset": "no_kfre",
                     **report("teacher", risk5[~ok], t[~ok], e[~ok], metrics)})

    for r in rows:
        print(f"  {r['subset']:<17}{r['arm']:<17}n={r['n']:>7,} "
              f"ev={r['events']:>5,}  C={r.get('harrell_c', float('nan')):.4f}  "
              f"AUC5={r.get('auc_5yr', float('nan')):.4f}  "
              f"Brier={r.get('brier_5yr', float('nan')):.4f}  "
              f"slope={r.get('slope', float('nan')):.2f}  "
              f"CITL={r.get('citl_5yr', float('nan')):+.3f}")
    return rows


def main(argv=None):
    cfg = load_config("teacher", sys.argv[1:] if argv is None else argv)
    if cfg.arm not in ARMS:
        raise SystemExit(f"arm must be one of {sorted(ARMS)}, not {cfg.arm!r}")
    path = cfg.history or (data_root() / "compiled" /
                           f"history_{cfg.window}d_v{cfg.max_visits}.npz")
    if not Path(path).exists():
        raise SystemExit(
            f"REJECTED: no history tensors at {path}. Run `build-history "
            f"--window {cfg.window}` first -- it is a separate step because it "
            f"reads 19.8M encounter rows and every arm shares its output.")
    d = Data(path)

    seeds = [int(s) for s in str(cfg.seeds).split(",")]
    rows = [r for s in seeds for r in run(cfg, d, s)]

    out = Path(cfg.outdir)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"teacher_{cfg.arm}_{d.window}d.csv"
    pd.DataFrame(rows).to_csv(f, index=False)
    print(f"\nwrote {f}")

    if len(seeds) > 1:
        print(f"\nacross {len(seeds)} seeds -- SPLIT-to-split spread, not a "
              f"cross-validation interval:")
        t = pd.DataFrame(rows)
        for (sub, arm), gg in t.groupby(["subset", "arm"]):
            c = gg["harrell_c"]
            print(f"  {sub:<17}{arm:<17}C {c.mean():.4f} "
                  f"[{c.min():.4f}, {c.max():.4f}]")


if __name__ == "__main__":
    main()
