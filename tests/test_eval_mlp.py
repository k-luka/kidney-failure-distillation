"""The MLP arms, checked on synthetic blocks -- no data root required.

Three of these exist because of a defect found on 2026-08-10 rather than
because the case is interesting. `eval_mlp` predated `spie/models/hazard.py`
and was never migrated onto it: it fitted one logit per reported horizon under
its own masked BCE, while `eval_image` and `eval_teacher` used the step 4.1
head. ONE head is fixed across every arm, and a table putting an arm
on a different objective beside Table 7 is comparing two things at once.
Nothing in the suite said so, so `test_default_objective_is_the_shared_head`
and `test_head_emits_one_logit_per_bin` say it now.

The third is the inner split. This file ran a fixed 50 epochs with no early
stopping at all, which is the failure measured on the first
run: training loss to 0.0037, development AUC 1.000, the criterion never
firing, and the model memorising every row.
"""

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from spie.config import CONFIGS, ROOT
from spie.data import dataloader
from spie.data.dataloader import Cohort
from spie.evaluate import eval_mlp
from spie.evaluate import harness as H
from spie.models import checkpoint as ckpt
from spie.models import hazard

YEAR = 365.25

# The seed these tests fit at. A literal here rather than `conf.seed`, because
# `fit` no longer reads a seed off the config at all -- it takes one, and the
# reason is `test_the_configs_carry_one_seed_set_on_the_biopsy_side` below.
SEED = 0


def cfg(**over):
    """The fit knobs only, so a test does not need configs/naive/config.yaml.

    No `seed` in here. `fit`, `run_arm` and `save` all take the seed as a
    required keyword-only argument, so a config carrying one would be a second
    place to look and the wrong one.
    """
    base = dict(inner_fraction=0.2, lr=1e-2, weight_decay=1e-2,
                epochs=40, min_delta=1e-4, patience=8, verbose=False,
                width=8, teacher=None, alpha=0.3)
    base.update(over)
    return SimpleNamespace(**base)


def cohort(n=60, dims=(6, 5, 4), seed=0):
    """A Cohort carrying all three blocks, with no frame behind it."""
    rng = np.random.default_rng(seed)
    blocks = [rng.normal(size=(n, d)).astype(np.float32) for d in dims]
    return Cohort(frame=None, image=blocks[0], clinical=blocks[2],
                  pathology_features=blocks[1])


def survival(n=60, seed=1):
    """Follow-up and events spread across the bins, roughly our event rate."""
    rng = np.random.default_rng(seed)
    time = rng.uniform(30, 6 * YEAR, size=n)
    event = rng.random(n) < 0.32
    return time, event


# ---- the thing that was wrong ---------------------------------------------

def test_default_objective_is_the_shared_head():
    """One head across every arm. The default must be that head.

    An arm on `bce` or `cox` cannot be put in a table beside Table 6 or Table 7
    -- different objective, different bins, different definition of the number
    -- so the shared head is not merely available, it is what a run does when
    nobody says otherwise.
    """
    loaded = OmegaConf.load(CONFIGS / "naive" / "config.yaml")
    assert loaded.loss == "hazard", loaded.loss
    assert eval_mlp.LOSSES[0] == "hazard"


def test_head_emits_one_logit_per_bin():
    """Not one per reported horizon. Ten half-year bins, not two."""
    assert eval_mlp.OUT_DIM["hazard"] == hazard.N_BINS
    assert hazard.N_BINS > 2
    c = cohort()
    features = ("image", "clinical")
    model = eval_mlp.build(features, c, 8, 0, eval_mlp.OUT_DIM["hazard"])
    out = eval_mlp.forward(model, tuple(c.blocks(features)))
    assert out.shape == (60, hazard.N_BINS)


def test_hazard_targets_come_from_the_shared_module():
    """`objective_targets` must not grow a second copy of the label grid."""
    time, event = survival()
    y, mask = eval_mlp.objective_targets("hazard", time, event)
    ry, rmask = hazard.targets(time, event)
    assert np.array_equal(y, ry) and np.array_equal(mask, rmask)


# ---- the seven arms share one architecture --------------------------------

def test_every_arm_builds_and_runs_forward():
    """All seven subsets, one class, differing only in which blocks enter."""
    c = cohort()
    seen = set()
    for k in (1, 2, 3):
        for combo in itertools.combinations(dataloader.MODALITIES, k):
            model = eval_mlp.build(combo, c, 8, 0, hazard.N_BINS)
            out = eval_mlp.forward(model, tuple(c.blocks(combo)))
            assert out.shape == (60, hazard.N_BINS), combo
            seen.add(combo)
    assert len(seen) == 7


def test_arm_names_cannot_be_spelled_two_ways():
    """`clinical_image` and `image_clinical` must be the same arm."""
    a = dataloader.parse_features("image_clinical")
    b = dataloader.parse_features("clinical_image")
    assert a == b == ("image", "clinical")
    assert dataloader.parse_features("image_pathology_features_clinical") == (
        "image", "pathology_features", "clinical")


# ---- the inner split ------------------------------------------------------

def test_fit_holds_rows_out_of_the_gradient():
    """The rows early stopping watches are rows the gradient never saw.

    Asserted by fitting on the same data twice with the hold-out fold's blocks
    replaced by noise the second time: if those rows entered the gradient, the
    fitted weights would differ.
    """
    c = cohort(n=80)
    time, event = survival(n=80)
    features = ("image",)
    blocks = tuple(c.blocks(features))
    conf = cfg(epochs=15, patience=10**6)

    k = max(2, int(round(1 / conf.inner_fraction)))
    hold = H.folds(np.asarray(event, bool), k, SEED)[0]
    assert len(hold) > 0

    m1 = eval_mlp.build(features, c, 8, 0, hazard.N_BINS)
    _, i1 = eval_mlp.fit(m1, blocks, time, event, conf, "hazard", seed=SEED)

    scrambled = [np.array(b) for b in blocks]
    scrambled[0][hold] = np.random.default_rng(99).normal(
        size=scrambled[0][hold].shape).astype(np.float32) * 50
    m2 = eval_mlp.build(features, c, 8, 0, hazard.N_BINS)
    _, i2 = eval_mlp.fit(m2, tuple(scrambled), time, event, conf, "hazard",
                         seed=SEED)

    p1 = np.asarray(eval_mlp.forward(m1, eval_mlp.take(blocks, np.arange(5))))
    p2 = np.asarray(eval_mlp.forward(m2, eval_mlp.take(blocks, np.arange(5))))
    assert np.allclose(p1, p2, atol=1e-5), "held-out rows reached the gradient"
    # and the watched loss DID move, so the hold-out is genuinely being read
    assert i1["best"] != i2["best"]
    assert i1["n_hold"] == i2["n_hold"] == len(hold)


def test_fit_restores_the_best_epoch_not_the_last():
    """Keeping the epoch number without the weights is not early stopping."""
    c = cohort(n=80)
    time, event = survival(n=80)
    features = ("image",)
    blocks = tuple(c.blocks(features))

    model = eval_mlp.build(features, c, 8, 0, hazard.N_BINS)
    # patience high enough that it runs every epoch, so `final` is a real last
    # epoch rather than the epoch the run stopped on
    _, info = eval_mlp.fit(model, blocks, time, event,
                           cfg(epochs=80, patience=10**6, lr=5e-2), "hazard",
                           seed=SEED)
    assert info["epochs_run"] == 80
    assert info["best"] <= info["final"] + 1e-9
    assert info["best_epoch"] < 79, (
        "the inner loss never turned back up, so this run does not exercise "
        "the restore at all")
    assert info["stopped_on"].startswith("inner split")


def test_inner_split_is_stratified_on_event():
    """Events are the scarce thing; an unstratified hold-out can take none."""
    _, event = survival(n=80)
    parts = H.folds(np.asarray(event, bool), 5, 0)
    assert all(np.asarray(event, bool)[p].sum() >= 1 for p in parts)


def test_tiny_cohort_falls_back_and_says_so(capsys=None):
    """Four events cannot support a stratified hold-out. Fitting on everything
    is the right fallback; doing it silently is not."""
    c = cohort(n=10, seed=5)
    time = np.array([100.0, 200, 300, 400, 500, 600, 700, 800, 900, 1000])
    event = np.array([True, False, False, True, False, False, False, False,
                      False, False])
    features = ("clinical",)
    model = eval_mlp.build(features, c, 8, 0, hazard.N_BINS)
    _, info = eval_mlp.fit(model, tuple(c.blocks(features)), time, event,
                           cfg(epochs=5), "hazard", seed=SEED)
    assert info["n_hold"] == 0
    assert info["stopped_on"] == "training loss"


# ---- the counts that go beside every cell ---------------------------------

def test_counts_separate_n_events_and_the_per_horizon_denominators():
    """n, events and known-at-horizon are three different numbers.

    A patient censored at 18 months is in n, is not an event, and is not
    evaluable at either horizon -- so a 2-year AUROC over "the 4 events in this
    cell" is over fewer than four.
    """
    time = np.array([0.5, 1.5, 3.0, 4.0, 6.0]) * YEAR
    event = np.array([True, False, True, False, False])
    got = eval_mlp.counts(time, event)
    assert got["n"] == 5
    assert got["events"] == 2
    # 2 years: the 0.5y failure is known, the 3y/4y/6y follow-ups are known
    # survivors, and the 1.5y censoring is not evaluable
    assert got["known_2yr"] == 4
    assert got["failed_by_2yr"] == 1
    # 5 years: the two failures plus the 6y survivor
    assert got["known_5yr"] == 3
    assert got["failed_by_5yr"] == 2


def test_coverage_reports_every_bin_with_its_own_denominator():
    time, event = survival(n=200)
    cov = eval_mlp.coverage(time, event)
    assert len(cov) == hazard.N_BINS
    assert cov["determined"].iloc[0] >= cov["determined"].iloc[-1]
    _, mask = hazard.targets(time, event)
    assert cov["determined"].tolist() == [int(v) for v in mask.sum(0)]


# ---- the legacy objectives stay reachable ---------------------------------

def test_legacy_objectives_still_build():
    """The Aug-7 numbers were produced by `bce`; a number nobody can reproduce
    is not a record. Reachable, not default."""
    c = cohort()
    for kind, out_dim in (("bce", 2), ("cox", 1)):
        assert eval_mlp.OUT_DIM[kind] == out_dim
        model = eval_mlp.build(("image",), c, 8, 0, out_dim)
        out = eval_mlp.forward(model, tuple(c.blocks(("image",))))
        assert out.shape == (60, out_dim)


def test_cox_rows_are_sorted_by_descending_follow_up():
    """`cox_nll_scores` reads its risk set off a cumulative sum and is silently
    wrong on unsorted rows, so the sort is not the caller's to remember."""
    time = np.array([10.0, 500.0, 200.0, 900.0])
    idx = np.arange(4)
    ordered = eval_mlp.order_for("cox", idx, time)
    assert list(time[ordered]) == sorted(time, reverse=True)
    # every other objective is order-independent and must be left alone
    assert list(eval_mlp.order_for("hazard", idx, time)) == list(idx)


# ---- S1: the distilled morphometry arm -------------------------------------
#
# The row exists to answer one question -- does 544 hand-engineered morphometry
# features gain from the teacher's risk the way the tissue embeddings do -- and
# it can only answer it if the ONLY difference between it and the direct
# morphometry arm is the target. These pin that.

def teacher(n=80, seed=3):
    """A teacher's (risk 2 y, risk 5 y) per row, the shape `fit` takes."""
    rng = np.random.default_rng(seed)
    r2 = rng.uniform(0.01, 0.4, size=n)
    return np.column_stack([r2, r2 + rng.uniform(0.01, 0.3, size=n)])


def test_alpha_one_is_exactly_the_direct_arm():
    """The blend at alpha=1 must BE direct supervision, not merely resemble it.

    This is what makes S1 and the direct morphometry arm one comparison: two
    rows differing in the target and in nothing else. If the distillation path
    perturbed the outcome half at all -- a different reduction, a stray clip --
    the gap between the rows would be that perturbation plus the target, with
    no way to tell which.
    """
    c = cohort(n=80)
    time, event = survival(n=80)
    features = ("pathology_features",)
    blocks = tuple(c.blocks(features))
    y, mask = eval_mlp.objective_targets("hazard", time, event)

    direct = eval_mlp.objective("hazard", cfg(), False)
    blended = eval_mlp.objective("hazard", cfg(alpha=1.0), True)
    model = eval_mlp.build(features, c, 8, 0, hazard.N_BINS)

    a = float(direct(model, blocks, y, mask, None))
    b = float(blended(model, blocks, y, mask, teacher(80)))
    assert a == b, (a, b)


def test_the_teacher_reaches_the_gradient():
    """A distilled fit and a direct fit on identical data must not agree.

    Weak on its own, and the point: `alpha=1` above pins that the outcome half
    is untouched, and this pins that the other half is not being computed and
    discarded. Together they say the blend is a blend.
    """
    c = cohort(n=80)
    time, event = survival(n=80)
    features = ("pathology_features",)
    blocks = tuple(c.blocks(features))
    conf = cfg(epochs=15, patience=10**6)

    m1 = eval_mlp.build(features, c, 8, 0, hazard.N_BINS)
    eval_mlp.fit(m1, blocks, time, event, conf, "hazard", seed=SEED)
    m2 = eval_mlp.build(features, c, 8, 0, hazard.N_BINS)
    eval_mlp.fit(m2, blocks, time, event, conf, "hazard", teacher(80),
                 seed=SEED)

    p1 = np.asarray(eval_mlp.forward(m1, eval_mlp.take(blocks, np.arange(5))))
    p2 = np.asarray(eval_mlp.forward(m2, eval_mlp.take(blocks, np.arange(5))))
    assert not np.allclose(p1, p2, atol=1e-4), (
        "the teacher's risk changed nothing, so it is not in the objective")


def test_both_students_distil_the_same_quantity():
    """S1 and the tissue rows must call ONE distillation term, not two copies.

    Asserted by identity rather than by comparing values: two implementations
    that agree today can drift, and the table sets a distilled morphometry row
    beside a distilled tile row on the premise that `distilled` means one
    thing.
    """
    from spie.evaluate import eval_student
    assert eval_student.hazard.distil is hazard.distil
    src = (Path(eval_student.__file__).read_text()
           + Path(eval_mlp.__file__).read_text())
    assert "log(-log(" not in src.replace(" ", ""), (
        "a cloglog transform has been written out again outside hazard.distil")


def horizons_that_disagree():
    """({horizon: risk}, time, event) whose four horizons rank differently.

    SIX PATIENTS, FOUR FAILING AT SPREAD TIMES, so every reported horizon has
    both a case and a control: one failure by one year against five still
    followed, three by three years against three. A horizon with no controls
    gives NaN and would make every assertion below vacuously true.

    The risks are MONOTONE IN THE HORIZON per patient, as a survival curve is,
    and the ordering BETWEEN patients differs at every horizon. That second
    property is what the tests rest on, and `test_the_fixture_tells_every_
    horizon_apart` is what keeps it true: a metric handed the wrong column
    comes out at a visibly wrong value rather than a coincidentally equal one.
    """
    risk = {
        1.0: np.array([0.06, 0.09, 0.17, 0.66, 0.43, 0.19]),
        2.0: np.array([0.65, 0.48, 0.28, 0.82, 0.63, 0.74]),
        3.0: np.array([0.84, 0.92, 0.50, 0.82, 0.89, 0.84]),
        5.0: np.array([0.86, 0.92, 0.91, 0.85, 0.90, 0.84]),
    }
    time = np.array([200.0, 600.0, 1000.0, 1500.0, 2000.0, 2000.0])
    event = np.array([True, True, True, True, False, False])
    return risk, time, event


def test_the_fixture_tells_every_horizon_apart():
    """The premise of the tests below, asserted rather than assumed.

    If two of these columns happened to give the same AUROC at some horizon, a
    test using that horizon would pass against a defect. The two-horizon
    version of this fixture carried the same guard inline; it is now four
    horizons and twelve wrong pairings, so it is its own test.
    """
    risk, t, e = horizons_that_disagree()
    for h in H.AUC_HORIZONS:
        own = H.auc_at(risk[float(h)], t, e, h)
        assert np.isfinite(own), f"no cases or no controls at {h} years"
        for other, column in risk.items():
            if other == float(h):
                continue
            assert abs(own - H.auc_at(column, t, e, h)) > 1e-9, (
                f"the {h}-year AUC is identical on the {other:g}-year column, "
                f"so a test asserting the right column is used would pass on "
                f"the wrong one. Pick risks whose orderings differ.")


def test_every_reported_auc_is_scored_on_its_own_horizons_risk():
    """The column, not a column -- and this project has had it three times.

    `eval_student` filled its row from `default_metrics`, whose callables take
    ONE prediction array, so every metric including `auc_2yr` was handed the
    five-year risk. On the 2026-08-11 run that put 0.786 in `student_tiles.csv`
    where the two-year AUC is 0.819, and the distillation gain on that metric
    read 0.165 against a true 0.105. `paired_bootstrap` had the same defect
    before it, and `eval_teacher` still had it on 2026-08-12.

    It is invisible from the file: `harrell_c`, `uno_c` and `brier_5yr` all rank
    on the five-year risk anyway, so every other column agrees to the last
    digit and only the one named for the other horizon is wrong.

    Every horizon, not just the two-year one. The 1- and 3-year columns arrived
    on 2026-08-12 and a loop is what stops the next horizon being added with a
    test that covers the old ones.
    """
    from spie.evaluate import eval_student

    risk, t, e = horizons_that_disagree()
    row = eval_student.scored(risk, t, e)
    for h in H.AUC_HORIZONS:
        assert row[f"auc_{h}yr"] == H.auc_at(risk[float(h)], t, e, h), (
            f"auc_{h}yr is not the AUC of the {h}-year risk")
    assert row["auc_5yr"] == H.auc_at(risk[5.0], t, e, 5)


def test_the_students_rank_metrics_stay_on_the_five_year_risk():
    """The other half. `harrell_c`, `uno_c` and `brier_5yr` are five-year
    quantities and moving them to `risk_2yr` while fixing `auc_2yr` would be
    the same error pointed the other way."""
    from spie.evaluate import eval_student

    risk, t, e = horizons_that_disagree()
    row = eval_student.scored(risk, t, e)
    assert row["harrell_c"] == H.c_index(risk[5.0], t, e)
    assert row["uno_c"] == H.uno_c(risk[5.0], t, e, tau=5 * YEAR)


def test_the_student_row_carries_every_auc_denominator():
    """`n_1yr`, `n_2yr`, `n_3yr` and `n_5yr`, because an AUC without its
    denominator hides its own n.

    On the held-out 75 the five-year AUC is 25 cases against 13 controls: 37
    patients are censored before the horizon and are in neither group. That
    count is the whole reason the five-year column is off the table and the
    one- and three-year ones are on it, so it travels with every AUC.
    """
    from spie.evaluate import eval_student

    risk, t, e = horizons_that_disagree()
    row = eval_student.scored(risk, t, e)
    for h in list(H.AUC_HORIZONS) + [5]:
        assert row[f"n_{h}yr"] == H.known_n(t, e, h)


def test_score_refuses_a_ranking_that_does_not_cover_the_reported_horizons():
    """An arm that cannot rank at a horizon must SAY so, not fill the column.

    This is the guard that makes the whole scheme hold: `score` takes the
    horizon-to-ranking mapping as a required argument, so a caller adding an
    arm cannot quietly reuse one array for every horizon -- which is what
    every instance of this defect has been. A missing horizon and a spurious
    one both stop.
    """
    from spie.evaluate.eval_kfre import score

    risk, t, e = horizons_that_disagree()
    full = {h: risk[float(h)] for h in H.AUC_HORIZONS}

    for bad, why in ((({k: v for k, v in list(full.items())[1:]}), "missing"),
                     ({**full, 4: risk[5.0]}, "unexpected")):
        try:
            score(bad, risk[2.0], risk[5.0], t, e)
        except ValueError as exc:
            assert why in str(exc), exc
        else:
            raise AssertionError(
                f"score accepted a rank mapping with a {why} horizon")


def test_one_implementation_binds_a_horizon_to_its_risk_column():
    """All three arms score through `eval_kfre.score`, by identity.

    `eval_mlp` and `eval_image` were never wrong precisely because they used it.
    Asserted as identity rather than by comparing outputs: two implementations
    that agree today are what produced this bug twice, once here and once in
    `paired_bootstrap`.
    """
    from spie.evaluate import eval_image, eval_student
    from spie.evaluate.eval_kfre import score as kfre_score

    assert eval_student.score is kfre_score
    assert eval_image.score is kfre_score
    assert eval_mlp.score is kfre_score
    # the CALL and not the word: the docstring explaining this bug names
    # `default_metrics` in prose, and a bare substring check fails on its own
    # explanation. That happened twice tonight, here and in `tests/run.py`.
    src = Path(eval_student.__file__).read_text()
    assert "default_metrics(" not in src, (
        "eval_student is calling default_metrics again, whose callables take "
        "one risk array and so cannot bind a two-year metric to the two-year "
        "risk")


def test_the_inner_split_watches_the_blended_objective():
    """Stopping on the outcome half while training the blend picks the wrong
    epoch. `fit` must watch what it optimises."""
    c = cohort(n=80)
    time, event = survival(n=80)
    blocks = tuple(c.blocks(("pathology_features",)))
    conf = cfg(epochs=6, patience=10**6, alpha=0.0)

    model = eval_mlp.build(("pathology_features",), c, 8, 0, hazard.N_BINS)
    tgt = teacher(80)
    _, info = eval_mlp.fit(model, blocks, time, event, conf, "hazard", tgt,
                           seed=SEED)

    # alpha=0 is pure distillation, so the watched number is the distillation
    # loss on the held-out rows and nothing else. Recompute it directly.
    k = max(2, int(round(1 / conf.inner_fraction)))
    hold = H.folds(np.asarray(event, bool), k, SEED)[0]
    logits = eval_mlp.forward(model, eval_mlp.take(blocks, hold))
    pure = float(hazard.distil(logits, tgt[hold, 0], tgt[hold, 1]))
    assert abs(pure - info["final"]) < 1e-4, (pure, info["final"])


def test_a_distilled_run_cannot_overwrite_the_arm_it_is_compared_against():
    """Same features, same site, same loss, same seed -- only the target
    differs, so nothing in the default filenames separates the two rows."""
    for argv in (["teacher=t.npz", "imaged_history=h.npz"],
                 ["teacher=t.npz", "imaged_history=h.npz", "name=mlp"]):
        try:
            eval_mlp.configure(argv)
        except SystemExit as exc:
            assert "name=" in str(exc), exc
        else:
            raise AssertionError(f"{argv} was accepted and overwrites files")

    ok = eval_mlp.configure(["teacher=t.npz", "imaged_history=h.npz",
                             "name=distil", "features=pathology_features"])
    assert ok.name == "distil" and ok.alpha == 0.3
    # and the checkpoint stem separates them too, not just the metrics file
    stem = lambda t: ckpt.stem("mlp", "pathology_features", "both", "hazard",
                               "distil" if t else None, "seed42")
    assert stem(True) != stem(False)


def test_distillation_refuses_the_legacy_objectives():
    """`bce` emits two horizon logits and `cox` a single score; neither has the
    survival curve the teacher's risk is matched on."""
    for loss in ("bce", "cox"):
        try:
            eval_mlp.configure(["teacher=t.npz", "imaged_history=h.npz",
                                "name=distil", f"loss={loss}"])
        except SystemExit as exc:
            assert "hazard" in str(exc), exc
        else:
            raise AssertionError(f"loss={loss} was accepted for distillation")


def test_the_blend_matches_the_students_blend():
    """One alpha across both files, or the table confounds input with
    objective. The two configs are the same number or this row is not the
    comparison it claims."""
    naive = OmegaConf.load(CONFIGS / "naive" / "config.yaml")
    student = OmegaConf.load(CONFIGS / "student" / "config.yaml")
    assert naive.alpha == student.alpha, (naive.alpha, student.alpha)
    assert naive.teacher is None, "the default arm is direct supervision"


# ---- one seed set on the biopsy side --------------------------------------
#
# These exist because of what happened on 2026-08-11 rather than because the
# case is interesting. `eval_student` fitted at 101/202/303 and reported the
# mean; `eval_mlp` and `eval_image` each read a scalar `seed: 42` and fitted
# once. Rows from all three went into one results table, so the paper's central
# negative result -- morphometry gains 0.007 from distillation -- was one draw
# of training noise beside positive results that were means of three, and the
# smallest difference in the table had the weakest measurement behind it.
#
# Nothing in the suite said so. Nothing in the OUTPUT said so either: a metrics
# file gave no indication how many fits a row averaged. These say it now.

BIOPSY_FIT_CONFIGS = ("naive", "image", "student")


def biopsy_configs():
    return {name: OmegaConf.load(CONFIGS / name / "config.yaml")
            for name in BIOPSY_FIT_CONFIGS}


def test_the_configs_carry_one_seed_set_on_the_biopsy_side():
    """Every arm fitted on biopsies fits the same seeds, or the table's halves
    are measured to different precision and only a caption can say so."""
    loaded = biopsy_configs()
    parsed = {name: H.seeds(cfg) for name, cfg in loaded.items()}
    distinct = {tuple(v) for v in parsed.values()}
    assert len(distinct) == 1, parsed
    assert len(next(iter(distinct))) > 1, (
        "one seed everywhere is consistent but reports a single draw of "
        "training noise as though it were an estimate")


# ---- nothing cross-validates any more -------------------------------------
#
# `scripts/run_all.sh` carried the comment "No stage passes cv=true" from
# 2026-08-11 to 2026-08-12. It was true of the script and false of the run:
# `naive` and `image` each ran a repeated CV at the first seed from their own
# config, and `eval_tabular` ran one unconditionally, 5 folds x 20 repeats x 3
# arms, on every invocation. None of it reached a table. A behaviour asserted in
# a comment and enforced nowhere is the shape this project keeps paying for, so
# the paths are deleted and this is what holds them deleted.

CV_KEYS_THAT_WERE = ("cv", "cv_folds", "cv_repeats", "cv_seeds", "cv_only",
                     "cv_include_kfre", "cv_trees", "cv_ridge")


def test_nothing_cross_validates_any_more():
    """No config key, no harness helper, no module.

    `ridge`, `ridge_grid` and `ridge_folds` are deliberately NOT in the list
    above and must survive: `eval_kfre.choose_ridge` picks the reported Cox
    arm's penalty with them, which is fitting rather than reporting.
    `cv_trees` and `cv_ridge` were once called hyperparameter selection too,
    and that was wrong -- both were arguments to the CV loop and to nothing
    else.
    """
    for path in sorted(CONFIGS.glob("*/config.yaml")):
        keys = set(OmegaConf.load(path))
        left = keys & set(CV_KEYS_THAT_WERE)
        assert not left, f"{path.parent.name}/config.yaml carries {sorted(left)}"
        assert "ridge_folds" in keys or "ridge" not in keys, (
            f"{path.parent.name} tunes a ridge with no fold count")

    # the harness surface, exactly. `folds` and `default_metrics` stay: the
    # first draws inner splits and ridge folds, the second is what eval_teacher
    # scores with.
    for gone in ("repeated_cv", "interval", "summarise", "separates"):
        assert not hasattr(H, gone), f"harness.{gone} is back"
    assert hasattr(H, "folds") and hasattr(H, "default_metrics")

    for gone in ("merge_cv.py", "aki_attrition.py", "model_diagram.py"):
        assert not (ROOT / "spie" / "evaluate" / gone).exists(), gone
    entry_points = (ROOT / "pyproject.toml").read_text()
    for gone in ("merge_cv:", "model_diagram:", "aki_attrition:"):
        assert gone not in entry_points, f"pyproject still installs {gone}"


def test_no_biopsy_config_carries_a_scalar_seed():
    """A leftover `seed:` beside `seeds:` is the ambiguity itself.

    Verified against the defect rather than against the fix: `seed: 42` is what
    these three files carried, `fit` read it, and putting it back must fail
    here. `load_config` is struct-locked, so with the key absent a stray
    `eval-mlp seed=42` on a command line raises too.
    """
    for name, cfg in biopsy_configs().items():
        assert "seed" not in cfg, (
            f"configs/{name}/config.yaml carries a scalar `seed` as well as "
            f"`seeds`; one of them is not being read and a reader cannot tell "
            f"which")


def test_the_split_seed_is_a_different_thing_and_stays_put():
    """`cohort.seed` draws the held-out set, once, into a column of labels.csv.

    It is the ONE scalar seed left on this side of the project and it is not a
    fit seed. Moving it redraws development/validation and invalidates every
    number in the paper rather than merely re-noising one, which is why the fit
    seeds moved to a list and this one did not.
    """
    base = OmegaConf.load(CONFIGS / "base_config.yaml")
    assert int(base.cohort.seed) == 42, base.cohort.seed
    for cfg in biopsy_configs().values():
        assert "cohort" not in cfg or "seed" not in cfg.get("cohort", {}), (
            "an arm config must not carry its own split seed")


def test_seeds_parses_the_list_and_refuses_a_repeat():
    """One parse, in `H`, shared by all three evaluators."""
    assert H.seeds(SimpleNamespace(seeds="101,202,303")) == [101, 202, 303]
    assert H.seeds(SimpleNamespace(seeds=202)) == [202]
    assert H.seeds(SimpleNamespace(seeds=" 7 , 8 ")) == [7, 8]
    for bad in ("101,101", "", "101,abc"):
        try:
            H.seeds(SimpleNamespace(seeds=bad))
        except SystemExit:
            pass
        else:
            raise AssertionError(f"seeds={bad!r} was accepted")


def test_eval_mlp_and_eval_image_use_the_shared_parse():
    """Not a copy of it. Two implementations of `seeds` is how they drift."""
    from spie.evaluate import eval_image
    assert eval_mlp.seeds is H.seeds
    src = (Path(eval_image.__file__).read_text()
           + Path(eval_mlp.__file__).read_text())
    assert "str(cfg.seeds).split" not in src, (
        "an evaluator is parsing `seeds` itself instead of calling H.seeds")


def test_fit_will_not_take_a_seed_positionally():
    """`seed` is keyword-only, and that is load-bearing.

    Two tests in this file call `fit(..., cfg, "hazard", target)` with the
    target positional. A `seed` parameter inserted before it would have been
    handed an `(n, 2)` array of teacher risks and read it as a seed, and the
    run would have looked fine. Keyword-only means that cannot compile.
    """
    import inspect
    sig = inspect.signature(eval_mlp.fit)
    p = sig.parameters["seed"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY, p.kind
    assert p.default is inspect.Parameter.empty, "seed must have no default"
    for fn in (eval_mlp.run_arm, eval_mlp.save):
        q = inspect.signature(fn).parameters["seed"]
        assert q.kind is inspect.Parameter.KEYWORD_ONLY, (fn.__name__, q.kind)
        assert q.default is inspect.Parameter.empty, fn.__name__


def test_two_seeds_are_two_different_fits():
    """Otherwise the loop is three copies of one number wearing a mean's name."""
    c = cohort(n=80)
    time, event = survival(n=80)
    features = ("image",)
    blocks = tuple(c.blocks(features))
    conf = cfg(epochs=20)

    out = []
    for seed in (101, 202):
        model = eval_mlp.build(features, c, 8, seed, hazard.N_BINS)
        eval_mlp.fit(model, blocks, time, event, conf, "hazard", seed=seed)
        out.append(np.asarray(eval_mlp.forward(model, blocks)))
    assert not np.allclose(out[0], out[1]), (
        "two seeds produced identical predictions, so the seed reaches neither "
        "initialisation nor the inner split")
    # and the inner fold really is drawn from the seed, not fixed
    e = np.asarray(event, bool)
    assert not np.array_equal(H.folds(e, 5, 101)[0], H.folds(e, 5, 202)[0])


def test_the_reported_row_is_the_mean_over_seeds_and_not_of_the_seeds():
    """`seed_mean` averages the measurements and leaves the labels alone.

    The mean of 101, 202 and 303 is 202, which would print in a seed column and
    look like a fit that happened.
    """
    rows = [dict(arm="pathology_features", site="both", loss="hazard",
                 target="teacher", seed=s, split=split, c_index=c, n=75,
                 stopped_on="inner split, never validation")
            for s, split, c in ((101, "validation", 0.60),
                                (202, "validation", 0.70),
                                (303, "validation", 0.80),
                                (101, "development", 0.90),
                                (202, "development", 0.92),
                                (303, "development", 0.94))]
    means = eval_mlp.seed_mean(pd.DataFrame(rows))
    assert len(means) == 2, means
    val = means[means.split == "validation"].iloc[0]
    assert abs(val.c_index - 0.70) < 1e-9, val.c_index
    assert "seed" not in means.columns, "the seed column was averaged"
    assert "stopped_on" not in means.columns
