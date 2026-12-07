"""`head_depth` reaches the teacher, defaults to the paper's, and survives a save.

The teacher half of the 2026-08-13 one-off: one more `Linear` and a
ReLU in the hazard head, on the student AND on the teacher it distils from.
The student's half is `test_student_head.py`; this file is the same two failure
modes on the other side, plus one the student does not have.

**It never reaches the model** -- `head_depth=2`, a teacher retrain, a student
refit against it, a table of two identical architectures. Nothing in the output
says so: the arm name does not change with depth, and the answer comes back
"no effect", which is what a real null looks like too.

**It reaches too much** -- the default has to be the head every published row
was fitted with, or `run_all.sh teacher` quietly stops rebuilding the teacher
behind the tables.

**And the one that is the teacher's alone: a checkpoint is a contract with a
different process.** `eval_student` reloads this file to build its distillation
target, so a depth the checkpoint does not record is a depth the student
rebuilds wrong. Parameters are stored positionally; the shallow head has two
fewer arrays, so the good case is a refusal on a leaf count and the bad case is
a future architecture where the counts happen to match.
"""

import tempfile
from pathlib import Path

import jax
import numpy as np
from flax import nnx

from spie.config import load_config
from spie.models import checkpoint as ckpt
from spie.models.abmil import GatedAttention
from spie.models.hazard import N_BINS
from spie.models.history_encoder import ARMS, HistoryEncoder

N_LABS, N_STATIC, WIDTH = 3, 4, 6


def leaves(model):
    return [np.asarray(x) for x in jax.tree.leaves(nnx.state(model, nnx.Param))]


def a_teacher(depth=1, seed=0, arm="history"):
    return ARMS[arm](n_labs=N_LABS, n_static=N_STATIC, width=WIDTH,
                     rngs=nnx.Rngs(seed), dropout=0.0, head_depth=depth)


def a_patient(n_visits=5, seed=1):
    r = np.random.default_rng(seed)
    x = r.normal(size=(1, n_visits, N_LABS)).astype(np.float32)
    m = np.ones((1, n_visits, N_LABS), np.float32)
    gap = r.random((1, n_visits)).astype(np.float32)
    visit_mask = np.ones((1, n_visits), np.float32)
    static = r.normal(size=(1, N_STATIC)).astype(np.float32)
    return x, m, gap, visit_mask, static


def test_the_shipped_default_is_the_head_every_published_row_was_fitted_with():
    assert int(load_config("teacher", []).head_depth) == 1


def test_the_config_key_reaches_the_constructor():
    assert len(leaves(a_teacher(2))) == len(leaves(a_teacher(1))) + 2


def test_the_key_reaches_the_model_the_fit_actually_builds():
    """Through `teacher_model` and the real config file, not through a
    constructor called by hand: `head_depth=2` typed on the command line has to
    survive the config loader and the fit's own call. The test above passes
    even if `fit` never reads the key."""
    from spie.evaluate.eval_teacher import teacher_model

    def built(overrides):
        cfg = load_config("teacher", overrides)
        cfg.width = WIDTH
        return leaves(teacher_model(cfg, N_LABS, N_STATIC, 0))

    assert len(built(["head_depth=2"])) == len(built([])) + 2


def test_it_reaches_the_two_control_arms_too():
    """`last_visit` and `static_only` are what "the history helped" is measured
    against. A capacity change the controls do not get makes the comparison a
    statement about depth instead."""
    for arm in ("last_visit", "static_only"):
        assert len(leaves(a_teacher(2, arm=arm))) == \
            len(leaves(a_teacher(1, arm=arm))) + 2, arm


def test_the_two_depths_are_different_models_at_the_same_seed():
    """Not a different parameter count -- a different function. Same seed and
    same patient, so everything but the head is identical."""
    p = a_patient()
    shallow = np.asarray(a_teacher(1, seed=42)(*p, deterministic=True))
    deep = np.asarray(a_teacher(2, seed=42)(*p, deterministic=True))
    assert not np.allclose(shallow, deep)


def test_a_depth_the_head_does_not_implement_stops_the_run():
    try:
        a_teacher(3)
    except ValueError as e:
        assert "head depth" in str(e)
        return
    raise AssertionError("head_depth=3 was accepted")


def test_depth_one_draws_exactly_the_parameters_the_old_head_drew():
    """The default teacher's weights, layer for layer, against a hand-built
    control: the construction `HistoryEncoder.__init__` performed before it
    routed its head through `HazardHead` -- encode, attention, dropout, one
    output Linear, off one `Rngs`.

    `nnx.Rngs` is a stream. A hidden layer built unconditionally and merely
    left unused at depth 1 would advance it and hand the output layer a
    different draw, so every published teacher number would move for a reason
    no config records -- and the students distilled from it would move with it.
    VERIFIED against that defect on 2026-08-13: make `HazardHead.hidden`
    unconditional and this fails.
    """
    r = nnx.Rngs(0)
    encode = nnx.Linear(2 * N_LABS + 1, WIDTH, rngs=r)
    attend = GatedAttention(WIDTH, WIDTH, rngs=r)
    nnx.Dropout(0.0, rngs=r)
    out = nnx.Linear(WIDTH + N_STATIC, N_BINS, rngs=r)
    control = [np.asarray(x) for x in jax.tree.leaves(
        [nnx.state(m, nnx.Param) for m in (encode, attend, out)])]

    got = leaves(a_teacher(1))
    assert len(got) == len(control)
    for a, b in zip(sorted(got, key=lambda x: (x.shape, x.sum())),
                    sorted(control, key=lambda x: (x.shape, x.sum()))):
        assert np.array_equal(a, b)


def test_depth_one_leaves_the_rng_stream_where_the_old_head_left_it():
    """The half of the defect above that identical parameters cannot show.

    Build the hidden layer unconditionally and merely THROW IT AWAY at depth 1
    -- `self.hidden = h if depth == 2 else None` -- and the weights above still
    match leaf for leaf, because the head is the last thing either class
    constructs. What moves is the stream: `nnx.Dropout` holds this same `Rngs`
    and draws a fresh key on every training call, so every dropout mask in
    every epoch would differ from the published fit while the initialisation
    looked untouched. That is the shape of failure this whole file exists for
    -- a change with no symptom that reads afterwards as head depth.

    So the assertion is about the stream's POSITION, taken by drawing one more
    layer out of it after the model is built. VERIFIED against that defect on
    2026-08-13.
    """
    def next_draw(r):
        return np.asarray(nnx.state(nnx.Linear(2, 2, rngs=r),
                                    nnx.Param)["kernel"].value)

    r = nnx.Rngs(0)
    ARMS["history"](n_labs=N_LABS, n_static=N_STATIC, width=WIDTH, rngs=r,
                    dropout=0.0, head_depth=1)
    after_model = next_draw(r)

    c = nnx.Rngs(0)
    nnx.Linear(2 * N_LABS + 1, WIDTH, rngs=c)
    GatedAttention(WIDTH, WIDTH, rngs=c)
    nnx.Dropout(0.0, rngs=c)
    nnx.Linear(WIDTH + N_STATIC, N_BINS, rngs=c)
    assert np.array_equal(after_model, next_draw(c))


def test_a_deep_teacher_reloads_as_a_deep_teacher():
    """The whole point of recording the depth: `eval_student` rebuilds this
    model from the file before it refills the weights."""
    from spie.evaluate.eval_teacher import load_teacher

    model = a_teacher(2, seed=7)
    p = a_patient()
    want = np.asarray(model(*p, deterministic=True))

    path = Path(tempfile.mkdtemp()) / "teacher_history_365d_seed7.npz"
    ckpt.save_model(
        path, model, centre=np.zeros(N_LABS, "float32"),
        scale=np.ones(N_LABS, "float32"), gap_scale=np.float32(365.0),
        labs=[f"lab{i}" for i in range(N_LABS)], arm="history",
        head_depth=np.int32(2), window=np.int32(365), width=np.int32(WIDTH),
        n_static=np.int32(N_STATIC), seed=np.int32(7), split="fingerprint")

    back, meta = load_teacher(path)
    assert int(meta["head_depth"]) == 2
    assert np.allclose(np.asarray(back(*p, deterministic=True)), want)


def test_a_checkpoint_from_before_the_key_loads_as_the_shallow_head_it_is():
    """Every teacher written before 2026-08-13 -- including the one the current
    tables were distilled from -- has no `head_depth` key, and all of them are
    depth 1. The default in the loader is that fact, not a convenience."""
    from spie.evaluate.eval_teacher import load_teacher

    model = a_teacher(1, seed=7)
    p = a_patient()
    want = np.asarray(model(*p, deterministic=True))

    path = Path(tempfile.mkdtemp()) / "teacher_history_365d_seed7.npz"
    ckpt.save_model(
        path, model, centre=np.zeros(N_LABS, "float32"),
        scale=np.ones(N_LABS, "float32"), gap_scale=np.float32(365.0),
        labs=[f"lab{i}" for i in range(N_LABS)], arm="history",
        window=np.int32(365), width=np.int32(WIDTH),
        n_static=np.int32(N_STATIC), seed=np.int32(7), split="fingerprint")

    back, meta = load_teacher(path)
    assert int(meta["head_depth"]) == 1
    assert np.allclose(np.asarray(back(*p, deterministic=True)), want)


def test_the_encoder_is_still_the_class_the_student_mirrors():
    """`HistoryEncoder` is `ARMS['history']`; the two controls are not it."""
    assert ARMS["history"] is HistoryEncoder
