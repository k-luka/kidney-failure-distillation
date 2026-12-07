"""`head_depth` reaches the student's constructor, and defaults to the paper's.

The one-off of 2026-08-13: does one more `Linear(64, 64)` and a ReLU
in the hazard head help? The experiment is a config key, and a config key has
two failure modes that a run cannot tell you about.

**It never reaches the model.** `head_depth=2` on the command line, an hour of
GPU, a table -- of two identical architectures. Nothing in the output says so:
the arm names do not change with depth, the metrics are plausible, and the
answer comes back "no effect", which is also what a real null looks like.
`student_model` exists to be callable without a GPU for exactly this reason.

**It reaches too much.** The default has to be the shape every published row
was fitted with, or `run_all.sh student` quietly stops reproducing the paper.
"""

import numpy as np
from flax import nnx

from spie.config import load_config
from spie.evaluate.eval_student import student_model


def jax_leaves(model):
    import jax
    return [np.asarray(x) for x in jax.tree.leaves(nnx.state(model, nnx.Param))]


def small(cfg):
    """The config as loaded, shrunk to something that builds instantly.

    `tile_dim` and `width` only, so `head_depth` is read off the real file and
    not off a stub that could disagree with it.
    """
    cfg.tile_dim, cfg.width = 8, 6
    return cfg


def test_the_shipped_default_is_the_head_every_published_row_was_fitted_with():
    assert int(load_config("student", []).head_depth) == 1


def test_the_config_key_reaches_the_constructor():
    shallow = student_model(small(load_config("student", [])), 0)
    deep = student_model(small(load_config("student", ["head_depth=2"])), 0)
    assert len(jax_leaves(deep)) == len(jax_leaves(shallow)) + 2


def test_it_reaches_the_alignment_arm_too():
    shallow = student_model(small(load_config("student", [])), 0, 5)
    deep = student_model(small(load_config("student", ["head_depth=2"])), 0, 5)
    assert len(jax_leaves(deep)) == len(jax_leaves(shallow)) + 2


def test_the_two_depths_are_different_models_at_the_same_seed():
    """Not just a different parameter count -- a different function. Same seed,
    same bag, so anything but the head is identical."""
    x = np.random.default_rng(0).normal(size=(1, 5, 8)).astype(np.float32)
    m = np.ones((1, 5), np.float32)
    a = student_model(small(load_config("student", [])), 42)
    b = student_model(small(load_config("student", ["head_depth=2"])), 42)
    assert not np.allclose(np.asarray(a(x, m, deterministic=True)),
                           np.asarray(b(x, m, deterministic=True)))


def test_a_depth_the_head_does_not_implement_stops_the_run():
    """Before the GPU, not after. `head_depth=3` is a typo or a plan."""
    try:
        student_model(small(load_config("student", ["head_depth=3"])), 0)
    except ValueError as e:
        assert "head depth" in str(e)
        return
    raise AssertionError("head_depth=3 was accepted")
