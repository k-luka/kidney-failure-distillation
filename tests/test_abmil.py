"""Attention pooling and the bag builder, against things that must be true.

The one that earns its place most: **padding must take exactly zero attention
weight.** A bag is a biopsy's tiles and bags differ in size by orders of
magnitude here, so every batch is mostly padding for its smallest member. If
padding takes weight, each real tile's contribution shrinks by however much
padding the batch happened to need -- which means a patient's prediction
depends on who else was in their minibatch. That is invisible in a loss curve
and fatal in a result.
"""

import numpy as np
from flax import nnx

import jax

from exact import exact_matmul
from spie.data import bags as bg
from spie.models.abmil import (ABMIL_aligned, ABMIL_hazard, GatedAttention,
                               HazardHead, MeanPool_hazard)
from spie.models.hazard import N_BINS


def rand_bag(n, dim=8, seed=0):
    return np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)


# ---- attention ------------------------------------------------------------

def test_attention_weights_sum_to_one_over_real_tiles():
    att = GatedAttention(8, 4, nnx.Rngs(0))
    x = np.stack([rand_bag(5, seed=1), rand_bag(5, seed=2)])
    m = np.ones((2, 5), np.float32)
    w = np.asarray(att(x, m))
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-5)


def test_padding_takes_exactly_zero_weight():
    """Not "almost zero" -- exactly, because the softmax is masked, not damped."""
    att = GatedAttention(8, 4, nnx.Rngs(0))
    x = np.stack([rand_bag(6, seed=3)])
    m = np.array([[1, 1, 1, 0, 0, 0]], np.float32)
    w = np.asarray(att(x, m))
    assert (w[0, 3:] == 0).all()
    assert abs(w[0, :3].sum() - 1.0) < 1e-5


def test_padding_does_not_change_the_prediction():
    """The property the previous test exists to protect, end to end.

    The same bag, once alone and once padded to twice its length, must give the
    same hazard logits. If it does not, a patient's prediction depends on the
    largest bag in their minibatch.

    Full precision because the equality is exact and TF32 is not; see
    `tests/exact.py`.
    """
    with exact_matmul():
        model = ABMIL_hazard(8, 6, nnx.Rngs(0), dropout=0.0)
        bag = rand_bag(7, seed=5)
        tight = model(bag[None], np.ones((1, 7), np.float32), deterministic=True)

        padded = np.zeros((1, 20, 8), np.float32)
        padded[0, :7] = bag
        mask = np.zeros((1, 20), np.float32)
        mask[0, :7] = 1.0
        loose = model(padded, mask, deterministic=True)
        assert np.allclose(np.asarray(tight), np.asarray(loose), atol=1e-5)


def test_padding_with_nonzero_junk_still_does_not_leak():
    """Padded positions holding garbage rather than zeros must still be ignored.

    `pad_batch` writes zeros, so this is belt and braces -- but a future caller
    that pads with anything else should not silently change every prediction.
    """
    with exact_matmul():
        model = ABMIL_hazard(8, 6, nnx.Rngs(0), dropout=0.0)
        bag = rand_bag(4, seed=6)
        tight = model(bag[None], np.ones((1, 4), np.float32), deterministic=True)

        junk = np.full((1, 10, 8), 99.0, np.float32)
        junk[0, :4] = bag
        mask = np.zeros((1, 10), np.float32)
        mask[0, :4] = 1.0
        assert np.allclose(np.asarray(tight),
                           np.asarray(model(junk, mask, deterministic=True)),
                           atol=1e-5)


def test_output_is_one_logit_per_hazard_bin():
    """The head is 4.1's, so the arm emits N_BINS and not two horizons."""
    model = ABMIL_hazard(8, 6, nnx.Rngs(0), dropout=0.0)
    out = model(rand_bag(5)[None], np.ones((1, 5), np.float32))
    assert out.shape == (1, N_BINS)


def test_mean_pool_control_ignores_padding_too():
    """The control has to be a fair control, which means the same masking."""
    with exact_matmul():
        model = MeanPool_hazard(8, 6, nnx.Rngs(0), dropout=0.0)
        bag = rand_bag(5, seed=7)
        tight = model(bag[None], np.ones((1, 5), np.float32), deterministic=True)
        padded = np.zeros((1, 12, 8), np.float32)
        padded[0, :5] = bag
        mask = np.zeros((1, 12), np.float32)
        mask[0, :5] = 1.0
        assert np.allclose(np.asarray(tight),
                           np.asarray(model(padded, mask, deterministic=True)),
                           atol=1e-5)


def test_attention_and_mean_differ():
    """If they agreed the attention would be decoration; the run must be able
    to tell them apart before it is asked whether they differ on real data."""
    a = ABMIL_hazard(8, 6, nnx.Rngs(0), dropout=0.0)
    b = MeanPool_hazard(8, 6, nnx.Rngs(0), dropout=0.0)
    x, m = rand_bag(9, seed=8)[None], np.ones((1, 9), np.float32)
    assert not np.allclose(np.asarray(a(x, m)), np.asarray(b(x, m)))


# ---- head depth -----------------------------------------------------------
#
# The one-off of 2026-08-13: one more Linear and ReLU in the hazard head. The
# tests that matter are not that the deep head runs -- it is three lines -- but
# that turning the option OFF leaves the arm byte-for-byte what it was, because
# the ten shallow fits already on disk are the baseline the experiment is read
# against and refitting them would cost a GPU hour to prove nothing.

def _param_leaves(model):
    return [np.asarray(x) for x in jax.tree.leaves(nnx.state(model, nnx.Param))]


def test_depth_one_draws_exactly_the_parameters_the_old_head_drew():
    """The default arm's weights, layer for layer, against a hand-built control.

    The control is the construction `ABMIL_hazard.__init__` performed before
    `HazardHead` existed: encode, attention, dropout, output, off one `Rngs`.
    `nnx.Rngs` is a stream, so a hidden layer built unconditionally and merely
    left unused at depth 1 would advance it and hand the output layer a
    different draw. The arm would still train and still score, and every
    shallow number would move for a reason no config records -- which would
    then be read as the deep head having done something. VERIFIED against that
    defect on 2026-08-13: make `self.hidden` unconditional and this fails.
    """
    r = nnx.Rngs(0)
    encode = nnx.Linear(8, 6, rngs=r)
    attend = GatedAttention(6, 6, rngs=r)
    nnx.Dropout(0.0, rngs=r)
    out = nnx.Linear(6, N_BINS, rngs=r)
    control = [np.asarray(x) for x in jax.tree.leaves(
        [nnx.state(m, nnx.Param) for m in (encode, attend, out)])]

    got = _param_leaves(ABMIL_hazard(8, 6, nnx.Rngs(0), dropout=0.0))
    assert len(got) == len(control)
    for a, b in zip(sorted(got, key=lambda x: (x.shape, x.sum())),
                    sorted(control, key=lambda x: (x.shape, x.sum()))):
        assert np.array_equal(a, b)


def test_depth_two_adds_exactly_one_square_layer():
    """Two more parameter arrays, of the shapes a width->width Linear has."""
    shallow = _param_leaves(ABMIL_hazard(8, 6, nnx.Rngs(0), dropout=0.0))
    deep = _param_leaves(
        ABMIL_hazard(8, 6, nnx.Rngs(0), dropout=0.0, head_depth=2))
    assert len(deep) == len(shallow) + 2
    extra = sorted([x.shape for x in deep])
    assert extra.count((6, 6)) == sorted(x.shape for x in shallow).count((6, 6)) + 1


def test_depth_two_is_not_a_relabelling_of_depth_one():
    """Same seed, same bag, different logits -- or the flag does nothing."""
    x, m = rand_bag(9, seed=21)[None], np.ones((1, 9), np.float32)
    a = ABMIL_hazard(8, 6, nnx.Rngs(3), dropout=0.0)
    b = ABMIL_hazard(8, 6, nnx.Rngs(3), dropout=0.0, head_depth=2)
    assert not np.allclose(np.asarray(a(x, m)), np.asarray(b(x, m)))


def test_the_deep_head_is_relu_and_not_two_stacked_linears():
    """Two Linears with nothing between them collapse to one, so the arm would
    have more parameters and exactly the same expressive power -- a change that
    costs GPU time and cannot possibly show an effect. Feed the head a vector
    and its negation: a linear map takes one to minus the other, a ReLU does
    not."""
    head = HazardHead(6, N_BINS, 2, nnx.Rngs(0))
    v = np.random.default_rng(4).normal(size=(1, 6)).astype(np.float32)
    pos, neg = np.asarray(head(v)), np.asarray(head(-v))
    assert not np.allclose(pos, -neg, atol=1e-4)


def test_the_alignment_arm_takes_the_same_option():
    """Arm 3 shares the head, so an experiment on head depth that reached two
    of the three arms would put two architectures in one table."""
    deep = _param_leaves(ABMIL_aligned(8, 6, 5, nnx.Rngs(0), dropout=0.0,
                                       head_depth=2))
    shallow = _param_leaves(ABMIL_aligned(8, 6, 5, nnx.Rngs(0), dropout=0.0))
    assert len(deep) == len(shallow) + 2


def test_an_unimplemented_depth_is_refused_at_construction():
    """Not silently clamped. `head_depth=3` in a config is a typo or a plan,
    and either way the run must stop before it spends a GPU."""
    for bad in (0, 3, -1):
        try:
            HazardHead(6, N_BINS, bad, nnx.Rngs(0))
        except ValueError:
            continue
        raise AssertionError(f"head depth {bad} was accepted")


# ---- the bag builder ------------------------------------------------------

def test_pad_batch_shapes_and_mask():
    out, mask = bg.pad_batch([rand_bag(3, 4), rand_bag(7, 4), rand_bag(1, 4)])
    assert out.shape == (3, 7, 4)
    assert mask.sum(axis=1).tolist() == [3.0, 7.0, 1.0]
    assert (out[0, 3:] == 0).all()


def test_pad_batch_subsamples_only_when_asked():
    big = rand_bag(50, 4)
    out, mask = bg.pad_batch([big])
    assert out.shape[1] == 50
    capped, cmask = bg.pad_batch([big], max_tiles=10)
    assert capped.shape[1] == 10 and cmask.sum() == 10


def test_pad_batch_without_rng_is_deterministic():
    """An evaluation cap must give the same answer twice, or no score is real."""
    big = rand_bag(40, 4, seed=11)
    a, _ = bg.pad_batch([big], max_tiles=9)
    b, _ = bg.pad_batch([big], max_tiles=9)
    assert np.array_equal(a, b)


def test_pad_batch_subsample_keeps_tiles_unchanged():
    """Subsampling picks rows; it must never alter one."""
    big = rand_bag(30, 4, seed=12)
    rng = np.random.default_rng(0)
    out, mask = bg.pad_batch([big], max_tiles=5, rng=rng)
    for row in out[0][:5]:
        assert any(np.allclose(row, t) for t in big)


def test_pad_batch_handles_an_empty_bag():
    """A biopsy whose scans are all excluded is a zero-length bag, not a crash.

    It must come back fully masked so it contributes nothing, rather than as a
    bag of one zero tile that the attention then has to put all its weight on.
    """
    out, mask = bg.pad_batch([np.zeros((0, 4), np.float32), rand_bag(3, 4)])
    assert out.shape[0] == 2
    assert mask[0].sum() == 0
    assert mask[1].sum() == 3
