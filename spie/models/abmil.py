"""Gated attention-based MIL over tiles, feeding the step 4.1 hazard head.

Step 4.4's arm: GigaPath tile embeddings, attention pooling, the shared head.
It is the control every distillation number in 4.5 is read against, and the
plan is explicit that it is not a formality -- without it there is no way to
say the distillation did anything.

**Why attention over TILES and not over slides.** The obvious reading of
"attention pooling" here is over a patient's slide embeddings. Measured, that
is nearly a no-op: the median biopsy has ONE slide (job 38980662; 214 of 296
biopsies have exactly one, and only 6 have more than four). Attention over a
bag of one is the identity. Tiles are where the bag actually is -- 753 scans
are indexed in the tile records -- and they are also where ABMIL's premise
holds: the plan's own §4.5 note says the signal is sparse across tiles, which
is the whole reason the mechanism exists.

**Gated attention (Ilse et al. 2018).** Two projections of each tile, one
through tanh and one through sigmoid, multiplied and then scored. The gate
matters at our size: a plain tanh attention saturates and spreads weight almost
uniformly, which reproduces mean pooling with extra parameters, and at 296
biopsies we cannot afford parameters that do nothing.

**The head is 4.1's, unmodified.** Ten half-year bins, masked BCE, risk read
off the bin boundaries at 2 and 5 years. That is the point of having fixed one
head across every arm: the difference between this arm and the morphometry arms
is the encoder and nothing else, so a difference in score is a statement about
features rather than about objectives.

`n_tiles` varies per bag, so bags are padded to a common length within a batch
and the padding is masked out of the attention softmax. Padding without masking
would let empty tiles take attention weight, which silently shrinks every real
tile's contribution by however much padding the batch happened to need.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float

from spie.models.hazard import N_BINS


class HazardHead(nnx.Module):
    """The pooled embedding -> N_BINS logits, at one of two depths.

    `depth=1` is `Linear(width, N_BINS)` and is what every arm in the paper was
    fitted with. `depth=2` inserts one `Linear(width, width)` and a ReLU before
    it -- a co-author's 2026-08-13 question, whether the head has enough capacity to
    turn a 64-wide embedding into ten bin hazards.

    **At depth 1 this draws exactly the parameters the bare `nnx.Linear` it
    replaced drew, and no others.** That is what makes the option free: the ten
    shallow fits already on disk are the baseline the deep head is read
    against, and reusing them is only legitimate if refitting one reproduces it
    bit for bit. `nnx.Rngs` is a stream, so a hidden layer constructed
    unconditionally and then left unused at depth 1 -- the obvious way to write
    this -- would advance that stream and hand the output layer a different
    draw. Every shallow fit would move, the arm would still train and still
    score, and the shift would read as head depth mattering when nothing had
    changed but the initialisation.
    `test_depth_one_draws_exactly_the_parameters_the_old_head_drew` is that
    guard, and it fails against exactly that mistake.
    """

    def __init__(self, width: int, out_dim: int, depth: int, rngs: nnx.Rngs):
        if depth not in (1, 2):
            raise ValueError(f"head depth must be 1 or 2, not {depth!r}")
        self.out = nnx.Linear(width, out_dim, rngs=rngs)
        self.hidden = (nnx.Linear(width, width, rngs=rngs) if depth == 2
                       else None)

    def __call__(
        self,
        pooled: Float[Array, "batch width"],
    ) -> Float[Array, "batch out_dim"]:
        if self.hidden is not None:
            pooled = jax.nn.relu(self.hidden(pooled))
        return self.out(pooled)


class GatedAttention(nnx.Module):
    """Attention weights over a bag of tiles, masked for padding."""

    def __init__(self, in_dim: int, width: int, rngs: nnx.Rngs):
        self.value = nnx.Linear(in_dim, width, rngs=rngs)
        self.gate = nnx.Linear(in_dim, width, rngs=rngs)
        self.score = nnx.Linear(width, 1, rngs=rngs)

    def __call__(
        self,
        tiles: Float[Array, "batch n_tiles in_dim"],
        mask: Float[Array, "batch n_tiles"],
    ) -> Float[Array, "batch n_tiles"]:
        a = jnp.tanh(self.value(tiles)) * jax.nn.sigmoid(self.gate(tiles))
        logits = self.score(a)[..., 0]
        # -inf on padded positions, so they take exactly zero weight rather
        # than a small one. A bag of all padding would be 0/0; the clip on the
        # denominator below is what keeps that finite.
        logits = jnp.where(mask > 0, logits, -jnp.inf)
        w = jax.nn.softmax(logits, axis=-1)
        return jnp.where(mask > 0, w, 0.0)


class ABMIL_hazard(nnx.Module):
    """tiles -> attention-pooled patient embedding -> N_BINS hazard logits.

    One encoder layer before the attention, because 1536-dimensional tiles
    entering a 1-dimensional score directly gives the attention no room to be
    anything but a linear projection of the input.
    """

    def __init__(self, in_dim: int, width: int, rngs: nnx.Rngs,
                 dropout: float = 0.25, head_depth: int = 1):
        self.encode = nnx.Linear(in_dim, width, rngs=rngs)
        self.attend = GatedAttention(width, width, rngs=rngs)
        self.dropout = nnx.Dropout(dropout, rngs=rngs)
        self.head = HazardHead(width, N_BINS, head_depth, rngs=rngs)

    def embed(
        self,
        tiles: Float[Array, "batch n_tiles in_dim"],
        mask: Float[Array, "batch n_tiles"],
        deterministic: bool = True,
    ):
        """(patient embedding, attention weights).

        The weights come back because they are the arm's only interpretable
        output -- which tiles the model looked at is the thing a pathologist
        can agree or disagree with, and 4.5's disagreement analysis needs it.
        """
        h = jax.nn.relu(self.encode(tiles))
        h = self.dropout(h, deterministic=deterministic)
        w = self.attend(h, mask)
        pooled = jnp.einsum("bn,bnd->bd", w, h)
        return pooled, w

    def __call__(
        self,
        tiles: Float[Array, "batch n_tiles in_dim"],
        mask: Float[Array, "batch n_tiles"],
        deterministic: bool = True,
    ) -> Float[Array, "batch n_bins"]:
        pooled, _ = self.embed(tiles, mask, deterministic)
        return self.head(pooled)


class ABMIL_aligned(nnx.Module):
    """ABMIL plus a projection from its pooled embedding into the teacher's.

    Step 4.5 part 3, and the plan is explicit that it is the risky one:
    "contrastive embedding alignment is strictly more machinery with more
    failure modes at n=166". So this is deliberately the SMALLEST thing that
    counts as embedding alignment -- one linear projection, and a cosine loss
    against the teacher's pooled vector, added to the scalar objective rather
    than replacing it.

    A projection is unavoidable: the student pools to `width` and the teacher
    to `teacher_dim`, and those differ. Matching in the student's space instead
    would mean projecting the TEACHER, which trains nothing in the student and
    lets the projection absorb the mismatch.

    The hazard head still reads the student's own pooled embedding, not the
    projection. Alignment is a regulariser on the representation; routing the
    prediction through the projection would make the arm a different model
    rather than the same model with an extra constraint.
    """

    def __init__(self, in_dim: int, width: int, teacher_dim: int,
                 rngs: nnx.Rngs, dropout: float = 0.25, head_depth: int = 1):
        self.encode = nnx.Linear(in_dim, width, rngs=rngs)
        self.attend = GatedAttention(width, width, rngs=rngs)
        self.dropout = nnx.Dropout(dropout, rngs=rngs)
        self.project = nnx.Linear(width, teacher_dim, rngs=rngs)
        self.head = HazardHead(width, N_BINS, head_depth, rngs=rngs)

    def embed(self, tiles, mask, deterministic: bool = True):
        h = jax.nn.relu(self.encode(tiles))
        h = self.dropout(h, deterministic=deterministic)
        w = self.attend(h, mask)
        return jnp.einsum("bn,bnd->bd", w, h), w

    def aligned(self, tiles, mask, deterministic: bool = True):
        """(hazard logits, projected embedding) in one forward pass."""
        pooled, _ = self.embed(tiles, mask, deterministic)
        return self.head(pooled), self.project(pooled)

    def __call__(self, tiles, mask, deterministic: bool = True):
        pooled, _ = self.embed(tiles, mask, deterministic)
        return self.head(pooled)


class MeanPool_hazard(nnx.Module):
    """The same network with the attention replaced by a mean over tiles.

    Here because "attention pooling helped" is a claim, and the only way to
    make it one is to run the identical encoder and head without it. If this
    matches ABMIL, the attention is decoration and the paper should say so
    rather than describing a mechanism that did nothing.
    """

    def __init__(self, in_dim: int, width: int, rngs: nnx.Rngs,
                 dropout: float = 0.25):
        self.encode = nnx.Linear(in_dim, width, rngs=rngs)
        self.dropout = nnx.Dropout(dropout, rngs=rngs)
        self.head = nnx.Linear(width, N_BINS, rngs=rngs)

    def embed(self, tiles, mask, deterministic: bool = True):
        h = jax.nn.relu(self.encode(tiles))
        h = self.dropout(h, deterministic=deterministic)
        w = mask / jnp.maximum(mask.sum(axis=-1, keepdims=True), 1.0)
        return jnp.einsum("bn,bnd->bd", w, h), w

    def __call__(self, tiles, mask, deterministic: bool = True):
        pooled, _ = self.embed(tiles, mask, deterministic)
        return self.head(pooled)
