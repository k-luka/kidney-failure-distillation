"""One model per arm. `width` is the hidden size and is the same 64 everywhere.

    wsi_MLP        768 -> width -> out_dim
    clinical_MLP    16 -> width -> width -> out_dim
    fused_MLP      768 -> width and 16 -> width, concat 2*width -> width -> out_dim

`out_dim` is 2 under the two-horizon BCE objective, one logit per horizon, and
1 under the Cox objective, where the head emits a single risk score and the two
horizons come from a baseline hazard fitted afterwards.

The clinical block gets the extra layer because 16 inputs need depth to reach
the capacity the image block gets from its input dimension alone. The fused arm
encodes each block to `width` before the concat, so neither side enters at the
other's scale and its parameter count stays comparable to wsi_MLP's.
"""

from flax import nnx
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array


class wsi_MLP(nnx.Module):
    """The slide embeddings alone: img_dim -> width -> out_dim."""

    def __init__(
        self,
        img_dim: int,
        width: int,
        rngs: nnx.Rngs,
        out_dim: int = 2,
    ):
        self.mlp = nnx.Sequential(
            nnx.Linear(img_dim, width, rngs=rngs),
            jax.nn.relu,
            nnx.Linear(width, out_dim, rngs=rngs),
        )

    def __call__(
        self,
        img_embedding: Float[Array, "img_dim"],
    ) -> Float[Array, "out_dim"]:
        return self.mlp(img_embedding)


class clinical_MLP(nnx.Module):
    """The KFRE-8 block alone: clin_dim -> width -> width -> out_dim."""

    def __init__(
        self,
        clin_dim: int,
        width: int,
        rngs: nnx.Rngs,
        out_dim: int = 2,
    ):
        self.mlp = nnx.Sequential(
            nnx.Linear(clin_dim, width, rngs=rngs),
            jax.nn.relu,
            nnx.Linear(width, width, rngs=rngs),
            jax.nn.relu,
            nnx.Linear(width, out_dim, rngs=rngs),
        )

    def __call__(
        self,
        clinical_values: Float[Array, "clin_dim"],
    ) -> Float[Array, "out_dim"]:
        return self.mlp(clinical_values)


class fused_MLP(nnx.Module):
    """Both blocks, each encoded to `width` before they meet.

    The concat is 2*width rather than 2*img_dim: the clinical side is not
    inflated to the image dimension, so the fusion layer sees the two blocks at
    the same scale and the arm stays the size of wsi_MLP rather than dwarfing it.
    """

    def __init__(
        self,
        img_dim: int,
        clin_dim: int,
        width: int,
        rngs: nnx.Rngs,
        out_dim: int = 2,
    ):
        self.img_embed = nnx.Linear(img_dim, width, rngs=rngs)
        self.clin_embed = nnx.Linear(clin_dim, width, rngs=rngs)
        self.fusion_mlp = nnx.Linear(2 * width, width, rngs=rngs)
        self.out_projection = nnx.Linear(width, out_dim, rngs=rngs)

    def __call__(
        self,
        img_embedding: Float[Array, "img_dim"],
        clinical_values: Float[Array, "clin_dim"],
    ) -> Float[Array, "out_dim"]:
        img = jax.nn.relu(self.img_embed(img_embedding))
        clin = jax.nn.relu(self.clin_embed(clinical_values))
        x = jnp.concat([img, clin])
        hidden = jax.nn.relu(self.fusion_mlp(x))
        return self.out_projection(hidden)


class modal_MLP(nnx.Module):
    """Any subset of the input blocks, each encoded to `width` before they meet.

    Added 2026-08-10 for the seven-arm sweep. `fused_MLP` above is this shape
    for exactly two blocks; this generalises it to one, two or three so that
    all seven arms share an architecture. **That sharing is the point.** Seven
    arms built from three different classes would differ in depth and
    parameter count as well as in inputs, and a table comparing them would be
    reporting both at once with no way to tell which.

    Each block is projected to `width` first, so a 768-wide image block and a
    16-wide clinical block enter the concatenation at the same scale rather
    than the image side dominating by dimension alone. A single-block arm is
    therefore dim -> width -> width -> out_dim, which is `clinical_MLP`'s depth
    for every modality rather than only for the small one.
    """

    def __init__(
        self,
        dims: tuple[int, ...],
        width: int,
        rngs: nnx.Rngs,
        out_dim: int = 2,
    ):
        if not dims:
            raise ValueError("modal_MLP needs at least one input block")
        # nnx.List, not a plain list: flax treats a bare list assigned to a
        # module attribute as static, and refuses it once it contains
        # parameters. A plain list here builds nothing and raises on
        # construction, so this is not a subtlety that could survive a run.
        self.embed = nnx.List([nnx.Linear(d, width, rngs=rngs) for d in dims])
        self.fusion_mlp = nnx.Linear(len(dims) * width, width, rngs=rngs)
        self.out_projection = nnx.Linear(width, out_dim, rngs=rngs)

    def __call__(self, *blocks: Float[Array, "dim"]) -> Float[Array, "out_dim"]:
        if len(blocks) != len(self.embed):
            raise ValueError(
                f"modal_MLP was built for {len(self.embed)} blocks and called "
                f"with {len(blocks)}")
        z = [jax.nn.relu(e(x)) for e, x in zip(self.embed, blocks)]
        hidden = jax.nn.relu(self.fusion_mlp(jnp.concat(z)))
        return self.out_projection(hidden)
