"""The 4.5 teacher: a patient's clinic history -> the shared hazard head.

Shape of the thing. Each patient is a variable-length set of clinic days; each
day carries a value and a present-flag for every lab in `history.ALLOWED`, plus
how many days before the anchor it happened. A per-visit encoder turns each day
into a vector, gated attention pools the days into one patient vector, the
statics are concatenated, and the shared `hazard` head emits N_BINS logits --
so the 2- and 5-year risks come off the same head every other arm uses and the
numbers are comparable without a conversion.

Why this and not a transformer. The median teacher patient has 6 clinic days
(measured 2026-08-10). Self-attention across 6 tokens has little to model that
a pooled encoder does not, and it would add parameters at the one place where
the student -- 166 patients -- cannot follow. The architecture deliberately
MIRRORS `abmil.ABMIL_hazard`: same gated attention, same pooling, same head.
The student is meant to reproduce this model's embedding later, and an
alignment between two differently-shaped spaces is a harder problem that
nothing here requires.

Missingness is a feature, not a hole to fill. `x` is zero wherever a lab was
not drawn and `m` says so, and both go into the encoder. Imputing a median
instead would tell the model a value was measured and found average, which is
a different and false statement -- and at 21.6% uACR coverage it would be the
statement made about most patients.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jaxtyping import Array, Float

from spie.models.abmil import GatedAttention, HazardHead
from spie.models.hazard import N_BINS


class Standardiser:
    """Per-lab centre and scale, computed on TRAINING patients only.

    Median and IQR rather than mean and sd: creatinine, uACR and triglycerides
    all have long right tails, and a scale set by an outlier squashes the range
    the model actually has to discriminate over into nothing.

    Computed over observed values only -- a lab present for 21% of patients
    would otherwise get a centre pulled most of the way to zero by the
    placeholder zeros, and the standardised "missing" value would then land in
    the middle of the observed range instead of outside it.
    """

    def __init__(self, x, m, gap_scale=365.0):
        obs = m > 0
        self.centre = np.zeros(x.shape[-1], "float32")
        self.scale = np.ones(x.shape[-1], "float32")
        for k in range(x.shape[-1]):
            v = x[..., k][obs[..., k]]
            if v.size < 2:
                continue
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            self.centre[k] = med
            # a lab whose middle half is a single value has no spread to divide
            # by; leaving the scale at 1 keeps it finite and harmless
            self.scale[k] = (q3 - q1) if (q3 - q1) > 1e-6 else 1.0
        self.gap_scale = float(gap_scale)

    def __call__(self, x, m, gap):
        z = (x - self.centre) / self.scale
        return np.where(m > 0, z, 0.0).astype("float32"), \
            (gap / self.gap_scale).astype("float32")


class HistoryEncoder(nnx.Module):
    """visits -> attention-pooled patient vector -> N_BINS hazard logits."""

    def __init__(self, n_labs: int, n_static: int, width: int, rngs: nnx.Rngs,
                 dropout: float = 0.2, head_depth: int = 1):
        # value, present-flag and recency per visit. The flag is a real input:
        # "this lab was ordered" is itself clinical information, and at these
        # coverage rates it is often the only information a lab carries.
        self.encode = nnx.Linear(2 * n_labs + 1, width, rngs=rngs)
        self.attend = GatedAttention(width, width, rngs=rngs)
        self.dropout = nnx.Dropout(dropout, rngs=rngs)
        # The student's head, at the same depth key, for the same reason the
        # rest of this class mirrors ABMIL: the two are compared, so a capacity
        # change made on one side and not the other is a confound. At depth 1
        # `HazardHead` draws exactly what the `nnx.Linear` here drew, so the
        # default is the published teacher and not a re-initialisation of it.
        self.head = HazardHead(width + n_static, N_BINS, head_depth, rngs=rngs)

    def embed(
        self,
        x: Float[Array, "batch visits labs"],
        m: Float[Array, "batch visits labs"],
        gap: Float[Array, "batch visits"],
        visit_mask: Float[Array, "batch visits"],
        deterministic: bool = True,
    ):
        """(patient embedding, attention weights over visits).

        The weights come back for the same reason ABMIL's do: which visits the
        teacher leaned on is what makes a teacher-student disagreement
        interpretable rather than just a residual.
        """
        tok = jnp.concatenate([x, m, gap[..., None]], axis=-1)
        h = jax.nn.relu(self.encode(tok))
        h = self.dropout(h, deterministic=deterministic)
        w = self.attend(h, visit_mask)
        return jnp.einsum("bv,bvd->bd", w, h), w

    def __call__(self, x, m, gap, visit_mask, static,
                 deterministic: bool = True) -> Float[Array, "batch n_bins"]:
        pooled, _ = self.embed(x, m, gap, visit_mask, deterministic)
        # statics join AFTER the pooling: age and sex do not vary across
        # visits, so putting them in every token would only let the attention
        # spend capacity rediscovering that they are constant.
        return self.head(jnp.concatenate([pooled, static], axis=-1))


class StaticOnly(nnx.Module):
    """The same head on the statics alone -- age, sex, site, no labs at all.

    The control that says whether the history is doing anything. A teacher that
    beats KFRE on 119,171 patients while this control does too has found the
    cohort's base rates, not its trajectories, and distilling it would teach the
    student demographics.
    """

    def __init__(self, n_labs: int, n_static: int, width: int, rngs: nnx.Rngs,
                 dropout: float = 0.2, head_depth: int = 1):
        self.hidden = nnx.Linear(n_static, width, rngs=rngs)
        self.dropout = nnx.Dropout(dropout, rngs=rngs)
        self.head = HazardHead(width, N_BINS, head_depth, rngs=rngs)

    def embed(self, x, m, gap, visit_mask, deterministic: bool = True):
        raise NotImplementedError(
            "StaticOnly has no history embedding; it exists to be compared "
            "against one. Distil from HistoryEncoder.")

    def __call__(self, x, m, gap, visit_mask, static, deterministic: bool = True):
        h = self.dropout(jax.nn.relu(self.hidden(static)),
                         deterministic=deterministic)
        return self.head(h)


class LastVisit(nnx.Module):
    """Attention replaced by "take the visit nearest the anchor".

    The second control, and the sharper one. KFRE reads the most recent value
    of each covariate and nothing else, so if this matches the full encoder
    then the trajectory adds nothing over the snapshot -- which is a finding
    about CKD, not a bug, and one the paper should state rather than describe
    an attention mechanism that changed no number.
    """

    def __init__(self, n_labs: int, n_static: int, width: int, rngs: nnx.Rngs,
                 dropout: float = 0.2, head_depth: int = 1):
        self.encode = nnx.Linear(2 * n_labs + 1, width, rngs=rngs)
        self.dropout = nnx.Dropout(dropout, rngs=rngs)
        self.head = HazardHead(width + n_static, N_BINS, head_depth, rngs=rngs)

    def embed(self, x, m, gap, visit_mask, deterministic: bool = True):
        # visit 0 is the nearest the anchor: history.pack sorts by gap
        # ascending and keeps the nearest max_visits.
        tok = jnp.concatenate([x[:, :1], m[:, :1], gap[:, :1, None]], axis=-1)
        h = jax.nn.relu(self.encode(tok))[:, 0]
        h = self.dropout(h, deterministic=deterministic)
        w = jnp.zeros_like(visit_mask).at[:, 0].set(visit_mask[:, 0])
        return h, w

    def __call__(self, x, m, gap, visit_mask, static, deterministic: bool = True):
        pooled, _ = self.embed(x, m, gap, visit_mask, deterministic)
        return self.head(jnp.concatenate([pooled, static], axis=-1))


ARMS = {"history": HistoryEncoder, "last_visit": LastVisit,
        "static_only": StaticOnly}
