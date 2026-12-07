"""Run a block of test arithmetic at full float32, for the masking invariants.

Four tests assert that padding changes a prediction by nothing: three in
`test_abmil.py` over the tile axis, one in `test_history.py` over the visit
axis. They are the tests that matter most in this suite -- if padding takes
weight, a patient's prediction depends on who else was in their minibatch --
and they are stated as an exact equality with a tolerance, `atol=1e-5`, that is
there to absorb float32 reassociation and nothing more.

That tolerance is a CPU tolerance. On the L4 the same assertion fails, because
JAX's default matmul precision on an NVIDIA card is TF32, whose 10-bit mantissa
puts the two reductions 1.75e-5 apart -- measured on 2026-08-11, on the exact
bag the first of those tests builds:

    max |tight - padded| at default precision:  1.7523766e-05
    max |tight - padded| at highest precision:  0.0

So the mask is exactly right and the tensor cores are approximately right, and
raising the tolerance until the test stops complaining would throw away the
only part of that sentence worth asserting. These four run at `highest`
instead, where the difference is a true zero on either kind of hardware.

WHAT THIS DOES NOT CLAIM. Production runs at the default precision, so in a
real fit padding does move a hazard logit by around 1e-5. That is far below
anything that reorders two patients, which is what every metric we report is a
function of -- but it is a real difference, and it is the reason this file
exists rather than a wider `atol`.
"""

from __future__ import annotations

from contextlib import contextmanager

import jax


@contextmanager
def exact_matmul():
    """Full float32 matmuls inside the block, whatever the device prefers."""
    was = jax.config.jax_default_matmul_precision
    jax.config.update("jax_default_matmul_precision", "highest")
    try:
        yield
    finally:
        jax.config.update("jax_default_matmul_precision", was)
