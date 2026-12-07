"""One on-disk format for every model this repo fits.

Until now only `eval_teacher` saved anything, because only the teacher had a
consumer -- the student distils from a checkpoint, so one had to exist. Every
other arm was fitted, scored and thrown away, which meant a figure wanting the
per-patient predictions of an arm that had already run was a full retrain
rather than a reload. This is that format, factored out of `eval_teacher.save`
without changing a byte of what it writes: teacher checkpoints written before
this file existed still load.

WHAT A CHECKPOINT HOLDS

    format      this file's version, so a future change can refuse an old file
    n_leaves    how many parameter arrays follow
    p0..pN      the parameters, in pytree-leaf order
    <meta>      whatever the arm needs to apply itself to a new cohort

THE PARAMETERS ARE POSITIONAL, NOT NAMED

Leaves are stored in `jax.tree.leaves` order rather than under flax's path
names. The tree structure is fixed by the architecture, which the metadata
carries, so a loader rebuilds the identical structure and refills it by
position -- no dependence on flax's internal path-naming, which has moved
between versions before.

THE STANDARDISER TRAVELS WITH THE WEIGHTS

Every arm here standardises its inputs on statistics fitted to its own training
rows. A loader that re-derived centre and scale from whatever cohort it was
handed would feed the model differently-scaled inputs than it was trained on --
a silent corruption that reads as the model simply being worse on the new
cohort. `eval_teacher.save` established that rule; `save_model` enforces it by
making the standardiser an argument rather than an option.

REFUSE, DO NOT COERCE

A checkpoint from a different width, a different feature list or a different
split would otherwise load without complaint and produce confident nonsense.
Every mismatch here raises. The worst failure available in this project is a
student training happily against a corrupted target.
"""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

FORMAT = 1


def _as_meta(value):
    """Metadata as an array `np.savez` can write without pickling.

    `allow_pickle=False` on the way back in is what makes a checkpoint safe to
    load from a share, so nothing may be written that needs pickling: strings
    become string arrays, sequences of strings become string arrays, numbers
    become scalars.
    """
    if isinstance(value, (str, Path)):
        return np.asarray(str(value), dtype=str)
    if isinstance(value, (list, tuple)):
        return np.asarray([str(v) for v in value], dtype=str)
    return np.asarray(value)


def save_arrays(path, arrays, **meta):
    """`arrays` plus `meta` into one .npz. Returns the path written.

    The array list is the model's parameters for a neural arm and the fitted
    coefficients for a linear one; nothing here cares which.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {f"p{i}": np.asarray(a) for i, a in enumerate(arrays)}
    np.savez_compressed(
        path, format=np.int32(FORMAT), n_leaves=np.int32(len(arrays)),
        **{k: _as_meta(v) for k, v in meta.items()}, **payload)
    return path


def save_model(path, model, *, centre=None, scale=None, standardiser=None,
               **meta):
    """A flax nnx model, with the standardiser it was fitted under.

    One of two things must be given, and this refuses to write without either:
    the standardiser itself as `centre`/`scale`, or `standardiser` naming the
    deterministic procedure that rebuilds it. Weights saved without either are
    weights nobody can correctly apply later, and the failure is silent -- the
    model looks worse on the new cohort rather than mis-fed.

    `standardiser` is for the arms whose statistics are a pure function of the
    committed split and the compiled tables, so that re-deriving them is exact
    rather than approximate: `eval_mlp` gets its blocks from
    `dataloader.load`, which fits centre and scale on the development rows
    every time it is called and returns the same numbers for the same
    arguments. Those arguments go in the metadata instead.
    """
    if standardiser is None and (centre is None or scale is None):
        raise ValueError(
            f"REFUSING TO WRITE {path}: give centre and scale, or name the "
            f"procedure that rebuilds them as standardiser=.")
    leaves = jax.tree.leaves(nnx.state(model, nnx.Param))
    stats = {} if centre is None else {"centre": np.asarray(centre),
                                       "scale": np.asarray(scale)}
    out = save_arrays(path, leaves, standardiser=(standardiser or "inline"),
                      **stats, **meta)
    print(f"  saved {out}  ({len(leaves)} parameter arrays)")
    return out


def open_checkpoint(path):
    """The npz, with the format checked. Metadata is read off it by key."""
    z = np.load(path, allow_pickle=False)
    if "format" in z and int(z["format"]) != FORMAT:
        raise SystemExit(
            f"REFUSING TO LOAD: {path} is checkpoint format "
            f"{int(z['format'])}, this build writes {FORMAT}.")
    return z


def refill(model, z, path="<checkpoint>"):
    """Load `z`'s parameters into an already-constructed `model`, in place.

    Shapes are checked leaf by leaf. The caller builds the architecture from
    the checkpoint's own metadata, so a mismatch here means the metadata and
    the parameters disagree -- which is a corrupt file, not a recoverable
    difference.
    """
    state = nnx.state(model, nnx.Param)
    leaves, treedef = jax.tree.flatten(state)
    if len(leaves) != int(z["n_leaves"]):
        raise SystemExit(
            f"REFUSING TO LOAD: {path} holds {int(z['n_leaves'])} parameter "
            f"arrays, this architecture wants {len(leaves)}.")
    new = []
    for i, leaf in enumerate(leaves):
        v = z[f"p{i}"]
        if v.shape != leaf.shape:
            raise SystemExit(
                f"REFUSING TO LOAD: {path} parameter {i} has shape {v.shape}, "
                f"this architecture wants {leaf.shape}.")
        new.append(jnp.asarray(v))
    nnx.update(model, jax.tree.unflatten(treedef, new))
    return model


def stem(*parts):
    """A filename that says which arm, representation and seed produced it.

    Runs differing only in a config key overwrote each other before this: the
    tile student and the WSI student write the same arm names, and a sweep over
    seeds is one file per seed or it is one file. Every part that varies goes in
    the name.
    """
    return "_".join(str(p) for p in parts if p not in (None, "", "None"))
