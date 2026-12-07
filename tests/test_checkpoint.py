"""Saved weights, against the one thing that must be true of them.

**A reloaded model must give the identical prediction.** Everything the
checkpoint format buys -- redrawing a figure without a GPU, scoring an arm on
new rows months later, comparing two runs -- rests on that and on nothing else.
A reload that is merely close is a reload that has silently lost a layer, and
the number it produces looks like a result.

The second thing tested is the refusal. A checkpoint whose parameters do not
match the architecture asked for must raise rather than load what fits, because
what fits is confident nonsense: the student would train happily against a
corrupted teacher and every number downstream would be wrong with no symptom.

No pytest and no fixtures, so `tests/run.py` runs this file on the cluster --
which is the machine where a checkpoint actually gets written, and therefore
the machine where these assertions are worth the most.
"""

import tempfile
from pathlib import Path

import jax
import numpy as np
from flax import nnx

from spie.models import checkpoint as ckpt
from spie.models.abmil import ABMIL_hazard


def a_model(in_dim=8, width=4, seed=0):
    return ABMIL_hazard(in_dim, width, nnx.Rngs(seed), dropout=0.0)


def a_bag(n=6, dim=8, seed=1):
    x = np.random.default_rng(seed).normal(size=(1, n, dim)).astype(np.float32)
    return x, np.ones((1, n), np.float32)


def tmp(name):
    return Path(tempfile.mkdtemp()) / name


def raises(exc, fn, needle):
    """`fn` must raise `exc` with `needle` in its message."""
    try:
        fn()
    except exc as e:
        assert needle in str(e), f"raised {exc.__name__} but said: {e}"
        return
    raise AssertionError(f"expected {exc.__name__} carrying {needle!r}")


# ---- the round trip -------------------------------------------------------

def test_a_reloaded_model_predicts_identically():
    m = a_model()
    x, mask = a_bag()
    before = np.asarray(m(x, mask, deterministic=True))

    path = tmp("m.npz")
    ckpt.save_model(path, m, centre=np.zeros(8, np.float32),
                    scale=np.ones(8, np.float32), width=np.int32(4))
    # a DIFFERENT seed, so a refill that silently did nothing would be caught
    reloaded = ckpt.refill(a_model(seed=99), ckpt.open_checkpoint(path))
    after = np.asarray(reloaded(x, mask, deterministic=True))

    assert np.array_equal(before, after)


def test_an_unfilled_model_of_another_seed_differs():
    """The control for the test above: it must be capable of failing."""
    x, mask = a_bag()
    assert not np.array_equal(
        np.asarray(a_model(seed=0)(x, mask, deterministic=True)),
        np.asarray(a_model(seed=99)(x, mask, deterministic=True)))


def test_the_standardiser_comes_back_with_the_weights():
    centre = np.arange(8, dtype=np.float32)
    scale = np.full(8, 2.0, np.float32)
    path = tmp("m.npz")
    ckpt.save_model(path, a_model(), centre=centre, scale=scale)
    z = ckpt.open_checkpoint(path)
    assert np.array_equal(z["centre"], centre)
    assert np.array_equal(z["scale"], scale)


def test_a_checkpoint_written_before_this_format_existed_still_loads():
    """`eval_teacher.save` wrote `n_leaves` and `p0..pN` and no `format` key.

    Teacher checkpoints on the mount predate this file, and the student loads
    one to build its target. Refusing them would mean refitting the teacher to
    train a student, which is the retrain this format exists to avoid.
    """
    m = a_model()
    x, mask = a_bag()
    before = np.asarray(m(x, mask, deterministic=True))
    leaves = jax.tree.leaves(nnx.state(m, nnx.Param))
    path = tmp("old.npz")
    np.savez_compressed(path, n_leaves=np.int32(len(leaves)),
                        **{f"p{i}": np.asarray(v) for i, v in enumerate(leaves)})
    after = np.asarray(ckpt.refill(a_model(seed=99), ckpt.open_checkpoint(path))(
        x, mask, deterministic=True))
    assert np.array_equal(before, after)


# ---- the refusals ---------------------------------------------------------

def test_refuses_a_checkpoint_of_the_wrong_width():
    path = tmp("m.npz")
    ckpt.save_model(path, a_model(width=4), centre=np.zeros(8, np.float32),
                    scale=np.ones(8, np.float32))
    z = ckpt.open_checkpoint(path)
    raises(SystemExit, lambda: ckpt.refill(a_model(width=16), z),
           "REFUSING TO LOAD")


def test_refuses_a_checkpoint_of_the_wrong_input_dimension():
    path = tmp("m.npz")
    ckpt.save_model(path, a_model(in_dim=8), centre=np.zeros(8, np.float32),
                    scale=np.ones(8, np.float32))
    z = ckpt.open_checkpoint(path)
    raises(SystemExit, lambda: ckpt.refill(a_model(in_dim=32), z),
           "REFUSING TO LOAD")


def test_refuses_to_write_weights_with_no_standardiser():
    """Weights nobody can correctly apply are worse than no weights: the
    failure is silent and reads as the model being weak on the new cohort."""
    raises(ValueError, lambda: ckpt.save_model(tmp("m.npz"), a_model()),
           "REFUSING TO WRITE")


def test_naming_the_procedure_is_an_acceptable_standardiser():
    """eval_mlp's case -- statistics re-derived exactly by an identical call."""
    path = tmp("m.npz")
    ckpt.save_model(path, a_model(), standardiser="dataloader.load")
    assert str(ckpt.open_checkpoint(path)["standardiser"]) == "dataloader.load"


def test_refuses_a_checkpoint_from_a_future_format():
    path = tmp("m.npz")
    ckpt.save_arrays(path, [np.zeros(3)], standardiser="inline")
    z = dict(np.load(path))
    z["format"] = np.int32(ckpt.FORMAT + 1)
    future = path.parent / "future.npz"
    np.savez_compressed(future, **z)
    raises(SystemExit, lambda: ckpt.open_checkpoint(future), "REFUSING TO LOAD")


# ---- what the arms actually write ----------------------------------------

def test_a_deep_headed_student_reloads_as_one():
    """`load_student` rebuilds the architecture from the metadata and refills it
    BY POSITION, so a checkpoint whose head depth is not recorded is a
    checkpoint nobody can reload. A depth-2 file has two more parameter arrays
    than a depth-1 one, so today the mismatch is loud -- `refill` refuses on the
    leaf count. It is recorded anyway, because "loud today" is a property of
    two architectures that happen to differ in size, and the failure the next
    one gives is silently loading the wrong layers.
    """
    from spie.evaluate.eval_student import load_student

    m = ABMIL_hazard(8, 4, nnx.Rngs(0), dropout=0.0, head_depth=2)
    x, mask = a_bag()
    before = np.asarray(m(x, mask, deterministic=True))
    path = tmp("deep.npz")
    ckpt.save_model(path, m, centre=np.zeros(8, np.float32),
                    scale=np.ones(8, np.float32), arm="student_distil",
                    representation="tiles", aligned=np.bool_(False),
                    tile_dim=np.int32(8), width=np.int32(4),
                    head_depth=np.int32(2), dropout=np.float32(0.0),
                    max_tiles=np.int32(16), alpha=np.float32(0.3),
                    beta=np.float32(0.0), seed=np.int32(0), teacher="none")
    back, meta = load_student(path)
    assert int(meta["head_depth"]) == 2
    assert np.array_equal(before,
                          np.asarray(back(x, mask, deterministic=True)))


def test_a_checkpoint_with_no_head_depth_loads_as_the_shallow_head():
    """Every student written before 2026-08-13 -- the twenty on disk behind the
    paper's tissue rows -- has no `head_depth` key, and all of them are depth 1
    because the key arrived in the same commit as the option. The default is
    safe for that reason and not as a convenience."""
    from spie.evaluate.eval_student import load_student

    m = ABMIL_hazard(8, 4, nnx.Rngs(0), dropout=0.0)
    x, mask = a_bag()
    before = np.asarray(m(x, mask, deterministic=True))
    path = tmp("old_student.npz")
    ckpt.save_model(path, m, centre=np.zeros(8, np.float32),
                    scale=np.ones(8, np.float32), arm="student_distil",
                    representation="tiles", aligned=np.bool_(False),
                    tile_dim=np.int32(8), width=np.int32(4),
                    dropout=np.float32(0.0), max_tiles=np.int32(16),
                    alpha=np.float32(0.3), beta=np.float32(0.0),
                    seed=np.int32(0), teacher="none")
    back, meta = load_student(path)
    assert int(meta["head_depth"]) == 1
    assert np.array_equal(before,
                          np.asarray(back(x, mask, deterministic=True)))


def test_arm_names_keep_runs_apart():
    """Three arms x three seeds x two representations share one directory."""
    assert (ckpt.stem("student_distil", "tiles", "seed202")
            != ckpt.stem("student_distil", "wsi", "seed202"))
    assert ckpt.stem("image", "abmil", "seed42") == "image_abmil_seed42"
    assert ckpt.stem("mlp", "clinical", None, "hazard") == "mlp_clinical_hazard"
