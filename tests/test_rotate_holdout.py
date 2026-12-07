"""The held-out rotation over the biopsies no KFRE-4 can score.

Every failure mode here is silent. A rotation that misses a patient, scores one
twice, or lets a fold's patient stay in development produces a table that looks
exactly like a correct one -- the counts are plausible, every stage exits zero,
and the only symptom is a number that is better than it earned. So these check
the properties the pooled estimate rests on rather than that the module runs.

The env-var test at the bottom is the one that matters most. `$SPIE_LABELS`
reaching `spie.config` but not the modules that actually load rows would mean
each fold FITTING on the paper's split and being SCORED on the rotated one --
the models would have trained on the biopsies they were about to be scored on,
and the appendix would report a spectacular result. It runs in a subprocess
because the constant resolves at import.
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from spie.config import COHORT_LABELS, ROOT
from spie.data import rotate_holdout as R


def frame(n_computable=40, n_rotating=25, seed=0):
    """A labels-shaped frame: two sites, some computable patients, some not.

    One patient deliberately holds two biopsies, one computable and one not --
    the case the real cohort has exactly one of, and the case `all` versus `any`
    in `rotating_patients` turns on.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_computable):
        rows.append(dict(bkey=f"C{i}@d", patient_id=f"C{i}",
                         cohort="UF" if i % 2 else "IU",
                         biopsy_date="2020-01-01",
                         time_days=float(rng.integers(60, 2000)),
                         event=bool(rng.integers(0, 2)),
                         split="development", kfre4=True))
    for i in range(n_rotating):
        rows.append(dict(bkey=f"N{i}@d", patient_id=f"N{i}",
                         cohort="UF" if i % 2 else "IU",
                         biopsy_date="2020-01-01",
                         time_days=float(rng.integers(60, 2000)),
                         event=bool(rng.integers(0, 2)),
                         split="development", kfre4=False))
    # the mixed patient: a second, COMPUTABLE biopsy for N0
    rows.append(dict(bkey="N0@d2", patient_id="N0", cohort="IU",
                     biopsy_date="2021-06-01", time_days=900.0, event=False,
                     split="development", kfre4=True))
    d = pd.DataFrame(rows)
    # a held-out set that stands in for the paper's 76
    d.loc[d.patient_id.isin({f"C{i}" for i in range(12)}), "split"] = "validation"
    return d


def test_the_five_folds_cover_every_rotating_biopsy_exactly_once():
    d = frame()
    want = set(d.loc[d.patient_id.isin(set(R.rotating_patients(d))), "bkey"])
    seen = []
    for j in range(R.FOLDS):
        out = R.rotate(d, j)
        held = out.patient_id.isin(set(R.rotating_patients(d)))
        seen.append(set(out.loc[(out.split == "validation") & held, "bkey"]))
    union = set().union(*seen)
    assert union == want, (
        f"{len(union)} biopsies scored of {len(want)} the rotation covers. A "
        f"pooled estimate over a subset is not the number the appendix claims.")
    for i, a in enumerate(seen):
        for b in seen[i + 1:]:
            assert not (a & b), f"{len(a & b)} biopsies scored by two folds"


def test_a_patient_with_any_computable_biopsy_is_not_rotated():
    """`~any` and not `~all`. The defect this catches costs a run its GPU time.

    N0 holds one computable biopsy and one not. Under `~all` they would join a
    fold, putting TWO of one patient's biopsies in validation -- and
    `eval_student.write_figure_inputs` refuses to write a per-patient prediction
    file in that case, after the fits. It is also the wrong population: a patient
    with a computable KFRE-4 on any biopsy is one the KFRE can reach.
    """
    r = set(R.rotating_patients(frame()))
    assert "N0" not in r
    assert "C0" not in r
    assert "N1" in r


def test_no_fold_puts_two_biopsies_of_one_patient_in_validation():
    """The exact precondition `write_figure_inputs` enforces, checked up front.

    It raises after every seed has been fitted, so a fold violating this costs
    the whole fold rather than the second it takes to check here.
    """
    d = frame()
    for j in range(R.FOLDS):
        val = R.rotate(d, j).pipe(lambda f: f[f.split == "validation"])
        counts = val.patient_id.value_counts()
        assert counts.max() == 1, (
            f"fold {j}: patient {counts.idxmax()} has {counts.max()} biopsies "
            f"in validation; eval_student will refuse to write predictions.")


def test_the_papers_held_out_set_never_enters_development():
    """The defect: rewriting `split` wholesale instead of only adding to it.

    The paper's validation rows start as validation and must stay there in every
    fold, or a fold's model trains on the set Tables 1-3 are scored on and the
    appendix is no longer independent of them.
    """
    d = frame()
    was_val = set(d.loc[d.split == "validation", "bkey"])
    for j in range(R.FOLDS):
        out = R.rotate(d, j)
        still = set(out.loc[out.split == "validation", "bkey"])
        assert was_val <= still, (
            f"fold {j} moved {len(was_val - still)} of the paper's held-out "
            f"biopsies into development")


def test_the_folds_are_balanced_in_size_and_across_sites():
    """The defect: restarting the round-robin at 0 inside each stratum.

    That deals every stratum's first patient into fold 0, which on the real
    strata makes fold 0 half again the size of fold 4. Sizes stay even only
    because the deal carries one running offset across strata.
    """
    d = frame(n_rotating=60)
    f = R.assign_folds(d)
    sizes = f.value_counts().sort_index().to_numpy()
    assert sizes.max() - sizes.min() <= 1, f"fold sizes {sizes.tolist()}"
    sites = d.drop_duplicates("patient_id").set_index("patient_id").cohort
    per = pd.crosstab(f.index.map(sites), f.to_numpy())
    assert (per.max(axis=1) - per.min(axis=1) <= 1).all(), (
        f"a site is concentrated in one fold:\n{per}")


def test_nothing_but_the_split_column_moves():
    d = frame()
    out = R.rotate(d, 0)
    other = [c for c in d.columns if c != "split"]
    assert out[other].equals(d[other])
    assert not out["split"].equals(d["split"])


def test_a_fold_outside_the_range_is_refused():
    d = frame()
    for bad in (-1, R.FOLDS, R.FOLDS + 3):
        try:
            R.rotate(d, bad)
        except SystemExit:
            continue
        raise AssertionError(f"fold {bad} was accepted")


def test_the_real_cohort_rotates_into_the_counts_the_appendix_reports():
    """Against data/labels.csv, so the numbers in the work log are checked here.

    Skipped rather than failed when the cohort file is absent: this file has to
    run on a tree staged without data/.
    """
    if not COHORT_LABELS.exists():
        print("    (no data/labels.csv here; skipping the real-cohort check)")
        return
    d = pd.read_csv(COHORT_LABELS, dtype={"patient_id": str, "bkey": str})
    assert int((~d.kfre4.to_numpy(bool)).sum()) == 140
    rot = set(R.rotating_patients(d))
    assert len(rot) == 139, len(rot)
    pooled, events = set(), 0
    for j in range(R.FOLDS):
        out = R.rotate(d, j)
        held = (out.split == "validation") & out.patient_id.isin(rot)
        pooled |= set(out.loc[held, "bkey"])
        events += int(out.loc[held, "event"].sum())
        dev = int((out.split == "development").sum())
        assert dev in (192, 193), (
            f"fold {j} develops on {dev} biopsies; the design is 192, or 193 "
            f"for the fold that is one patient short of 28")
    assert len(pooled) == 139, len(pooled)
    assert events == 37, events


def test_the_labels_path_env_var_reaches_the_modules_that_load_rows():
    """$SPIE_LABELS must move the split every stage fits and scores on.

    Reaching `spie.config` and not `spie.data.dataloader` would mean each fold
    fitting on one split and being scored on another -- models trained on the
    biopsies they are then scored on, and an appendix result that is entirely an
    artefact. A subprocess because the constant resolves at import.
    """
    fake = ROOT / ".scratch" / "envcheck_labels.csv"
    fake.parent.mkdir(parents=True, exist_ok=True)
    fake.write_text("bkey,patient_id,split\n")
    code = (
        "import spie.config as C, spie.data.dataloader as D, spie.data.bags as B;"
        "import spie.evaluate.eval_kfre as K;"
        "print(C.LABELS);print(D.LABELS);print(B.LABELS);print(K.LABELS)"
    )
    env = dict(os.environ, SPIE_LABELS=str(fake))
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    seen = [Path(p) for p in r.stdout.split()]
    assert seen and all(p == fake for p in seen), (
        f"$SPIE_LABELS did not reach every module: {seen}")

    # and with it unset, every one of them is the committed cohort file
    env.pop("SPIE_LABELS")
    r = subprocess.run([sys.executable, "-c", code], env=env,
                       capture_output=True, text=True, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-2000:]
    seen = [Path(p) for p in r.stdout.split()]
    assert seen and all(p == COHORT_LABELS for p in seen), seen
    fake.unlink()


def test_the_gate_reads_the_committed_cohort_inside_a_fold():
    """`tests/run.py` runs INSIDE each fold and inherits its $SPIE_LABELS.

    The tests that read the cohort are written about the published split, so a
    fold's file makes them assert facts about the wrong set of patients. One
    fails loudly on it -- every held-out row carries an eGFR at 76 and eleven do
    not at 104 -- and that is the good case. The bad one is a test that names
    the paper's held-out set, derives it from `split == validation`, and passes
    against a fold's.

    Run through `run.py` itself and not by inspecting its source, because what
    is being checked is that the pop happens BEFORE a test module imports
    `spie.config`, which a grep for the line cannot tell.
    """
    probe = ROOT / ".scratch" / "test_gate_labels_probe.py"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(
        "from spie.config import LABELS, COHORT_LABELS\n"
        "def test_labels_is_the_committed_cohort():\n"
        "    assert LABELS == COHORT_LABELS, LABELS\n"
    )
    try:
        env = dict(os.environ, SPIE_LABELS=str(ROOT / "data" / "nonexistent.csv"))
        r = subprocess.run(
            [sys.executable, str(ROOT / "tests" / "run.py"), str(probe)],
            env=env, capture_output=True, text=True, cwd=str(ROOT))
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
        assert "1 passed, 0 failed" in r.stdout, r.stdout[-2000:]
    finally:
        probe.unlink()
