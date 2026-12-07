"""The teacher's history builder, against the things that must be true.

The ones that earn their place: **the column partition must be exhaustive**,
because that assertion is the only thing standing between a re-extract adding
a dialysis column and the teacher scoring 0.99 by reading the answer; and
**visit 0 must be the visit nearest the anchor**, because `LastVisit` reads
slot 0 and the recency feature is signed -- if the sort ever flips, both
quietly describe the wrong end of the history.

Plain asserts and no pytest, so `tests/run.py` picks the file up. See its
docstring: a file importing pytest is skipped, which would leave the leakage
guards below untested while looking tested.
"""

import numpy as np
import pandas as pd
from flax import nnx

from exact import exact_matmul
from spie.data import history as H
from spie.models.hazard import N_BINS
from spie.models.history_encoder import (HistoryEncoder, LastVisit,
                                         Standardiser, StaticOnly)

# The real extract's columns beyond the inputs, as measured 2026-08-10.
OTHER = ["PATIENT_ID", "site", "ENCOUNTER_DATE", "STUDY_ID", "CDM_SOURCE",
         "RACE_1", "RACE_2", "uACR_source", "EGFR_CYS", "DEATH_DATE",
         "DAYS_TO_DEATH", "DECEASED", "EGFR_STAGE_SOURCE", "CURRENT_G_CATEGORY",
         "CKD_CONFIRMED", "CONFIRMED_CKD_STAGE", "CKD_CONFIRMATION_DATE",
         "KIDNEY_FAILURE_BY_EGFR", "KIDNEY_FAILURE_OR_KRT",
         "KIDNEY_TRANSPLANT_PROCEDURE_EVENT", "KIDNEY_TRANSPLANT_STATUS",
         "KIDNEY_TRANSPLANT_REJECTION_EVENT",
         "KIDNEY_TRANSPLANT_COMPLICATION_EVENT", "DIALYSIS_TREATMENT_EVENT",
         "DIALYSIS_DEPENDENCE_STATUS", "DIALYSIS_ACCESS_EVENT",
         "DIALYSIS_COMPLICATION_EVENT", "AKI_DIAGNOSIS_EVENT",
         "AKI_BASELINE_CREATININE", "AKI_KDIGO_B",
         "Creatinine_Standard_availability", "uACR_availability"]


# ---- the column partition -------------------------------------------------

def test_every_extract_column_is_classified():
    H.classify(H.ALLOWED + H.STATIC + OTHER)   # raises if not exhaustive


def test_classify_does_not_mutate_the_module_allowlist():
    """It is called once per build; a version that appended to a global would
    make the second call in a process see a different partition."""
    before = dict(H.EXCLUDED)
    H.classify(H.ALLOWED + H.STATIC + OTHER)
    assert H.EXCLUDED == before


def test_an_unclassified_column_stops_the_build():
    """A re-extract that adds a column must fail loudly, not decide silently."""
    try:
        H.classify(H.ALLOWED + H.STATIC + OTHER + ["SOME_NEW_DIALYSIS_FLAG"])
    except SystemExit as exc:
        assert "SOME_NEW_DIALYSIS_FLAG" in str(exc)
        return
    raise AssertionError("an unclassified column must stop the build")


def test_a_missing_input_column_stops_the_build():
    cols = [c for c in H.ALLOWED + H.STATIC + OTHER if c != "uACR"]
    try:
        H.classify(cols)
    except SystemExit as exc:
        assert "uACR" in str(exc)
        return
    raise AssertionError("an input the extract no longer carries must stop it")


def test_no_endpoint_column_is_an_input():
    """The specific failure the allowlist exists to prevent."""
    banned = ("DIALYSIS", "TRANSPLANT", "KIDNEY_FAILURE", "CONFIRMED_CKD",
              "DEATH", "DECEASED", "AVAILABILITY")
    for c in H.ALLOWED:
        assert not any(b in c.upper() for b in banned), c


# ---- packing --------------------------------------------------------------

def one(code, gap, **labs):
    r = {"code": code, "gap": gap}
    r.update({c: labs.get(c, np.nan) for c in H.ALLOWED})
    return r


def long_frame(rows):
    return pd.DataFrame(rows, columns=["code", "gap"] + H.ALLOWED)


def test_visit_zero_is_the_one_nearest_the_anchor():
    lab = H.ALLOWED[0]
    long = long_frame([one(0, 300, **{lab: 1.0}), one(0, 10, **{lab: 2.0}),
                       one(0, 100, **{lab: 3.0})])
    x, m, gap, vis = H.pack(long, 1, 4)
    assert list(gap[0, :3]) == [10.0, 100.0, 300.0]
    assert x[0, 0, 0] == 2.0        # the value drawn 10 days before the anchor


def test_truncation_keeps_the_visits_nearest_the_anchor():
    lab = H.ALLOWED[0]
    long = long_frame([one(0, g, **{lab: float(g)}) for g in (5, 50, 200, 350)])
    x, m, gap, vis = H.pack(long, 1, 2)
    assert list(gap[0]) == [5.0, 50.0]
    assert vis[0].tolist() == [1.0, 1.0]


def test_padding_is_masked_and_carries_no_value():
    lab = H.ALLOWED[0]
    x, m, gap, vis = H.pack(long_frame([one(0, 7, **{lab: 9.0})]), 2, 3)
    assert vis[0].tolist() == [1.0, 0.0, 0.0]
    assert vis[1].tolist() == [0.0, 0.0, 0.0]     # a patient with no visits
    assert (x[0, 1:] == 0).all() and (m[0, 1:] == 0).all()
    assert (gap[0, 1:] == -1).all()


def test_an_absent_lab_is_masked_rather_than_zero_valued():
    """Zero and "not drawn" are different statements, and the mask is the one
    that says which. A model reading x alone sees a bicarbonate of 0."""
    a = H.ALLOWED[0]
    x, m, gap, vis = H.pack(long_frame([one(0, 3, **{a: 1.4})]), 1, 2)
    assert m[0, 0, 0] == 1.0 and abs(x[0, 0, 0] - 1.4) < 1e-6
    assert m[0, 0, 1] == 0.0 and x[0, 0, 1] == 0.0


def test_duplicate_patient_days_are_refused():
    lab = H.ALLOWED[0]
    long = long_frame([one(0, 5, **{lab: 1.0}), one(0, 5, **{lab: 2.0})])
    try:
        H.pack(long, 1, 4)
    except SystemExit as exc:
        assert "duplicate" in str(exc)
        return
    raise AssertionError("two rows for one patient-day must be refused")


# ---- what gets written ----------------------------------------------------

def test_text_columns_survive_an_npz_round_trip_without_pickle():
    """The bug a smoke test caught before the overnight sweep ran.

    `.values.astype(str)` on a pandas 3 text column stays object-backed, the
    npz writes fine, and the LOAD fails -- so the failure lands hours later, in
    the training job, not in the build that caused it.
    """
    import io
    s = pd.Series(["uf", "iu", "uf"])
    assert H.text(s).dtype.kind == "U", H.text(s).dtype
    buf = io.BytesIO()
    np.savez_compressed(buf, site=H.text(s))
    buf.seek(0)
    back = np.load(buf, allow_pickle=False)["site"]     # raises if object
    assert list(back) == ["uf", "iu", "uf"]


def test_text_handles_a_plain_object_column_too():
    s = pd.Series(["a", "b"], dtype=object)
    assert H.text(s).dtype.kind == "U"


# ---- the standardiser -----------------------------------------------------

def test_scale_is_computed_on_observed_values_only():
    """The placeholder zeros of a 20%-coverage lab must not set its centre."""
    x = np.zeros((100, 1, 1), "float32")
    m = np.zeros((100, 1, 1), "float32")
    x[:20, 0, 0] = np.linspace(100, 200, 20)
    m[:20, 0, 0] = 1.0
    s = Standardiser(x, m)
    assert 140 < s.centre[0] < 160          # the median OF THE OBSERVED values


def test_missing_stays_zero_after_standardising():
    x = np.array([[[50.0, 0.0]]], "float32")
    m = np.array([[[1.0, 0.0]]], "float32")
    z, g = Standardiser(x, m)(x, m, np.array([[30.0]], "float32"))
    assert z[0, 0, 1] == 0.0
    assert abs(g[0, 0] - 30 / 365) < 1e-6


def test_a_constant_lab_does_not_divide_by_zero():
    x = np.full((10, 1, 1), 7.0, "float32")
    z, _ = Standardiser(x, np.ones_like(x))(
        x, np.ones_like(x), np.zeros((10, 1), "float32"))
    assert np.isfinite(z).all()


# ---- the encoder ----------------------------------------------------------

def batch(n=3, v=5, k=4, s=4, seed=0):
    r = np.random.default_rng(seed)
    m = (r.random((n, v, k)) < 0.4).astype("float32")
    x = (r.normal(size=(n, v, k)) * m).astype("float32")
    vis = np.ones((n, v), "float32")
    vis[0, 3:] = 0.0
    gap = r.random((n, v)).astype("float32")
    return x, m, gap, vis, r.normal(size=(n, s)).astype("float32")


def test_every_arm_emits_the_shared_head():
    x, m, gap, vis, st = batch()
    for cls in (HistoryEncoder, LastVisit, StaticOnly):
        net = cls(n_labs=4, n_static=4, width=16, rngs=nnx.Rngs(0))
        out = np.asarray(net(x, m, gap, vis, st))
        assert out.shape == (3, N_BINS), (cls.__name__, out.shape)
        assert np.isfinite(out).all(), cls.__name__


def test_padded_visits_take_exactly_zero_attention():
    x, m, gap, vis, st = batch()
    net = HistoryEncoder(n_labs=4, n_static=4, width=16, rngs=nnx.Rngs(0))
    _, w = net.embed(x, m, gap, vis)
    assert (np.asarray(w)[0, 3:] == 0).all()


def test_a_patient_prediction_ignores_who_else_is_in_the_batch():
    """The failure test_abmil pins for tiles, in the visit axis: padding to the
    batch's longest history must not move anyone's prediction.

    Full precision because the equality is exact and TF32 is not; see
    `tests/exact.py`."""
    with exact_matmul():
        x, m, gap, vis, st = batch(n=2, v=6)
        net = HistoryEncoder(n_labs=4, n_static=4, width=16, rngs=nnx.Rngs(0))
        together = np.asarray(net(x, m, gap, vis, st))[0]
        alone = np.asarray(net(x[:1, :3], m[:1, :3], gap[:1, :3],
                               vis[:1, :3], st[:1]))[0]
        assert np.allclose(together, alone, atol=1e-5)


def test_last_visit_reads_only_the_nearest_visit():
    x, m, gap, vis, st = batch(n=1, v=4)
    net = LastVisit(n_labs=4, n_static=4, width=16, rngs=nnx.Rngs(0))
    before = np.asarray(net(x, m, gap, vis, st))
    x2 = x.copy()
    x2[0, 1:] = 99.0                    # scramble everything except visit 0
    assert np.allclose(before, np.asarray(net(x2, m, gap, vis, st)))


def test_the_static_control_ignores_the_history_entirely():
    """If it did not, it would not be a control."""
    x, m, gap, vis, st = batch(n=2, v=4)
    net = StaticOnly(n_labs=4, n_static=4, width=16, rngs=nnx.Rngs(0))
    before = np.asarray(net(x, m, gap, vis, st))
    assert np.allclose(before, np.asarray(
        net(np.full_like(x, 42.0), np.ones_like(m), gap * 7, vis, st)))


def test_a_patient_with_two_biopsies_gets_two_independent_windows():
    """The imaged cohort is one row per BIOPSY, so a patient can hold two rows
    with two anchors. `collect` used to reindex on patient_id, which raises on
    the duplicate -- and a first-match lookup would have been worse, silently
    giving both biopsies the earlier one's history."""
    import io, gzip, tempfile, os
    cohort = pd.DataFrame({
        "patient_id": ["p1", "p1", "p2"],
        "anchor_date": pd.to_datetime(["2020-01-10", "2022-01-10", "2020-01-10"]),
    })
    enc = pd.DataFrame({
        "PATIENT_ID": ["p1", "p1", "p2"],
        "ENCOUNTER_DATE": ["2020-01-05", "2022-01-05", "2020-01-05"],
    })
    for c in H.ALLOWED:
        enc[c] = np.nan
    enc[H.ALLOWED[0]] = [1.0, 2.0, 3.0]
    for c in H.STATIC + ["site"]:
        enc[c] = 0
    for c in list(H.EXCLUDED):
        if c not in enc:
            enc[c] = 0

    d = tempfile.mkdtemp()
    p = os.path.join(d, "e.csv.gz")
    enc.to_csv(p, index=False, compression="gzip")
    long = H.collect(p, cohort, window=365)
    # p1's 2020 encounter belongs to row 0 only; the 2022 one to row 1 only
    # Column access, not itertuples: this line used to index a namedtuple by
    # column name, which raises TypeError, so the assertion below had never
    # once been checked. zip over the columns also survives an ALLOWED name
    # that is not a valid Python identifier, which itertuples would rename.
    got = {(int(c), float(v)) for c, v in
           zip(long['code'], long[H.ALLOWED[0]])}
    assert got == {(0, 1.0), (1, 2.0), (2, 3.0)}, got


# ---- arm 3: embedding alignment -------------------------------------------

def test_alignment_projects_into_the_teachers_dimension():
    """The student pools to `width` and the teacher to `teacher_dim`; the two
    differ, so a projection is unavoidable and must land in the teacher's."""
    from spie.models.abmil import ABMIL_aligned
    net = ABMIL_aligned(in_dim=8, width=6, teacher_dim=11, rngs=nnx.Rngs(0))
    x = np.random.default_rng(0).normal(size=(3, 5, 8)).astype("float32")
    m = np.ones((3, 5), "float32")
    logits, proj = net.aligned(x, m)
    assert logits.shape == (3, N_BINS)
    assert proj.shape == (3, 11)


def test_the_head_reads_the_pooled_embedding_not_the_projection():
    """Alignment is a regulariser on the representation. If the prediction were
    routed through the projection, arm 3 would be a different model rather than
    the same model with an extra constraint."""
    from spie.models.abmil import ABMIL_aligned
    net = ABMIL_aligned(in_dim=8, width=6, teacher_dim=11, rngs=nnx.Rngs(0))
    x = np.random.default_rng(1).normal(size=(2, 4, 8)).astype("float32")
    m = np.ones((2, 4), "float32")
    logits_a, _ = net.aligned(x, m)
    assert np.allclose(np.asarray(logits_a), np.asarray(net(x, m)))


def test_alignment_loss_is_zero_for_identical_directions_and_scale_free():
    """Cosine, not squared error: the teacher's pooled vector has no meaningful
    scale, so matching its magnitude would chase an initialisation artefact."""
    from spie.evaluate.eval_student import align_loss
    a = np.array([[1.0, 2.0, 3.0]], "float32")
    assert abs(float(align_loss(a, a))) < 1e-5
    assert abs(float(align_loss(a, a * 7.0))) < 1e-5      # scale-free
    opp = float(align_loss(a, -a))
    assert abs(opp - 2.0) < 1e-4


# ---- the AKI cohort-definition option -------------------------------------

def test_aki_exclusion_is_pre_index_only():
    """An AKI AFTER the index date must not remove the patient. Excluding on it
    would be conditioning on the future, and 66% of events sit after an AKI
    episode -- so a rule that looked forward would delete the outcome."""
    import gzip, os, tempfile
    cohort = pd.DataFrame({
        "patient_id": ["before", "after", "never"],
        "anchor_date": pd.to_datetime(["2020-06-01"] * 3),
        "event": [1, 1, 0],
    })
    enc = pd.DataFrame({
        "PATIENT_ID": ["before", "after", "never"],
        "ENCOUNTER_DATE": ["2019-01-01", "2021-01-01", "2019-01-01"],
        H.AKI_FLAG: [1, 1, 0],
    })
    d = tempfile.mkdtemp()
    p = os.path.join(d, "e.csv.gz")
    enc.to_csv(p, index=False, compression="gzip")
    hit = H.aki_before_anchor(p, cohort)
    assert hit == {"before"}, hit


def test_aki_exclusion_reads_kdigo_not_the_diagnosis_code():
    """Measured 2026-08-10: the diagnosis code fires on ~6% of encounter rows
    and drops 70% of events, which is hospital contact rather than AKI."""
    assert H.AKI_FLAG == "AKI_KDIGO_B"
