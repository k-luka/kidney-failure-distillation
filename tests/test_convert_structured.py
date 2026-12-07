"""End-to-end check of the structured compilation on a synthetic data root.

The real extracts are 3.9 GB behind HiPerGator, so a mistake in the assembly
costs a 25-minute round trip to find. Everything here runs on a dozen rows in
under a second, and it runs with `CHUNK` forced to 3 so the streaming
accumulators are exercised across chunk boundaries -- which is the only place
a min/max-over-chunks bug can hide.
"""

import numpy as np
import pandas as pd
import pytest

from spie.config import BASE
from spie.data import convert_structured as cs
from spie.data import egfr as egfr_eq

DAY0 = pd.Timestamp("2020-01-01")
COLS = cs.NARROW + cs.COVARS


def enc(pid, day, stage=None, krt=0, egfr_fail=0, **covars):
    """One encounter row. `KIDNEY_FAILURE_OR_KRT` is kept consistent with its
    legs, which is what the converter's invariant guard demands."""
    r = dict.fromkeys(COLS, np.nan)
    r[cs.ID] = pid
    r[cs.DATE] = (DAY0 + pd.Timedelta(days=day)).date()
    r["CONFIRMED_CKD_STAGE"] = stage
    r["KIDNEY_TRANSPLANT_STATUS"] = 0
    r["DIALYSIS_DEPENDENCE_STATUS"] = krt
    r["KIDNEY_FAILURE_BY_EGFR"] = egfr_fail
    r["KIDNEY_FAILURE_OR_KRT"] = int(bool(krt) or bool(egfr_fail))
    r.update(covars)
    return r


# 1.9 mg/dL at 60 and male is CKD-EPI 2021 40.2, so the reported EGFR=40 here is
# consistent with the creatinine -- which is the state the converter asserts on,
# uf's reported column already being race-free CKD-EPI 2021.
FULL = dict(AGE_AT_MEASUREMENT=60, GENDER=1, EGFR=40, Creatinine_Standard=1.9,
            uACR=300, Albumin_Serum=4, Phosphate_Serum=3.5, Calcium_Serum=9,
            Bicarbonate_Serum=24)

UF = [
    # P1 event: G3+ at day 100, dialysis at day 400
    enc("PATIENT_A", 0, "G2"),
    enc("PATIENT_A", 100, "G3a", **FULL),
    enc("PATIENT_A", 400, "G4", krt=1),
    enc("PATIENT_A", 500, "G4", krt=1),
    # P2 censored: G3+ at day 100, never KRT, last seen day 500
    enc("PATIENT_B", 100, "G3b", **FULL),
    enc("PATIENT_B", 500, "G3b"),
    # P3 prevalent: dialysis at day 50, before the G3+ anchor at day 100
    enc("PATIENT_C", 50, "G2", krt=1),
    enc("PATIENT_C", 100, "G3a", krt=1, **FULL),
    enc("PATIENT_C", 300, "G3a", krt=1),
    # P4 never reaches G3+, so has no anchor and no refit row
    enc("PATIENT_D", 0, "G1"),
    enc("PATIENT_D", 200, "G2"),
    # P5 covariates outside the 90-day window: anchored, but not KFRE-computable
    enc("PATIENT_E", 0, None, **FULL),
    enc("PATIENT_E", 300, "G4"),
    enc("PATIENT_E", 600, "G4"),
]
IU = [
    enc("9001", 100, "G3a", **FULL),
    enc("9001", 900, "G3a"),
    enc("9002", 0, "G2"),
]


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A data root shaped like SPIE/, holding the synthetic extracts."""
    monkeypatch.setattr(cs, "CHUNK", 3)          # force chunk-boundary paths
    monkeypatch.setattr(cs, "MISSING", tmp_path / "missing.csv")
    (tmp_path / "missing.csv").write_text("site,patient_deiden_id,reason\n")

    for site, rows in (("uf", UF), ("iu", IU)):
        src = BASE.data.sources[site]
        for rel in (src.extract, src.manifest):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows)[COLS].to_csv(tmp_path / src.extract, index=False)
        # one imaged patient per site, so in_image_cohort is not vacuously false
        imaged = "PATIENT_A" if site == "uf" else "9001"
        pd.DataFrame({"patient_deiden_id": [imaged]}).to_csv(
            tmp_path / src.manifest, index=False)
    return tmp_path


def run(root, window=90):
    index, refit = cs.convert(root, root / "out", window)
    return index.set_index("patient_id"), refit.set_index("patient_id")


def test_encounter_files_partition_the_input(root):
    run(root)
    out = root / "out"
    allrows = pd.read_csv(out / "encounters_all.csv.gz")
    imaged = pd.read_csv(out / "encounters.csv.gz")
    assert len(allrows) == len(UF) + len(IU)
    assert set(allrows.site) == {"uf", "iu"}
    # the imaged file is the same rows for the imaged patients, nothing else
    assert set(imaged.PATIENT_ID.astype(str)) == {"PATIENT_A", "9001"}
    assert len(imaged) == 4 + 2
    assert list(imaged.columns) == list(allrows.columns)


def test_dates_survive_chunk_boundaries(root):
    index, _ = run(root)
    a = index.loc["PATIENT_A"]
    assert a.first_encounter == DAY0.date()
    assert a.last_encounter == (DAY0 + pd.Timedelta(days=500)).date()
    assert a.ckd_g3_date == (DAY0 + pd.Timedelta(days=100)).date()
    assert a.krt_date == (DAY0 + pd.Timedelta(days=400)).date()
    assert index.loc["PATIENT_D"].ckd_g3_date is pd.NaT or pd.isna(
        index.loc["PATIENT_D"].ckd_g3_date)
    assert index.loc["9001"].site == "iu"


def test_event_time_and_prevalence(root):
    _, refit = run(root)
    assert set(refit.index) == {"PATIENT_A", "PATIENT_B", "PATIENT_C",
                                "PATIENT_E", "9001"}          # not D, never G3+
    assert refit.loc["PATIENT_A"].event == 1
    assert refit.loc["PATIENT_A"].time_days == 300            # anchor -> KRT
    assert refit.loc["PATIENT_B"].event == 0
    assert refit.loc["PATIENT_B"].time_days == 400            # anchor -> last seen
    # KRT before the anchor is prevalent, and must not read as a 200-day event
    assert bool(refit.loc["PATIENT_C"].prevalent_krt)
    assert refit.loc["PATIENT_C"].event == 0


def test_lab_window_gates_kfre(root):
    _, refit = run(root)
    assert bool(refit.loc["PATIENT_A"].kfre8)
    assert refit.loc["PATIENT_A"].egfr == 40
    assert refit.loc["PATIENT_A"].egfr_gap_days == 0
    # E's only labs are 300 days before its anchor, so nothing is in window
    assert not bool(refit.loc["PATIENT_E"].kfre4)
    assert pd.isna(refit.loc["PATIENT_E"].egfr)


def test_widening_the_window_recovers_a_patient(root):
    _, refit = run(root, window=400)
    assert bool(refit.loc["PATIENT_E"].kfre8)
    assert refit.loc["PATIENT_E"].egfr_gap_days == 300


def test_imaged_flags_are_present_not_filtered(root):
    index, refit = run(root)
    assert bool(index.loc["PATIENT_A"].in_image_cohort)
    assert not bool(index.loc["PATIENT_B"].in_image_cohort)
    # the imaged patients are kept in the refit table, to be filtered at sample time
    assert "PATIENT_A" in refit.index
    assert bool(refit.loc["PATIENT_A"].in_image_cohort)


def test_egfr_takes_the_fresher_of_the_two_columns(root, tmp_path):
    """EGFR_EPI is primary at iu and legacy EGFR at uf, so `egfr` is whichever
    sits closer to the anchor -- and only values at or before it are eligible,
    because a covariate measured after the index is not a baseline."""
    rows = [
        # F: EPI at gap 20 beats legacy EGFR at gap 50
        enc("PATIENT_F", 50, None, EGFR=10, AGE_AT_MEASUREMENT=60, GENDER=1),
        enc("PATIENT_F", 80, None, EGFR_EPI=99),
        enc("PATIENT_F", 100, "G3a"),
        enc("PATIENT_F", 150, "G3a", EGFR_EPI=1),      # after the anchor: ignored
        # H: the other way round, legacy EGFR is the fresher one
        enc("PATIENT_H", 50, None, EGFR_EPI=99),
        enc("PATIENT_H", 80, None, EGFR=10, AGE_AT_MEASUREMENT=60, GENDER=1),
        enc("PATIENT_H", 100, "G3a"),
    ]
    src = BASE.data.sources.uf
    pd.DataFrame(UF + rows)[COLS].to_csv(tmp_path / src.extract, index=False)
    _, refit = run(tmp_path)
    assert refit.loc["PATIENT_F"].egfr == 99
    assert refit.loc["PATIENT_F"].egfr_gap_days == 20
    assert refit.loc["PATIENT_H"].egfr == 10
    assert refit.loc["PATIENT_H"].egfr_gap_days == 20


def test_derived_egfr_is_computed_and_flagged_separately(root, tmp_path):
    """`egfr_ckdepi2021` comes from creatinine, so it can exist where neither
    reported column does -- which is the coverage the derivation buys."""
    rows = [
        # J: a creatinine at the anchor and no reported eGFR anywhere
        enc("PATIENT_J", 100, "G3a", AGE_AT_MEASUREMENT=60, GENDER=1,
            Creatinine_Standard=1.9, uACR=300),
        enc("PATIENT_J", 500, "G3a"),
    ]
    src = BASE.data.sources.uf
    pd.DataFrame(UF + rows)[COLS].to_csv(tmp_path / src.extract, index=False)
    _, refit = run(tmp_path)

    want = float(egfr_eq.ckd_epi_2021(np.array(1.9), np.array(60), np.array(True)))
    a = refit.loc["PATIENT_A"]
    assert a[egfr_eq.DERIVED] == pytest.approx(want, abs=1e-9)
    assert a[f"{egfr_eq.DERIVED}_gap_days"] == 0
    assert bool(a.kfre4) and bool(a.kfre4_ckdepi2021)

    j = refit.loc["PATIENT_J"]
    assert pd.isna(j.egfr) and not bool(j.kfre4)        # no reported column
    assert j[egfr_eq.DERIVED] == pytest.approx(want, abs=1e-9)
    assert bool(j.kfre4_ckdepi2021)                     # but computable anyway

    # E's creatinine is 300 days before its anchor, so neither eGFR is in window
    e = refit.loc["PATIENT_E"]
    assert pd.isna(e[egfr_eq.DERIVED]) and not bool(e.kfre4_ckdepi2021)


def test_derived_egfr_contradicting_uf_refuses_to_write(root, tmp_path):
    """A flipped sex coding or a creatinine in the wrong unit yields a plausible
    column and a silently wrong risk. uf's reported EGFR is the check on it."""
    rows = [enc(f"PATIENT_K{i}", 100, "G3a", **{**FULL, "Creatinine_Standard": 0.6})
            for i in range(20)]
    pd.DataFrame(UF + rows)[COLS].to_csv(
        tmp_path / BASE.data.sources.uf.extract, index=False)
    with pytest.raises(SystemExit, match="derived eGFR"):
        run(tmp_path)


def test_broken_endpoint_invariant_refuses_to_write(root, tmp_path):
    bad = enc("PATIENT_G", 10, "G3a")
    bad["KIDNEY_FAILURE_OR_KRT"] = 1          # composite true, every leg false
    pd.DataFrame(UF + [bad])[COLS].to_csv(
        tmp_path / BASE.data.sources.uf.extract, index=False)
    with pytest.raises(SystemExit, match="is not"):
        run(tmp_path)


def test_undeclared_missing_patient_refuses_to_write(root, tmp_path):
    pd.DataFrame({"patient_deiden_id": ["PATIENT_A", "PATIENT_GHOST"]}).to_csv(
        tmp_path / BASE.data.sources.uf.manifest, index=False)
    with pytest.raises(SystemExit, match="PATIENT_GHOST"):
        run(tmp_path)


def test_colliding_ids_across_sites_refuse_to_write(root, tmp_path):
    # give iu a patient id that uf already uses
    collide = [enc("PATIENT_A", 10, "G3a")] + IU
    pd.DataFrame(collide)[COLS].to_csv(
        tmp_path / BASE.data.sources.iu.extract, index=False)
    with pytest.raises(SystemExit, match="both sites"):
        run(tmp_path)
