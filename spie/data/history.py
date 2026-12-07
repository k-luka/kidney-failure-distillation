"""The teacher's input: a patient's lab history in the window before the anchor.

Step 4.5 trains a history encoder on the ~119,000 NON-imaged patients and then
distils what it knows into a model that sees only a biopsy. This module builds
the encoder's side of that: one variable-length sequence of clinic days per
patient, each day carrying whatever labs were drawn and a mask saying which.

Why a sequence and not the eight numbers a KFRE takes. Measured on the
365-day build (2026-08-10): the median teacher patient has 6 clinic days in the
year before their anchor and the 90th percentile has 24, so there is a
trajectory to encode rather than a single snapshot. And uACR -- the covariate
that does most of KFRE's work -- exists for only 21.6% of them in that year.
A model with no complete-case requirement is the whole reason the teacher can
be trained on 119,171 patients when the KFRE refit gets 16,706.

    build-history                       # 365-day window, the default
    build-history --window 1095         # adds history for the 63% who have it

WHAT IS DELIBERATELY NOT AN INPUT
================================

`ALLOWED` below is an allowlist, and `EXCLUDED` names every other column with
the reason it is out. The two together are asserted to cover the extract
exactly, so a column added by a future re-extract fails this build instead of
silently becoming a feature or silently disappearing. That assertion is the
point of the pair; without it a denylist rots the first time the extract grows.

Three groups are excluded for three different reasons, and only the first is
about tidiness:

    endpoint        DIALYSIS_*, KIDNEY_TRANSPLANT_*, KIDNEY_FAILURE_*,
                    CONFIRMED_CKD_STAGE, CKD_CONFIRMATION_DATE and the rest of
                    the staging columns. These do not predict the outcome, they
                    ARE the outcome -- `convert_structured` derives both the
                    anchor and the KRT endpoint from them. A model given them
                    scores near 1.0 and has learned nothing.
    future          DEATH_DATE, DAYS_TO_DEATH. Death is a CENSOR here
                    (Harrison, 2026-08-09), never a covariate, and the date is
                    in any case information from after the prediction is made.
    constant        the *_availability flags, which are per-row present/absent
                    markers that are non-null on 100% of rows. The masks this
                    module builds carry the same fact, per lab, in a form the
                    model can use.

The two leakage rules this file is responsible for:

    1. the teacher never sees an imaged patient -- `in_image_cohort` rows are
       dropped here, where the data is built, rather than at training time. A
       rule enforced at the source cannot be forgotten by a later caller.
    2. the history window ends at or before the anchor -- only gaps in
       [0, window) are kept, so nothing after the index date can enter.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from spie.config import BASE, LABELS, data_root
from spie.data.convert_structured import DATE, ID

# ---------------------------------------------------------------- the columns

# Ordered, because the order is the feature axis of every array written here
# and a reordering would silently invalidate a trained checkpoint.
ALLOWED = [
    "Creatinine_Standard", "EGFR_CKDEPI2021", "EGFR", "EGFR_EPI",
    "uACR", "Albumin_Urine", "Creatinine_Urine",
    "Albumin_Serum", "Phosphate_Serum", "Calcium_Serum", "Bicarbonate_Serum",
    "Hemoglobin", "ALT", "AST", "ALK", "INR", "Troponin",
    "HBA1C", "Cholesterol", "HDL", "LDL", "Triglycerides",
    "Systolic_BP", "Diastolic_BP", "Weight", "Height",
]

# Present on every encounter row, but read off KFRE_refit instead -- see
# `statics`. Listed here so `check_columns` sees a complete partition of the
# extract rather than flagging them as unclassified.
STATIC = ["AGE_AT_MEASUREMENT", "GENDER"]

EXCLUDED = {
    "PATIENT_ID": "identifier", "STUDY_ID": "identifier",
    "ENCOUNTER_DATE": "the time axis, carried as a gap instead",
    "site": "static, added separately", "CDM_SOURCE": "provenance, not clinical",
    "RACE_1": "race is not a teacher input; the 2021 eGFR equation this "
              "project uses is race-free and adding it back here would "
              "reintroduce by the side door what egfr.py removed",
    "RACE_2": "see RACE_1",
    "uACR_source": "provenance of a value already carried",
    "EGFR_CYS": "0.5% coverage -- fewer than 800 values in the whole cohort",
    "DEATH_DATE": "future / censor", "DAYS_TO_DEATH": "future / censor",
    "DECEASED": "future / censor",
    "EGFR_STAGE_SOURCE": "staging provenance -- endpoint-adjacent",
    "CURRENT_G_CATEGORY": "staging -- endpoint-adjacent",
    "CKD_CONFIRMED": "staging -- endpoint-adjacent",
    "CONFIRMED_CKD_STAGE": "DEFINES the anchor",
    "CKD_CONFIRMATION_DATE": "DEFINES the anchor",
    "KIDNEY_FAILURE_BY_EGFR": "endpoint",
    "KIDNEY_FAILURE_OR_KRT": "endpoint",
    "KIDNEY_TRANSPLANT_PROCEDURE_EVENT": "endpoint",
    "KIDNEY_TRANSPLANT_STATUS": "endpoint",
    "KIDNEY_TRANSPLANT_REJECTION_EVENT": "endpoint",
    "KIDNEY_TRANSPLANT_COMPLICATION_EVENT": "endpoint",
    "DIALYSIS_TREATMENT_EVENT": "endpoint",
    "DIALYSIS_DEPENDENCE_STATUS": "endpoint",
    "DIALYSIS_ACCESS_EVENT": "endpoint",
    "DIALYSIS_COMPLICATION_EVENT": "endpoint",
    "AKI_DIAGNOSIS_EVENT": "AKI flags are derived over a window that is not "
                           "provably look-back only; revisit deliberately",
    "AKI_BASELINE_CREATININE": "see AKI_DIAGNOSIS_EVENT",
    "AKI_KDIGO_B": "see AKI_DIAGNOSIS_EVENT",
}


def check_columns(cols, excluded=None):
    """Every extract column is either an input, a static, or excluded by name.

    This is the assertion the allowlist exists for. A re-extract that adds a
    column stops the build here, which is the only moment anyone will look at
    whether the new column is a predictor or a leak.
    """
    known = set(ALLOWED) | set(STATIC) | set(EXCLUDED if excluded is None
                                             else excluded)
    seen = set(cols)
    unknown = sorted(seen - known)
    missing = sorted((set(ALLOWED) | set(STATIC)) - seen)
    if unknown or missing:
        raise SystemExit(
            "REFUSING TO BUILD: the extract and this module disagree about "
            "which columns exist.\n"
            + (f"  not classified (add to ALLOWED or EXCLUDED, having decided "
               f"which): {unknown}\n" if unknown else "")
            + (f"  wanted but absent from the extract: {missing}\n" if missing else "")
            + "  *_availability flags are excluded by rule, not by name.")


def classify(cols):
    """Split the extract's columns, treating *_availability as excluded by rule.

    There are 27 of them and they are all the same kind of thing, so they are
    handled by suffix rather than listed one by one -- but the suffix rule is
    applied HERE and nowhere else, so `check_columns` still sees a complete
    partition.
    """
    full = dict(EXCLUDED)
    full.update({c: "per-row availability flag"
                 for c in cols if c.endswith("_availability")})
    check_columns(cols, full)
    return full


# ---------------------------------------------------------------- the cohort


def text(values):
    """A real numpy unicode array, whatever pandas version produced `values`.

    `.values.astype(str)` is the obvious spelling and it is wrong: under
    pandas 3 a text column's `.values` is an ExtensionArray, whose `.astype`
    returns another object-backed array. Object arrays cannot be read out of an
    npz without `allow_pickle=True`, so the file writes cleanly and fails at
    load -- which is how this was found, in a smoke test rather than overnight.
    """
    return np.asarray(values, dtype=str)


def teacher_cohort(refit_path):
    """The non-imaged G3+ patients, with their anchor and their KRT endpoint.

    The same three exclusions `eval_kfre.load_refit` applies -- prevalent KRT,
    the imaged cohort, negative follow-up -- for the same reasons, plus a
    parseable anchor date. Leakage rule 1 is the `in_image_cohort` line.
    """
    d = pd.read_csv(refit_path, dtype={"patient_id": str}, low_memory=False)
    n0 = len(d)
    d = d[~d["prevalent_krt"].astype(bool)]
    n1 = len(d)
    d = d[~d["in_image_cohort"].astype(bool)]
    n2 = len(d)
    d = d[d["time_days"] >= 0]
    d["anchor_date"] = pd.to_datetime(d["anchor_date"], errors="coerce")
    d = d[d["anchor_date"].notna()].reset_index(drop=True)
    print(f"\n{refit_path}")
    print(f"  {n0:>8,}  rows in the table")
    print(f"  {n1:>8,}  minus prevalent KRT")
    print(f"  {n2:>8,}  minus the imaged cohort (leakage rule 1)")
    print(f"  {len(d):>8,}  minus negative follow-up and unparseable anchors")
    if d.empty:
        raise SystemExit("REJECTED: no rows left to train the teacher on.")
    return d


# ---------------------------------------------------------------- the scan


def collect(enc_path, cohort, window, chunk=250_000):
    """One pass over encounters_all, keeping look-back rows for cohort patients.

    Returns a long frame of (code, gap, <labs>). Reduced inside the loop rather
    than after it: the file is 19.8M rows and only the cohort's ~3.4M are ever
    wanted, so the filter has to happen before anything is accumulated.

    **Joined, not reindexed, because a patient may hold more than one row.**
    The teacher cohort is one row per patient, but the IMAGED cohort is one row
    per BIOPSY -- and a patient biopsied twice has two rows with two different
    anchors. `Series.reindex` raises outright on the duplicated label, which is
    how this was caught; a lookup that silently took the first match would have
    been worse, quietly giving both biopsies the earlier one's history.
    """
    codes = pd.DataFrame({
        "pid": cohort["patient_id"].astype(str).values,
        "code": np.arange(len(cohort), dtype="int32"),
        "anchor": cohort["anchor_date"].values.astype("datetime64[D]").astype("int64"),
    })
    dup = len(codes) - codes["pid"].nunique()
    if dup:
        print(f"  {dup} patients hold more than one row; their encounters are "
              f"matched to EACH row's own anchor")

    cols = list(pd.read_csv(enc_path, nrows=0).columns)
    classify(cols)

    keep_cols = [ID, DATE] + ALLOWED
    parts, rows_seen, rows_kept = [], 0, 0
    for ch in pd.read_csv(enc_path, chunksize=chunk, usecols=keep_cols,
                          dtype={ID: str}, low_memory=False):
        rows_seen += len(ch)
        t = pd.to_datetime(ch[DATE], errors="coerce").values.astype("datetime64[D]")
        ok = ~np.isnat(t)
        if not ok.any():
            continue
        sub = ch.iloc[np.flatnonzero(ok)].copy()
        sub["pid"] = sub[ID].astype(str)
        sub["day"] = t[ok].astype("int64")
        # the merge duplicates an encounter row once per biopsy of that
        # patient, which is exactly right: each biopsy gets its own window
        j = sub.merge(codes, on="pid", how="inner")
        if not len(j):
            continue
        gap = (j["anchor"] - j["day"]).to_numpy()
        # LEAKAGE RULE 2: look-back only. gap >= 0 is the anchor day or before.
        m = (gap >= 0) & (gap < window)
        if not m.any():
            continue
        out = j.iloc[np.flatnonzero(m)][ALLOWED].apply(
            pd.to_numeric, errors="coerce")
        out.insert(0, "gap", gap[m])
        out.insert(0, "code", j["code"].to_numpy()[m])
        parts.append(out.astype({"code": "int32", "gap": "int32"}))
        rows_kept += int(m.sum())

    print(f"\n  {rows_seen:>10,}  encounter rows read")
    print(f"  {rows_kept:>10,}  inside [0, {window}) days before an anchor")
    if not parts:
        raise SystemExit("REJECTED: no encounters fell in the window.")
    return pd.concat(parts, ignore_index=True)


def pack(long, n_patients, max_visits):
    """Long rows -> (values, mask, gap, visit_mask), each padded to max_visits.

    One row per patient-day is asserted rather than assumed: the extract is
    built that way today, and a future one that is not would otherwise have its
    duplicate days silently occupy visit slots.

    When a patient has more than `max_visits` days the MOST RECENT are kept.
    The tail of a long history is the part least likely to describe the patient
    at the anchor, and the count that gets truncated is reported.
    """
    dup = long.duplicated(["code", "gap"]).sum()
    if dup:
        raise SystemExit(
            f"REFUSING TO BUILD: {dup:,} duplicate (patient, day) rows. This "
            f"module packs one visit per day; collapse them in "
            f"convert_structured, where the aggregation rule can be stated, "
            f"rather than letting them take separate visit slots here.")

    long = long.sort_values(["code", "gap"], kind="stable")
    rank = long.groupby("code", sort=False).cumcount()
    n_visits = long.groupby("code", sort=False).size()
    truncated = int((n_visits > max_visits).sum())
    if truncated:
        print(f"  {truncated:>10,}  patients have more than {max_visits} visits; "
              f"the {max_visits} nearest the anchor are kept "
              f"(max seen {int(n_visits.max()):,})")

    long, rank = long[rank < max_visits], rank[rank < max_visits]
    K = len(ALLOWED)
    x = np.zeros((n_patients, max_visits, K), "float32")
    m = np.zeros((n_patients, max_visits, K), "float32")
    gap = np.full((n_patients, max_visits), -1.0, "float32")
    vis = np.zeros((n_patients, max_visits), "float32")

    i, j = long["code"].values, rank.values
    v = long[ALLOWED].values.astype("float32")
    present = np.isfinite(v)
    x[i, j] = np.where(present, v, 0.0)
    m[i, j] = present
    gap[i, j] = long["gap"].values
    vis[i, j] = 1.0
    return x, m, gap, vis


def statics(cohort):
    """Age, sex and site at the anchor, as a small dense block.

    Read off KFRE_refit rather than off the encounters, because that is where
    `convert_structured` already resolved them to the anchor -- and two places
    resolving the same value is two places to disagree.
    """
    age = pd.to_numeric(cohort["age"], errors="coerce")
    sex = pd.to_numeric(cohort["sex"], errors="coerce")
    codes = set(sex.dropna().unique())
    if not codes <= {0.0, 1.0}:
        raise SystemExit(
            f"REFUSING TO BUILD: sex is coded {sorted(codes)}, expected 0/1. "
            f"eval_kfre.check_sex_coding is the full check, including the "
            f"creatinine sanity test; this one only catches a re-coding.")
    site = (cohort["site"].astype(str) == "uf").astype(float)
    names = ["age", "sex", "site_uf", "age_missing"]
    block = np.stack([age.fillna(age.median()).values, sex.fillna(0.5).values,
                      site.values, age.isna().astype(float).values], axis=1)
    return block.astype("float32"), names


# ---------------------------------------------------------------- the build


AKI_FLAG = "AKI_KDIGO_B"


def aki_before_anchor(enc_path, cohort, chunk=250_000):
    """Patient ids with a KDIGO-B AKI on or before their own anchor.

    A SEPARATE pass from `collect`, because this question is not bounded by the
    covariate window: an AKI two years before the index date still makes the
    staging suspect, and `collect` only reads [0, window).

    `AKI_KDIGO_B` is in `EXCLUDED` and stays there -- reading a column to
    DEFINE the cohort is a different act from feeding it to the model as a
    feature, and only the second one risks the leak that put it on that list.

    KDIGO-B specifically, not the diagnosis code. Measured 2026-08-10: the code
    fires on ~6% of encounter rows and drops 70% of events, which is a proxy
    for hospital contact rather than for acute kidney injury.
    """
    codes = pd.DataFrame({
        "pid": cohort["patient_id"].astype(str).values,
        "anchor": cohort["anchor_date"].values.astype("datetime64[D]").astype("int64"),
    }).drop_duplicates("pid")
    hit = set()
    for ch in pd.read_csv(enc_path, chunksize=chunk, usecols=[ID, DATE, AKI_FLAG],
                          dtype={ID: str}, low_memory=False):
        pos = (pd.to_numeric(ch[AKI_FLAG], errors="coerce").fillna(0) > 0).to_numpy()
        if not pos.any():
            continue
        sub = ch.iloc[np.flatnonzero(pos)].copy()
        sub["pid"] = sub[ID].astype(str)
        t = pd.to_datetime(sub[DATE], errors="coerce").values.astype("datetime64[D]")
        sub = sub[~np.isnat(t)]
        sub["day"] = t[~np.isnat(t)].astype("int64")
        j = sub.merge(codes, on="pid", how="inner")
        hit.update(j.loc[j["day"] <= j["anchor"], "pid"].tolist())
    return hit


def drop_aki(cohort, enc_path, label):
    """Apply the pre-index AKI exclusion and say what it cost."""
    hit = aki_before_anchor(enc_path, cohort)
    keep = ~cohort["patient_id"].astype(str).isin(hit)
    ev = cohort["event"].astype(bool)
    print(f"\n  AKI exclusion ({label}): KDIGO-B on or before the anchor")
    print(f"  {len(cohort):>8,} -> {int(keep.sum()):>8,} rows "
          f"({(~keep).sum():,} dropped, {(~keep).mean():.1%})")
    print(f"  {int(ev.sum()):>8,} -> {int((ev & keep).sum()):>8,} events "
          f"({int((ev & ~keep).sum()):,} dropped, "
          f"{int((ev & ~keep).sum())/max(int(ev.sum()),1):.1%})")
    return cohort[keep].reset_index(drop=True)


def imaged_cohort(refit_path, labels_path):
    """The IMAGED patients, anchored at the BIOPSY -- the application set.

    The teacher must never train on these (leakage rule 1, enforced in
    `teacher_cohort`), but 4.5's whole point is applying it to them: the
    student's regression target is the teacher's risk for exactly these
    patients. So this is an inference-only build and it is deliberately a
    separate function, because the two must never be confused.

    **The index date is the biopsy, not the G3 anchor.** That is leakage rule 2
    for this cohort. Anchoring at the G3 date would let the window include labs
    drawn between G3 and the biopsy -- and for a patient biopsied years after
    they first hit G3, the teacher's "history" would end long before the tissue
    was taken. Worse in the other direction: nothing here may postdate the
    biopsy, or the student is handed a target computed partly from the future.

    One row per BIOPSY, matching `labels.csv` and the 2026-08-09 decision that
    a patient biopsied twice contributes two rows with their own index dates.
    """
    lab = pd.read_csv(labels_path, dtype={"patient_id": str}, low_memory=False)
    lab["biopsy_date"] = pd.to_datetime(lab["biopsy_date"], errors="coerce")
    lab = lab[lab["biopsy_date"].notna()]

    d = pd.read_csv(refit_path, dtype={"patient_id": str}, low_memory=False)
    d = d[d["in_image_cohort"].astype(bool)]
    keep = ["patient_id", "site", "age", "sex", "kfre4", "kfre8"]
    joined = lab.merge(d[keep], on="patient_id", how="left", suffixes=("", "_r"))
    # labels.csv carries its own age/sex/kfre flags at the biopsy; prefer those
    # and fall back to the refit table only where labels has none.
    for c in ("age", "sex", "kfre4"):
        if f"{c}_r" in joined:
            joined[c] = joined[c].fillna(joined[f"{c}_r"])
    if "site" not in joined or joined["site"].isna().any():
        joined["site"] = joined["site"].fillna(
            joined["cohort"].astype(str).str.lower())
    joined["site"] = joined["site"].astype(str).str.lower()
    joined["anchor_date"] = joined["biopsy_date"]
    if "kfre8" not in joined:
        joined["kfre8"] = False
    joined["kfre8"] = joined["kfre8"].fillna(False)

    print(f"\n{labels_path}")
    print(f"  {len(lab):>8,}  biopsy rows with a parseable date")
    print(f"  {len(joined):>8,}  after joining the refit table")
    print(f"  {joined['patient_id'].nunique():>8,}  distinct patients")
    print(f"  indexed at the BIOPSY date, not the G3 anchor")
    return joined.reset_index(drop=True)


def build(window, max_visits, out_path, build_key="365", imaged=False,
          exclude_aki=False):
    builds = BASE.data.structured_builds.current
    src = data_root() / builds[str(build_key)]
    enc = src / "encounters_all.csv.gz"
    if imaged:
        cohort = imaged_cohort(src / "KFRE_refit.csv", LABELS)
    else:
        cohort = teacher_cohort(src / "KFRE_refit.csv")
    if exclude_aki:
        cohort = drop_aki(cohort, enc, "imaged" if imaged else "teacher")
    long = collect(enc, cohort, window)
    x, m, gap, vis = pack(long, len(cohort), max_visits)
    st, st_names = statics(cohort)

    have = vis.sum(1)
    print(f"\n  visits per patient: median {np.median(have):,.0f}, "
          f"p90 {np.quantile(have, .9):,.0f}, none for {int((have == 0).sum()):,}")
    print(f"  lab coverage across all kept visits:")
    for k, name in enumerate(ALLOWED):
        pat = (m[:, :, k].sum(1) > 0).mean()
        print(f"    {name:<24}{pat:>7.1%} of patients{m[:, :, k].sum():>12,.0f} values")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra = {}
    if imaged:
        # bkey is the row identity for the imaged cohort (one row per biopsy),
        # and `split` is the FROZEN imaged split -- leakage rule 3. Both travel
        # with the tensors so the student never has to re-derive either.
        extra["bkey"] = text(cohort["bkey"])
        extra["image_split"] = text(cohort["split"])
    np.savez_compressed(
        out_path,
        patient_id=text(cohort["patient_id"]),
        site=text(cohort["site"]),
        **extra,
        time_days=cohort["time_days"].values.astype("float32"),
        event=cohort["event"].values.astype("int8"),
        kfre4=cohort["kfre4"].values.astype(bool),
        kfre8=cohort["kfre8"].values.astype(bool),
        x=x, m=m, gap=gap, visit_mask=vis,
        static=st, static_names=np.array(st_names),
        labs=np.array(ALLOWED), window=np.int32(window),
        max_visits=np.int32(max_visits), build=np.asarray(str(build_key), dtype=str),
        imaged=np.bool_(imaged), excluded_aki=np.bool_(exclude_aki))
    print(f"\n  wrote {out_path}  ({out_path.stat().st_size / 1e6:.0f} MB)")
    print(f"  {len(cohort):,} patients x {max_visits} visits x {len(ALLOWED)} labs")
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window", type=int, default=365,
                    help="days of look-back history (default 365)")
    ap.add_argument("--max-visits", type=int, default=32,
                    help="visit slots per patient; the nearest to the anchor "
                         "are kept (default 32, the measured p90 at 365 d is 24)")
    ap.add_argument("--build", default="365",
                    help="which structured build to read (base_config key)")
    ap.add_argument("--imaged", action="store_true",
                    help="build the IMAGED cohort instead, anchored at the "
                         "biopsy date. Inference only -- the teacher must "
                         "never train on these rows.")
    ap.add_argument("--exclude-aki", action="store_true",
                    help="drop rows with a KDIGO-B AKI on or before the index "
                         "date. A cohort-definition sensitivity analysis, not "
                         "the default.")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    tag = "imaged_" if a.imaged else ""
    if a.exclude_aki:
        tag += "noaki_"
    out = a.out or (data_root() / "compiled" /
                    f"history_{tag}{a.window}d_v{a.max_visits}.npz")
    build(a.window, a.max_visits, Path(out), a.build, a.imaged,
          a.exclude_aki)


if __name__ == "__main__":
    main()
