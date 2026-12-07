"""The EHR extracts, compiled into tables a run can select cohorts out of.

`structured/{uf,iu}_data_extracted.csv` are two hospital-wide OMOP dumps: 7.0M
and 12.2M encounter rows over 92,519 and 130,471 patients, written by a script
in another repo, in two ID namespaces, never read together. This unions them
under a `site` column and writes, to `compiled/structured/`:

  encounters_all.csv.gz  every row of both extracts, 19.2M x 76.
  encounters.csv.gz      the same rows for imaged patients only -- 0.5% of the
                         above, and what anything joining to a slide wants.
  patients.csv           one row per patient, all 223k, both sites: span, the
                         CKD G3+ anchor, the KRT and eGFR-failure dates, and
                         `in_image_cohort` / `image_split`.
  KFRE_refit.csv         the patients a KFRE can be refit on: anchored at first
                         confirmed CKD G3+, endpoint KRT only, covariates as of
                         the anchor. Both sites, `site` column, nothing dropped
                         for being imaged -- the flags are there to filter on.

There is no `patients_all.csv`. A 355-row subset of a 223k-row table with the
same columns is a file that can disagree with its parent; the flag column
answers the same question. `encounters` is the exception because there the
subset is 0.5% of 19.2M rows, and that size difference is the point.

## Three choices are made here, and only three

**The anchor.** KFRE is defined over CKD G3-G5, and a non-imaged patient has no
biopsy to index on, so `KFRE_refit` anchors at the first encounter carrying a
`CONFIRMED_CKD_STAGE` of G3a or worse. That is a different index from
`build_cohort.py`, which anchors on the biopsy. Coefficients fit here and
applied there cross an index definition; that is a real and stated caveat, not
a bug.

**The endpoint.** `KIDNEY_FAILURE_OR_KRT` is `KIDNEY_FAILURE_BY_EGFR |
KIDNEY_TRANSPLANT_STATUS | DIALYSIS_DEPENDENCE_STATUS` -- verified below on
every row rather than read off the extraction report. `KFRE_refit` drops the
eGFR leg and keeps dialysis and transplant. eGFR is a KFRE predictor, so an
endpoint partly defined by eGFR crossing a threshold is partly predicting
itself; dialysis-or-transplant is also what the published KFRE was fit against.

**The eGFR.** A third eGFR column, `egfr_ckdepi2021`, is derived here from
creatinine, age and sex, because the two reported columns are not the same
quantity at the two sites -- see `spie/data/egfr.py` for the measurement. It is
carried *beside* the reported `egfr`, never over it, so which one an arm fits on
stays a sample-time choice.

The anchor agrees with it, which this comment used to deny. It said
`CONFIRMED_CKD_STAGE` is derived by the extractor from the reported columns, so
that the G3+ cohort was selected on a quantity the primary covariate no longer
is. That was true before the 2026-08-08 re-extract and is not true now:
`build_uf_data.py` stages on `EGFR_CKDEPI2021` (`... AS staging_egfr`), and in
both delivered extracts `EGFR_STAGE_SOURCE` reads `EGFR_CKDEPI2021` on every
row that carries a stage. So the G3a+ anchor is on the race-free CKD-EPI 2021
equation, and the paper may say so.

Everything else -- which site, whether to hold the imaged patients out, what
lab window is acceptable, which eGFR to fit on -- is a column, so it is chosen
at sample time.
"""

import argparse
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from spie.config import BASE, LABELS, ROOT, data_root
from spie.data import egfr as egfr_eq

CFG = BASE.cohort
SITES = ("uf", "iu")
ID, DATE = "PATIENT_ID", "ENCOUNTER_DATE"

# stages at or past which KFRE is defined. CONFIRMED_CKD_STAGE is monotonic,
# so the first row carrying one of these is the first date the patient is
# confirmed G3+ and never stops being.
G3 = ("G3a", "G3b", "G4", "G5")

# the endpoint legs, checked against the composite on every row (see verify)
KRT = ("KIDNEY_TRANSPLANT_STATUS", "DIALYSIS_DEPENDENCE_STATUS")
EGFR_FAIL = "KIDNEY_FAILURE_BY_EGFR"
COMPOSITE = "KIDNEY_FAILURE_OR_KRT"

FLAGS = KRT + (EGFR_FAIL, COMPOSITE)
NARROW = [ID, DATE, "CONFIRMED_CKD_STAGE", *FLAGS]
COVARS = ["AGE_AT_MEASUREMENT", "GENDER", "EGFR", "EGFR_EPI", "Creatinine_Standard",
          "uACR", "Albumin_Serum", "Phosphate_Serum", "Calcium_Serum",
          "Bicarbonate_Serum"]

# uf's reported EGFR is race-free CKD-EPI 2021 to within rounding (see egfr.py),
# so the derived column reproducing it is what says the port is right. Past this
# the sex coding or the creatinine units are wrong, and both are silent failures.
UF_DERIVED_RMSE_MAX = 5.0

MISSING = ROOT / "data" / "structured_missing_patients.csv"
CHUNK = 500_000


class Abort(SystemExit):
    def __init__(self, msg):
        super().__init__(f"REFUSING TO WRITE: {msg}")


def bools(frame, cols):
    """The flag columns as booleans. They arrive as 0/1 floats with nulls."""
    return {c: pd.to_numeric(frame[c], errors="coerce").fillna(0) > 0 for c in cols}


def extract_path(root, site):
    p = root / BASE.data.sources[site].extract
    if not p.exists():
        raise Abort(f"no {site} extract at {p}")
    return p


def imaged(root):
    """site -> {patient_id}, every patient an embedding manifest names.

    Not `labels.csv`: that is 182 uf patients chosen by one arm's filters and
    carrying the frozen split. Compiling against it would bake that arm's
    cohort into data three other arms read.
    """
    out = {}
    for site in SITES:
        man = pd.read_csv(root / BASE.data.sources[site].manifest,
                          usecols=["patient_deiden_id"], dtype=str)
        out[site] = set(man["patient_deiden_id"].dropna())
    return out


def declared_missing():
    """site -> {patient_id}, imaged but absent from the EHR extract."""
    if not MISSING.exists():
        raise Abort(f"no {MISSING.name}. An empty file is fine; a missing one "
                    f"cannot be told apart from nobody having checked.")
    d = pd.read_csv(MISSING, dtype=str)
    return {s: set(g["patient_deiden_id"]) for s, g in d.groupby("site")}


# ---------------------------------------------------------------- pass one


def scan(path, site):
    """Per-patient dates, from a narrow read of the whole extract.

    Everything here is an idempotent min/max over rows, so chunk order does not
    matter and nothing needs the extract sorted -- which it is not guaranteed
    to be.
    """
    first, last, anchor, krt, egfr, comp = {}, {}, {}, {}, {}, {}
    n_enc, rows, agree = {}, 0, 0

    def keep(store, series, how):
        for k, v in series.items():
            cur = store.get(k)
            store[k] = v if cur is None else how(cur, v)

    for ch in pd.read_csv(path, chunksize=CHUNK, low_memory=False, usecols=NARROW):
        rows += len(ch)
        pid = ch[ID].astype(str)
        d = pd.to_datetime(ch[DATE], errors="coerce")
        ok = d.notna()

        b = bools(ch, FLAGS)
        # the assumption the endpoint choice rests on, re-checked every rebuild.
        # `==` binds tighter than `|`, so the reconstruction needs its own parens
        recon = b[KRT[0]] | b[KRT[1]] | b[EGFR_FAIL]
        agree += int((recon == b[COMPOSITE]).sum())

        for k, v in pid.value_counts().items():
            n_enc[k] = n_enc.get(k, 0) + int(v)
        keep(first, d[ok].groupby(pid[ok]).min(), min)
        keep(last, d[ok].groupby(pid[ok]).max(), max)

        st = ch["CONFIRMED_CKD_STAGE"].astype(str).str.strip()
        for store, mask in ((anchor, st.isin(G3) & ok),
                            (krt, (b[KRT[0]] | b[KRT[1]]) & ok),
                            (egfr, b[EGFR_FAIL] & ok),
                            (comp, b[COMPOSITE] & ok)):
            if mask.any():
                keep(store, d[mask].groupby(pid[mask]).min(), min)

    if agree != rows:
        raise Abort(
            f"{site}: {COMPOSITE} is not {' | '.join((*KRT, EGFR_FAIL))} on "
            f"{rows - agree:,} of {rows:,} rows. KFRE_refit's endpoint is "
            f"'the composite minus its eGFR leg', and that sentence only means "
            f"something while this holds. Re-derive the legs before rebuilding.")

    out = pd.DataFrame({
        "patient_id": list(n_enc),
        "site": site,
        "n_encounters": [n_enc[p] for p in n_enc],
        "first_encounter": [first.get(p) for p in n_enc],
        "last_encounter": [last.get(p) for p in n_enc],
        "ckd_g3_date": [anchor.get(p) for p in n_enc],
        "krt_date": [krt.get(p) for p in n_enc],
        "egfr_failure_date": [egfr.get(p) for p in n_enc],
        "any_failure_date": [comp.get(p) for p in n_enc],
    })
    for c in [c for c in out.columns if c.endswith(("_date", "_encounter"))]:
        out[c] = pd.to_datetime(out[c])
    print(f"  {site}: {rows:>10,} rows  {len(out):>7,} patients  "
          f"{out.ckd_g3_date.notna().sum():>7,} ever G3+  "
          f"{out.krt_date.notna().sum():>6,} KRT")
    return out


# ---------------------------------------------------------------- pass two


class Covariates:
    """Last non-null value on or before each patient's anchor, within a window.

    Accumulated as (patient, smallest non-negative gap) so chunk order is
    irrelevant. This is the same rule `build_cohort.py` applies with
    `ffill().iloc[-1]` on a sorted frame, expressed so it survives streaming.
    """

    def __init__(self, anchors, window):
        self.anchor, self.window, self.best = anchors, window, {}

    def add(self, pid, d, frame):
        a = pid.map(self.anchor)
        gap = (a - d).dt.days
        m = gap.between(0, self.window)
        if not m.any():
            return
        sub, g, p = frame.loc[m], gap[m], pid[m]
        for c in COVARS:
            v = pd.to_numeric(sub[c], errors="coerce")
            ok = v.notna()
            if not ok.any():
                continue
            cur = (pd.DataFrame({"gap": g[ok].values, c: v[ok].values},
                                index=p[ok].values)
                   .sort_values("gap").groupby(level=0).first())
            prev = self.best.get(c)
            self.best[c] = cur if prev is None else (
                pd.concat([prev, cur]).sort_values("gap").groupby(level=0).first())

    def frame(self):
        parts = [v.rename(columns={"gap": f"{c}__gap"})[[c, f"{c}__gap"]]
                 for c, v in self.best.items()]
        out = pd.concat(parts, axis=1) if parts else pd.DataFrame()
        # a covariate no patient ever carries would otherwise vanish, and the
        # KFRE-8 completeness flag would quietly be computed over fewer columns
        for c in COVARS:
            for name in (c, f"{c}__gap"):
                if name not in out.columns:
                    out[name] = np.nan
        out.index.name = "patient_id"
        return out


def write_encounters(root, index, window, gz_all, gz_img):
    """One full read of both extracts: writes both encounter files and, on the
    way past, collects the covariates `KFRE_refit` needs at each anchor."""
    imaged_ids = set(index.loc[index.in_image_cohort, "patient_id"])
    anchors = index.set_index("patient_id")["ckd_g3_date"].dropna()
    cov = Covariates(anchors, window)
    # one flag per file: a first chunk holding no imaged patient would
    # otherwise leave encounters.csv.gz with no header row at all
    head_all, head_img = True, True
    n_all = n_img = 0

    for site in SITES:
        for ch in pd.read_csv(extract_path(root, site), chunksize=CHUNK,
                              low_memory=False):
            ch[ID] = ch[ID].astype(str)
            ch.insert(0, "site", site)
            pid, d = ch[ID], pd.to_datetime(ch[DATE], errors="coerce")

            ch.to_csv(gz_all, index=False, header=head_all)
            head_all = False
            m = pid.isin(imaged_ids)
            if m.any():
                ch[m].to_csv(gz_img, index=False, header=head_img)
                head_img = False
                n_img += int(m.sum())
            n_all += len(ch)
            cov.add(pid, d, ch)

    print(f"  encounters_all  {n_all:>10,} rows")
    print(f"  encounters      {n_img:>10,} rows  ({n_img / n_all * 100:.2f}% of it)")
    return cov.frame()


# ---------------------------------------------------------------- assembly


def refit_table(index, cov, window):
    """One row per patient with a G3+ anchor, KRT endpoint, covariates at anchor."""
    d = index[index.ckd_g3_date.notna()].set_index("patient_id").join(cov)
    a, k = d.ckd_g3_date, d.krt_date

    d["prevalent_krt"] = k.notna() & (k <= a)
    d["event"] = (k.notna() & (k > a)).astype(int)
    d["time_days"] = np.where(d.event.astype(bool), (k - a).dt.days,
                              (d.last_encounter - a).dt.days)

    d["age"] = d.pop("AGE_AT_MEASUREMENT")
    d["sex"] = d.pop("GENDER")
    # EGFR_EPI is primary at iu and EGFR at uf; take the fresher of the two
    epi, leg = d.pop("EGFR_EPI"), d.pop("EGFR")
    ge, gl = d.pop("EGFR_EPI__gap"), d.pop("EGFR__gap")
    use_epi = epi.notna() & (gl.isna() | (ge <= gl))
    d["egfr"] = epi.where(use_epi, leg)
    d["egfr_gap_days"] = ge.where(use_epi, gl)
    # the same quantity at both sites, from creatinine rather than from whichever
    # concept the lab happened to report. Carried beside the reported value, not
    # over it: the anchor was selected with the reported columns, so a cohort
    # whose membership moved silently under a covariate change would be
    # unauditable. `age` here is the age at the nearest-gap measurement rather
    # than at the creatinine draw; inside a 90-day window that is under a
    # quarter-year and the equation's age term is 0.9938**years.
    d[egfr_eq.DERIVED] = egfr_eq.derive(d["Creatinine_Standard"], d["age"], d["sex"])
    d[f"{egfr_eq.DERIVED}_gap_days"] = d.pop("Creatinine_Standard__gap")
    d["uacr"] = d.pop("uACR")
    d["uacr_gap_days"] = d.pop("uACR__gap")
    # the remaining `<lab>__gap` columns fall away with the projection below

    # both eGFR columns get a completeness flag, because which one an arm fits on
    # is a sample-time choice and the two select different patients
    for tag, col in (("", "egfr"), ("_ckdepi2021", egfr_eq.DERIVED)):
        for n, spec in (("kfre4", CFG.kfre4), ("kfre8", CFG.kfre8)):
            want = [col if c == "egfr" else c for c in spec]
            d[f"{n}{tag}"] = d[want].notna().all(axis=1)
    d = d.rename(columns={"ckd_g3_date": "anchor_date"})
    d["anchor_date"] = d["anchor_date"].dt.date

    # the window travels in the file. Two windows produce two tables with the
    # same columns and different row counts, and the only other thing that says
    # which is which is the directory name -- which is exactly the fact that
    # goes missing when a number is copied into a results table weeks later.
    d["lab_window_days"] = window

    cols = (["site", "anchor_date", "time_days", "event", "prevalent_krt",
             "lab_window_days",
             "kfre4", "kfre8", "kfre4_ckdepi2021", "kfre8_ckdepi2021"]
            + list(CFG.kfre8)
            + [egfr_eq.DERIVED, "Creatinine_Standard",
               "egfr_gap_days", f"{egfr_eq.DERIVED}_gap_days", "uacr_gap_days",
               "in_image_cohort", "image_split"])
    d = d[cols].reset_index()
    # negative follow-up is a date inconsistency, not a censoring case
    return d[d.time_days.fillna(-1) >= 0].sort_values(["site", "patient_id"])


def check_derived_egfr(refit):
    """The derived column must reproduce uf's reported one, or the port is wrong.

    A flipped sex coding, creatinine in umol/L, or an age in months all produce a
    plausible-looking column and a silently wrong risk. uf's reported `EGFR` is
    already race-free CKD-EPI 2021, so agreement there is a real check rather
    than a tautology. iu is expected to disagree -- that dispersion is the reason
    the derived column exists -- so it is reported and not asserted on.
    """
    print("\nDERIVED eGFR  (reported egfr - egfr_ckdepi2021, at the anchor)")
    worst = None
    for site, g in refit.groupby("site"):
        both = g[g.egfr.notna() & g[egfr_eq.DERIVED].notna()]
        cover = g[egfr_eq.DERIVED].notna().mean() * 100
        if both.empty:
            print(f"  {site:<6} no patient carries both columns")
            continue
        diff = both.egfr - both[egfr_eq.DERIVED]
        rmse = float(np.sqrt((diff**2).mean()))
        print(f"  {site:<6}{len(both):>8,} both  mean {diff.mean():>+7.2f}  "
              f"RMSE {rmse:>6.2f}   derived on {cover:.1f}% of anchors "
              f"({g.egfr.notna().mean() * 100:.1f}% reported)")
        if site == "uf":
            worst = rmse
    if worst is not None and worst > UF_DERIVED_RMSE_MAX:
        raise Abort(
            f"derived eGFR is {worst:.2f} RMSE from uf's reported EGFR, past the "
            f"{UF_DERIVED_RMSE_MAX} bound. uf's EGFR is already race-free CKD-EPI "
            f"2021, so this is the port being wrong -- check that GENDER 1 is "
            f"male, that Creatinine_Standard is mg/dL, and that "
            f"AGE_AT_MEASUREMENT is years.")


def reconcile(index, want, declared):
    """Every imaged patient is in the extract, or is declared to be absent."""
    for site in SITES:
        found = set(index.loc[index.site == site, "patient_id"])
        absent = want[site] - found
        undeclared = sorted(absent - declared.get(site, set()))
        if undeclared:
            raise Abort(
                f"{len(undeclared)} {site} patients are imaged but have no row "
                f"in the extract, and are not in {MISSING.name}:\n  "
                + "\n  ".join(undeclared[:10])
                + f"\n\nAn imaged patient with no EHR is a fact about the "
                  f"extract, not a rounding error. Declare it with a reason.")
        phantom = sorted(declared.get(site, set()) & found)
        if phantom:
            raise Abort(f"{len(phantom)} {site} patients are declared missing "
                        f"but are in the extract: {phantom[:5]}. A re-extract "
                        f"fixed these -- drop them from {MISSING.name}.")


def report(index, refit):
    print("\nPATIENTS")
    for site, g in index.groupby("site"):
        print(f"  {site}  {len(g):>7,} total  {int(g.in_image_cohort.sum()):>4} imaged  "
              f"{g.ckd_g3_date.notna().sum():>7,} G3+  "
              f"{g.krt_date.notna().sum():>6,} KRT  "
              f"{g.egfr_failure_date.notna().sum():>6,} eGFR-failure")

    # the two KFRE-n pairs are the same completeness rule over the reported and
    # the derived eGFR. They differ only in who has an eGFR at all, and that
    # difference is what decides how large each arm gets to be.
    print("\nKFRE_refit")
    print(f"  {'':6}{'n':>8}{'events':>8}{'prevalent':>11}{'KFRE-4':>9}"
          f"{'KFRE-8':>9}{'K4-2021':>9}{'K8-2021':>9}{'imaged':>8}"
          f"{'median FU':>11}")
    for site, g in list(refit.groupby("site")) + [("both", refit)]:
        inc = g[~g.prevalent_krt]
        print(f"  {site:<6}{len(g):>8,}{int(g.event.sum()):>8,}"
              f"{int(g.prevalent_krt.sum()):>11,}{int(g.kfre4.sum()):>9,}"
              f"{int(g.kfre8.sum()):>9,}{int(g.kfre4_ckdepi2021.sum()):>9,}"
              f"{int(g.kfre8_ckdepi2021.sum()):>9,}"
              f"{int(g.in_image_cohort.sum()):>8}"
              f"{np.median(inc.time_days):>10.0f}d")

    v = refit[refit.image_split == "validation"]
    print(f"\n  {len(v)} of the frozen validation patients are in this table. They are "
          f"kept, not\n  dropped -- `image_split` is the column to exclude them "
          f"on. Refitting without\n  that filter and then scoring the imaged "
          f"validation set is leakage.")


def convert(root, out, window):
    want, declared = imaged(root), declared_missing()

    print("scanning extracts (pass 1 of 2: dates and endpoints)")
    index = pd.concat([scan(extract_path(root, s), s) for s in SITES],
                      ignore_index=True)

    dupes = index.patient_id[index.patient_id.duplicated()].unique()
    if len(dupes):
        raise Abort(
            f"{len(dupes)} PATIENT_IDs appear at both sites, e.g. "
            f"{list(dupes[:5])}. uf ids are `PATIENT_n` and iu ids are numeric, "
            f"so they have never collided -- but a union keyed on a colliding "
            f"id silently merges two people's encounters and every count still "
            f"looks right. Namespace the id before rebuilding.")

    reconcile(index, want, declared)
    all_imaged = set().union(*want.values())
    index["in_image_cohort"] = index.patient_id.isin(all_imaged)
    lab = pd.read_csv(LABELS, dtype={"patient_id": str})
    # labels.csv is one row per BIOPSY now, so patient_id repeats for a patient
    # biopsied twice and `set_index` would hand `.map` a duplicated index.
    #
    # Collapsing to the first biopsy is right rather than merely convenient:
    # this table is the structured, per-patient side of the study, where a
    # patient has ONE record and ONE failure. Per-biopsy rows exist for the
    # image models, which key on biopsy. `assign_split` guarantees all of a
    # patient's biopsies carry the same split, so which one is taken cannot
    # change the answer -- but take the first, so it is deterministic.
    one = (lab.sort_values(["patient_id", "biopsy_date"])
              .drop_duplicates("patient_id", keep="first"))
    index["image_split"] = index.patient_id.map(
        one.set_index("patient_id")["split"]).fillna("")

    out.mkdir(parents=True, exist_ok=True)
    print("\nwriting encounters (pass 2 of 2: full rows, covariates at anchor)")
    with gzip.open(out / "encounters_all.csv.gz", "wt", newline="") as fa, \
         gzip.open(out / "encounters.csv.gz", "wt", newline="") as fi:
        cov = write_encounters(root, index, window, fa, fi)

    refit = refit_table(index, cov, window)
    check_derived_egfr(refit)
    for c in ("first_encounter", "last_encounter", "ckd_g3_date", "krt_date",
              "egfr_failure_date", "any_failure_date"):
        index[c] = index[c].dt.date
    index.sort_values(["site", "patient_id"]).to_csv(out / "patients.csv", index=False)
    refit.to_csv(out / "KFRE_refit.csv", index=False)

    report(index, refit)
    print(f"\n  patients.csv     {len(index):>8,} rows x {index.shape[1]}")
    print(f"  KFRE_refit.csv   {len(refit):>8,} rows x {refit.shape[1]}"
          f"   (lab window {window} d)")
    print(f"  written to       {out}")
    return index, refit


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--lab-window", type=int, default=CFG.lab_window_days,
                    help="days before the anchor a covariate may come from")
    a = ap.parse_args(argv)
    root = a.data_root or data_root()
    if not root.exists():
        raise Abort(f"no data root at {root}")
    # the default output directory is named for the window, so the primary
    # (365 d) and the sensitivity run (90 d) cannot overwrite each other and a
    # path always says which one it holds
    out = a.out or root / f"{BASE.data.structured_records}_{a.lab_window}d"
    convert(root, out, a.lab_window)


if __name__ == "__main__":
    sys.exit(main())
