import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from spie.config import BASE, LABELS, YEAR, data_root

CFG = BASE.cohort
# The endpoint is the two KRT legs OR'd, not the composite. See the config.
ENDPOINT_LEGS = list(CFG.endpoint_legs)
LABS = list(CFG.labs)
KFRE4 = list(CFG.kfre4)

DATA = data_root()
SITES = ("uf", "iu")


def site_paths(site: str) -> tuple[Path, Path]:
    """That site's extract and embedding manifest.

    Both used to be read from BASE.data.extract / BASE.data.manifest, which are
    the UF ones -- which is why labels.csv was UF-only and why IU had no split
    to assign. The per-site block already existed in the config and the
    structured converter already used it; only this file did not.
    """
    src = BASE.data.sources[site]
    return DATA / src.extract, DATA / src.manifest


def build(lab_window: int, site: str) -> tuple[pd.DataFrame, list[tuple[str, int, int]]]:
    extract_path, manifest_path = site_paths(site)
    # Patient ids are read as TEXT at both sites, deliberately. uf's look like
    # PATIENT_0001 and iu's like 9000000000000003, so pandas infers str for one
    # and int64 for the other -- and a two-site frame then cannot be sorted or
    # joined on the column at all. convert_structured already reads them as str
    # for the same reason.
    man = pd.read_csv(manifest_path, parse_dates=["biopsy_date"],
                      dtype={"patient_deiden_id": str})
    ex = pd.read_csv(extract_path, parse_dates=["ENCOUNTER_DATE"],
                     dtype={"PATIENT_ID": str},
                     usecols=["PATIENT_ID", "ENCOUNTER_DATE", "AGE_AT_MEASUREMENT",
                              "GENDER"] + ENDPOINT_LEGS + LABS)

    # THE FIRST ROW COUNTS PATIENTS AND EVERY ROW AFTER IT COUNTS BIOPSIES.
    # The manifest row is `nunique(patient_deiden_id)`; from `biopsies` onward
    # the count is `nunique(bkey)`, because bkey is the unit every exclusion is
    # applied to. Each row therefore carries its own unit and its own delta
    # string, rather than `report` guessing from position -- the printed funnel
    # said "patients" on all of them, and on 2026-08-11 it was read as a
    # patient funnel and quoted as one into a manuscript paragraph.
    funnel: list[tuple[str, int, str, str]] = []
    add = lambda w, n, delta: funnel.append((w, n, "biopsies", f"{delta:+d} biopsies"))
    funnel.append(("scans embedded on disk", man["patient_deiden_id"].nunique(),
                   "patients", f"({len(man)} scans)"))

    # ONE ROW PER BIOPSY, not per patient. Decided 2026-08-09 by Kirill and
    # Harrison: a patient biopsied twice is two training examples, because each
    # biopsy is its own prediction from its own tissue at its own date.
    #
    # This is only sound because each biopsy carries its OWN index date. My
    # earlier objection -- that the second biopsy's slides would be predicting
    # from tissue cut after the prediction date -- applied to keeping one index
    # and attaching both biopsies to it. It does not apply here.
    #
    # The cost is that patient_id stops being unique. `bkey` is the real key,
    # and assign_split below draws by PATIENT so that no person can land on
    # both sides of the split. That is the one thing both of them asked for.
    biopsies = (man.groupby(["patient_deiden_id", "biopsy_date"], as_index=False)
                   .agg(ckd_n=("ckd_n", "min"),
                        all_ckd_n=("ckd_n", lambda s: ",".join(
                            str(int(x)) for x in sorted(set(s))))))
    biopsies["bkey"] = (biopsies["patient_deiden_id"] + "@"
                        + biopsies["biopsy_date"].dt.strftime("%Y%m%d"))
    repeat = biopsies["patient_deiden_id"].duplicated(keep=False)
    if repeat.any():
        print(f"  {biopsies.loc[repeat, 'patient_deiden_id'].nunique()} patient(s) "
              f"with more than one biopsy contribute "
              f"{int(repeat.sum())} rows instead of "
              f"{biopsies.loc[repeat, 'patient_deiden_id'].nunique()}")
    add("biopsies (one row each)", len(biopsies),
        len(biopsies) - man["patient_deiden_id"].nunique())

    # Each encounter row is repeated once per biopsy that patient had, so every
    # biopsy sees the patient's whole record and decides its own index from it.
    e = ex.merge(biopsies[["patient_deiden_id", "biopsy_date", "bkey"]],
                 left_on="PATIENT_ID", right_on="patient_deiden_id")
    e = e.rename(columns={"biopsy_date": "bx"})
    # patients with slides but no structured record are dropped here: the extract
    # admits only patients with at least one eGFR. Not recoverable without a re-extract.
    add(f"minus no EHR record in the {site} extract",
        e["bkey"].nunique(), e["bkey"].nunique() - len(biopsies))

    # dialysis or transplant. Each leg is "ever documented by this date", so an
    # OR over them is the composite minus its eGFR leg -- which is the endpoint
    # the refits use, and now the one the imaged cohort uses too.
    fail = pd.Series(False, index=e.index)
    for leg in ENDPOINT_LEGS:
        fail |= pd.to_numeric(e[leg], errors="coerce").fillna(0) > 0
    e["fail"] = fail

    # prevalent: already failed at or before the biopsy, so their outcome is known
    # prevalent is judged PER BIOPSY: a patient can be incident at their first
    # biopsy and already failed by their second.
    prev = e.loc[(e["ENCOUNTER_DATE"] < e["bx"]) & e["fail"], "bkey"].unique()
    e = e[~e["bkey"].isin(prev)]
    add("minus already failed at biopsy (prevalent)", e["bkey"].nunique(), -len(prev))

    post = e[e["ENCOUNTER_DATE"] > e["bx"]]
    ev = post.loc[post["fail"]].groupby("bkey")["ENCOUNTER_DATE"].min()
    cen = post.groupby("bkey")["ENCOUNTER_DATE"].max()

    bxk = biopsies.set_index("bkey")["biopsy_date"]
    d = pd.DataFrame({"bx": bxk[cen.index]}).join(ev.rename("ev")).join(cen.rename("cen"))
    d["event"] = d["ev"].notna()
    d["time_days"] = np.where(d["event"], (d["ev"] - d["bx"]).dt.days,
                              (d["cen"] - d["bx"]).dt.days)
    add("minus no follow-up after the biopsy", len(d),
        -(e["bkey"].nunique() - len(d)))
    d = d[d["time_days"] >= 0]

    # covariates: last value on or before biopsy, inside the window
    pre = e[(e["ENCOUNTER_DATE"] <= e["bx"])
            & ((e["bx"] - e["ENCOUNTER_DATE"]).dt.days <= lab_window)].copy()
    pre = pre.sort_values("ENCOUNTER_DATE")
    vals = (pre.groupby("bkey")[["AGE_AT_MEASUREMENT", "GENDER"] + LABS]
               .apply(lambda g: g.ffill().iloc[-1]))
    d = d.join(vals)

    # staleness of each lab, so the window choice stays auditable
    pre["gap"] = (pre["bx"] - pre["ENCOUNTER_DATE"]).dt.days
    for c in ("EGFR", "EGFR_EPI", "uACR"):
        g = pre.loc[pre[c].notna()].groupby("bkey")["gap"].min()
        d[f"{c.lower()}_gap_days"] = g

    d["egfr"] = d["EGFR_EPI"].fillna(d["EGFR"])
    d["egfr_gap_days"] = d["egfr_epi_gap_days"].fillna(d["egfr_gap_days"])
    d = d.rename(columns={"AGE_AT_MEASUREMENT": "age", "GENDER": "sex",
                          "uACR": "uacr"})
    d["kfre4"] = d[KFRE4].notna().all(axis=1)
    d["cohort"] = site.upper()
    meta = biopsies.set_index("bkey")
    d["patient_id"] = meta["patient_deiden_id"]
    d["ckd_n"] = meta["ckd_n"]
    d["all_ckd_n"] = meta["all_ckd_n"]
    d["biopsy_date"] = d["bx"].dt.date
    return d, funnel


def assign_split(d: pd.DataFrame) -> pd.DataFrame:
    """Drawn BY PATIENT, so a patient's biopsies never straddle the split.

    The unit of the split is the patient even though the unit of the row is now
    the biopsy. That is the whole condition Kirill and Harrison attached to
    using repeat biopsies as separate samples: two slides from one person are
    extra training data, but the same person on both sides of the split is
    leakage -- the model would be scored on tissue from someone it had already
    seen, and would look better than it is for no reason it earned.

    Stratified on site and 2-year status. Site joined when the cohort became
    two-site: without it a seed could hand the held-out side a lopsided site
    mix, and a C-index on a validation set that is 90% one hospital measures the
    hospital as much as the model.

    Validation is still drawn only from KFRE-computable patients, deliberately:
    the held-out side is where KFRE and the image model are compared, and a
    patient with no computable KFRE cannot take part in that comparison. For a
    repeat-biopsy patient that is required of EVERY one of their biopsies -- all
    of the patient's rows travel together, so one uncomputable row would land in
    validation regardless.

    A repeat-biopsy patient is stratified on their FIRST biopsy, so the strata
    mean the same thing they meant when there was one row per patient.
    """
    s2 = np.where(d["event"] & (d["time_days"] <= 2 * YEAR), "fail",
                  np.where(d["time_days"] >= 2 * YEAR, "ok", "unknown"))
    d = d.assign(_s2=s2, split="development")

    people = (d.sort_values("biopsy_date")
               .groupby("patient_id")
               .agg(cohort=("cohort", "first"), _s2=("_s2", "first"),
                    kfre4=("kfre4", "all")))
    pool = people[people["kfre4"]]
    n_val = round(len(people) * CFG.val_fraction)
    rng = np.random.default_rng(CFG.seed)
    chosen: list[str] = []
    for _, g in pool.groupby(["cohort", "_s2"]):
        take = round(len(g) * n_val / len(pool))
        chosen.extend(rng.permutation(g.index.to_numpy())[:take])
    d.loc[d["patient_id"].isin(set(chosen)), "split"] = "validation"

    straddle = d.groupby("patient_id")["split"].nunique()
    if (straddle > 1).any():
        raise SystemExit(
            f"{int((straddle > 1).sum())} patient(s) have biopsies on both sides "
            f"of the split. That is the exact leakage the per-patient draw exists "
            f"to prevent; refusing to write.")
    return d.drop(columns="_s2")


def split_hash(d: pd.DataFrame) -> str:
    """Fingerprint of the split, so a rebuild that moves anything is visible.

    Keyed on bkey rather than patient_id now that a patient can hold more than
    one row -- on patient_id a repeat-biopsy patient would contribute two
    identical pairs and the hash would not notice a biopsy appearing or leaving.
    """
    pairs = ",".join(sorted(f"{k}:{s}" for k, s in zip(d["bkey"], d["split"])))
    return hashlib.sha256(pairs.encode()).hexdigest()[:16]


def report(d: pd.DataFrame, funnel) -> None:
    # Each row carries the unit it is counted in; see `build_site`.
    print("\nEXCLUSION FUNNEL")
    for what, n, unit, note in funnel:
        print(f"  {n:>5} {unit:<8} {note:>17}  {what}")
    print(f"  {len(d):>5} biopsies   FINAL COHORT\n")

    ev = d["event"].to_numpy(bool)
    t = d["time_days"].to_numpy(float)
    print(f"{len(d)} biopsies from {d['patient_id'].nunique()} patients, "
          f"{int(ev.sum())} events ({ev.mean()*100:.0f}%), "
          f"median follow-up {np.median(t):.0f} d\n")

    print(f"{'':13}{'n':>5}{'events':>8}{'KFRE':>7}{'no KFRE':>9}"
          f"{'2y fail':>9}{'2y ok':>7}{'2y unk':>8}"
          f"{'5y fail':>9}{'5y ok':>7}{'5y unk':>8}")
    for name, g in (("development", d[d["split"] == "development"]),
                    ("validation", d[d["split"] == "validation"]),
                    ("TOTAL", d)):
        e, tt = g["event"].to_numpy(bool), g["time_days"].to_numpy(float)
        c2, o2 = int((e & (tt <= 2 * YEAR)).sum()), int((tt >= 2 * YEAR).sum())
        c5, o5 = int((e & (tt <= 5 * YEAR)).sum()), int((tt >= 5 * YEAR).sum())
        print(f"{name:<13}{len(g):>5}{int(e.sum()):>8}{int(g['kfre4'].sum()):>7}"
              f"{int((~g['kfre4']).sum()):>9}{c2:>9}{o2:>7}{len(g)-c2-o2:>8}"
              f"{c5:>9}{o5:>7}{len(g)-c5-o5:>8}")

    print("\n'unknown' = censored before the horizon: no event yet AND followed "
          "less than\nthat long. Not a non-event -- the calendar has not caught "
          "up. C-index uses them.")
    k = d[d["kfre4"]]
    print(f"\nKFRE computable for {len(k)}/{len(d)} within the lab window "
          f"({int(k['event'].sum())} events). The other {int((~d['kfre4']).sum())} "
          f"are the coverage gap:\nno KFRE exists for them, so only an image model "
          f"returns a number.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab-window", type=int, default=CFG.lab_window_days,
                    help="days before biopsy a covariate may come from")
    ap.add_argument("--out", type=Path, default=LABELS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--endpoint-legs", default=None,
        help="comma-separated override, for asking what a different definition "
             "of failure would give WITHOUT editing the committed config. "
             "Answering that by swapping base_config.yaml and swapping it back "
             "leaves the wrong endpoint committed if anything fails in between.")
    a = ap.parse_args()
    global ENDPOINT_LEGS
    if a.endpoint_legs:
        ENDPOINT_LEGS = [c.strip() for c in a.endpoint_legs.split(",")]
        print(f"ENDPOINT OVERRIDE: {ENDPOINT_LEGS}")
        if not a.dry_run:
            raise SystemExit(
                "--endpoint-legs is for measurement only; it refuses to write. "
                "To change the endpoint for real, change the config, so the "
                "file that produced labels.csv says what it was built with.")

    # only runs where the extracts are mounted, i.e. HiPerGator. Say so here
    # rather than letting pandas raise on a multi-GB path that was never there.
    missing = []
    for site in SITES:
        for path in site_paths(site):
            if not path.exists():
                missing.append(f"  MISS  {site}  {path}")
    if missing:
        raise SystemExit(
            f"no cohort source under {DATA}\n" + "\n".join(missing) + "\n"
            f"Set ${BASE.data.env_var} to a root that holds them, or use the "
            f"committed data/labels.csv.")

    frames, funnel = [], []
    for site in SITES:
        print(f"\n=== {site}")
        part, f = build(a.lab_window, site)
        print(f"  {len(part)} biopsies from "
              f"{part['patient_id'].nunique()} patients")
        frames.append(part)
        funnel.extend((f"{site}: {what}", n, unit, note)
                      for what, n, unit, note in f)
    d = pd.concat(frames)
    # uf ids are PATIENT_n and iu ids are 1168..., so a union cannot silently
    # merge two people -- but assert it rather than trusting the namespaces.
    if d.index.duplicated().any():
        raise SystemExit(
            f"{int(d.index.duplicated().sum())} biopsy keys appear at both "
            f"sites. The id namespaces have collided and every count downstream "
            f"would be wrong. Namespace the id before rebuilding.")
    d.index.name = "bkey"
    d = d.reset_index()
    d = assign_split(d)
    d = d.sort_values(["patient_id", "biopsy_date"]).reset_index(drop=True)

    cols = ["bkey", "patient_id", "cohort", "ckd_n", "all_ckd_n", "biopsy_date",
            "time_days", "event", "split", "kfre4", "age", "sex", "egfr", "uacr",
            "Albumin_Serum", "Phosphate_Serum", "Calcium_Serum", "Bicarbonate_Serum",
            "egfr_gap_days", "uacr_gap_days"]
    out = d[cols].copy()
    out["event"] = out["event"].astype(int)
    # bkey is the unique key of this file now; patient_id is not, and anything
    # downstream that indexes on it will silently keep one biopsy of a repeat
    # patient. Stated here because the schema change is the real cost of the
    # per-biopsy decision, not the statistics.
    assert not out["bkey"].duplicated().any()

    report(d, funnel)
    h = split_hash(out)
    print(f"\nsplit fingerprint: {h}   (lab window {a.lab_window} d, seed {CFG.seed})")
    if a.dry_run:
        print("dry run; nothing written")
        return
    out.to_csv(a.out, index=False)
    print(f"wrote {a.out}  ({len(out)} biopsies, "
          f"{out['patient_id'].nunique()} patients)")


if __name__ == "__main__":
    main()
