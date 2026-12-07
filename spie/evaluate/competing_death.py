"""How much of stage 3's calibration result is death being treated as censoring?

Stage 3 reported that published KFRE UNDER-predicts five-year failure here:
calibration-in-the-large -0.034, meaning 3.4 points more of the cohort reached
KRT than KFRE said would. That sentence is a comparison against an OBSERVED
incidence, and the observed incidence is a Kaplan-Meier estimate that treats a
patient who died as a patient who left the study.

They are not the same patient. A patient who dies at three years will never
reach dialysis, and KM keeps them in the risk set as though they still might.
That inflates estimated KRT incidence -- upward, which is the same direction as
the miscalibration we reported. Tangri treated death as a competing risk. We
did not, because until the re-extraction there was no death column. There is
one now: `DEATH_DATE` and `DAYS_TO_DEATH` are columns 84 and 86 of both
extracts, and nothing downstream reads either.

So this measures the size of the thing before anyone decides what to do about
it. Three estimates of the same quantity, on the same patients:

  as-shipped   what eval_kfre used. Death is invisible; a patient who dies is
               censored at their last encounter like one who moved away.
  extended     death is still censoring, but follow-up runs to the death date
               rather than the last encounter. Isolates how much of any
               difference is just the extra at-risk time.
  competing    Aalen-Johansen. Death removes a patient from ever failing,
               which is what actually happens.

`as-shipped` against `competing` is the number that decides whether the
calibration finding survives as written. If they agree, it stands and this file
becomes a cited limitation. If they differ by anything near three points, the
CITL result is measuring our censoring assumption rather than KFRE.

Read-only. It fits nothing and writes no table into the compiled tree.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from spie.config import BASE, YEAR, data_root
from spie.models.kfre import KFRE8_LABS, design

ID = "PATIENT_ID"
DEATH = "DEATH_DATE"
CHUNK = 500_000
HORIZONS = (2.0, 5.0)


def build_path(window: str):
    """The current build for a window, looked up rather than spelled.

    Same rule as `eval_kfre.refit_path`, and for the same reason: two 365-day
    builds sit beside each other with identical schemas, and deriving the path
    read the stale one without anything looking wrong.
    """
    builds = BASE.data.structured_builds.current
    if window not in builds:
        raise SystemExit(
            f"REJECTED: window={window!r}. base_config names builds for "
            f"{sorted(builds)}.")
    return data_root() / builds[window] / "KFRE_refit.csv"


def death_dates(root) -> pd.Series:
    """patient_id -> earliest death date, from a narrow read of both extracts.

    The extract carries one death date per person broadcast across their rows,
    so the min is that date; taking a min rather than a first also means chunk
    order does not matter.
    """
    out: dict[str, pd.Timestamp] = {}
    for site in ("uf", "iu"):
        path = root / BASE.data.sources[site].extract
        if not path.exists():
            raise SystemExit(f"REJECTED: no {site} extract at {path}")
        seen = 0
        for ch in pd.read_csv(path, chunksize=CHUNK, usecols=[ID, DEATH],
                              dtype={ID: str}, low_memory=False):
            d = pd.to_datetime(ch[DEATH], errors="coerce")
            ok = d.notna()
            seen += int(ok.sum())
            for k, v in d[ok].groupby(ch[ID][ok]).min().items():
                cur = out.get(k)
                out[k] = v if cur is None else min(cur, v)
        print(f"  {site}: {seen:>10,} rows carry a death date, "
              f"{len(out):>7,} distinct patients so far")
    return pd.Series(out, name="death_date")


def observed(d: pd.DataFrame) -> pd.DataFrame:
    """Attach a competing-risks (time, cause) beside the as-shipped one.

    cause 0 censored, 1 KRT, 2 death. A death that lands before the patient's
    last encounter is a date inconsistency rather than a censoring case -- it is
    counted and its follow-up is left alone, which is the same treatment
    `convert_structured` gives a negative follow-up.
    """
    t_death = (d.death_date - d.anchor_date).dt.days
    died = d.death_date.notna() & (t_death >= 0)

    d["cause"] = d.event.astype(int)
    d["t_ext"] = d.time_days.astype(float)

    censored_death = died & (d.event == 0)
    d.loc[censored_death, "cause"] = 2
    d.loc[censored_death, "t_ext"] = np.maximum(
        d.loc[censored_death, "time_days"], t_death[censored_death])

    d.attrs["died_before_last_encounter"] = int(
        (censored_death & (t_death < d.time_days)).sum())
    d.attrs["death_before_krt"] = int((died & (d.event == 1)
                                       & (t_death < d.time_days)).sum())
    d.attrs["died"] = int(censored_death.sum())
    return d


def incidence(t, cause, horizons_days):
    """KM cumulative incidence and the Aalen-Johansen CIF for cause 1, together.

    Both walk the same risk set, so the difference between the two returned
    curves is only the estimator and never the population. KM treats cause 2 as
    censoring; AJ multiplies each cause-1 increment by the probability of having
    escaped BOTH causes so far, which is the whole correction.
    """
    t = np.asarray(t, float)
    cause = np.asarray(cause, int)
    times = np.unique(t[cause > 0])

    n_at_risk = len(t)
    s_any, s_krt, cif = 1.0, 1.0, 0.0
    km_out, aj_out = [], []
    h = list(horizons_days)
    hi = 0

    for u in times:
        while hi < len(h) and h[hi] < u:
            km_out.append(1 - s_krt)
            aj_out.append(cif)
            hi += 1
        n_at_risk = int((t >= u).sum())
        if n_at_risk == 0:
            break
        d1 = int(((t == u) & (cause == 1)).sum())
        d2 = int(((t == u) & (cause == 2)).sum())
        cif += s_any * d1 / n_at_risk
        s_krt *= 1 - d1 / n_at_risk
        s_any *= 1 - (d1 + d2) / n_at_risk

    while hi < len(h):
        km_out.append(1 - s_krt)
        aj_out.append(cif)
        hi += 1
    return km_out, aj_out


def report(d: pd.DataFrame, label: str):
    hd = [y * YEAR for y in HORIZONS]

    shipped, _ = incidence(d.time_days, d.event.astype(int), hd)
    ext_cause = np.where(d.cause.values == 2, 0, d.cause.values)
    extended, _ = incidence(d.t_ext, ext_cause, hd)
    _, competing = incidence(d.t_ext, d.cause, hd)

    n = len(d)
    ev = int((d.cause == 1).sum())
    de = int((d.cause == 2).sum())
    print(f"\n{label}: n {n:,}   KRT {ev:,}   deaths {de:,} "
          f"({de / max(n, 1):.1%})   censored {n - ev - de:,}")
    print(f"  {'':<12}{'2y':>10}{'5y':>10}")
    for name, vals in (("as-shipped", shipped), ("extended", extended),
                       ("competing", competing)):
        print(f"  {name:<12}" + "".join(f"{v:>10.4f}" for v in vals))
    print(f"  {'shipped-comp':<12}"
          + "".join(f"{a - b:>10.4f}" for a, b in zip(shipped, competing)))
    return {"label": label, "n": n, "krt": ev, "deaths": de,
            **{f"{k}_{y:g}y": v
               for k, vals in (("shipped", shipped), ("extended", extended),
                               ("competing", competing))
               for y, v in zip(HORIZONS, vals)}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window", default="365")
    ap.add_argument("--out", default=None,
                    help="optional csv to write the summary rows to")
    ap.add_argument("--scoreable", default="all",
                    choices=("all", "kfre4", "kfre8"),
                    help="restrict to rows a KFRE arm can actually score "
                         "with. Default 'all' reports the "
                         "full eligible cohort, as before.")
    args = ap.parse_args(argv)

    root = data_root()
    path = build_path(args.window)
    print(f"refit table: {path}")
    d = pd.read_csv(path, dtype={"patient_id": str},
                    parse_dates=["anchor_date"])

    # the same three exclusions eval_kfre.load_refit applies, so this is the
    # population stage 3 actually fitted and validated on rather than a
    # neighbouring one.
    n0 = len(d)
    d = d[~d.prevalent_krt.astype(bool)]
    d = d[~d.in_image_cohort.astype(bool)]
    d = d[d.time_days >= 0]
    print(f"  {n0:,} rows -> {len(d):,} after prevalent_krt, in_image_cohort, "
          f"time_days<0")

    # The 1.7-point KM-over-AJ gap was measured on every
    # eligible row, but the CITL it qualifies is computed on the rows a KFRE
    # arm can score -- the ones with all four (or all eight) covariates
    # present. Those are not the same patients: a uACR gets ordered for
    # someone who is being monitored, and a monitored patient need not die at
    # the rate of the full cohort. Quoting a gap from one population against a
    # calibration figure from another is the error this flag exists to avoid.
    #
    # The restriction is `np.isfinite(...).all(1)` on the SAME design matrix
    # eval_kfre fits, imported rather than re-derived, so the two files cannot
    # drift into disagreeing about who is scoreable.
    if args.scoreable != "all":
        labs = KFRE8_LABS if args.scoreable == "kfre8" else ()
        keep = np.isfinite(design(d, labs)).all(1)
        n1 = len(d)
        d = d[keep]
        print(f"  {n1:,} -> {len(d):,} restricted to rows with a computable "
              f"{args.scoreable.upper()}")

    print("\nreading death dates")
    deaths = death_dates(root)
    d = d.join(deaths, on="patient_id")
    print(f"  matched a death date for {int(d.death_date.notna().sum()):,} "
          f"of {len(d):,}")

    d = observed(d)
    print(f"  deaths after the anchor, among the censored: "
          f"{d.attrs['died']:,}")
    print(f"  death dated before the last encounter (inconsistent): "
          f"{d.attrs['died_before_last_encounter']:,}")
    print(f"  death dated before KRT, kept as KRT: "
          f"{d.attrs['death_before_krt']:,}")

    rows = [report(d, "both sites")]
    for site, g in d.groupby("site"):
        rows.append(report(g, site))

    if args.out:
        pd.DataFrame(rows).to_csv(args.out, index=False)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
