"""Refit KFRE-4 and KFRE-8 on this cohort, then score all four arms.

    kfre4, kfre8              Tangri 2011, published coefficients, only applied
    kfre4_refit, kfre8_refit  same covariates, coefficients re-estimated here

The refit arms answer a question the published ones cannot: whether a gap is
the covariates carrying more information or the coefficients being tuned to
these 182 patients.

A refit arm is fitted once on all of development and applied to every other row
set. Standardisation and the Breslow baseline hazard come from development too,
so nothing about a held-out set enters the model -- but the development row of a
refit arm is in-sample, and is a diagnostic rather than a result.

TWO POPULATIONS, selected with `source=`:

    source=imaged   data/labels.csv -- the imaged cohort, split by its own
                    frozen image_split. ~156 KFRE-computable patients.

    source=refit    compiled/structured_<window>d/KFRE_refit.csv -- every
                    non-imaged patient with a G3+ anchor, tens of thousands of
                    them, split 70/30 here. THIS is what the refit arms are
                    for; the imaged cohort is far too small to fit four to
                    eight coefficients on.

`source=refit` also carries the fit to row sets it never saw. With `site=uf` or
`site=iu` there are four in all, and each answers a different question:
development says whether the fit converged, validation says whether it
generalises within the same hospital, `other_site` says whether it survives a
move to a different hospital, and `imaged` says whether it survives the move to
the patients the paper is about. Together they separate "the fit is bad" from
"the population moved" -- and `other_site` is the only one of the four that is
externally validated in the sense a reviewer means.

`site=both` has no other site and so has three row sets, not four.

Cohort-wide constants come from configs/base_config.yaml, the fit from
configs/kfre/config.yaml, which can be overridden as `key=value`:

    eval-kfre
    eval-kfre source=refit site=uf
    eval-kfre source=refit ridge=0.1

Writes output/kfre_metrics.csv and one predictions_*.csv per arm and split.
"""

import hashlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

from spie.config import BASE, LABELS, ROOT, YEAR, data_root, load_config
from spie.data.dataloader import hold_to_common, hold_to_g3
from spie.evaluate.harness import (AUC_HORIZONS, RISK_HORIZONS, auc_at,
                                   c_index, folds, km_failure, known_n,
                                   linear_predictor, rank_of)
from spie.models.kfre import (KFRE8_LABS, design, kfre4_from, kfre8_from,
                              load_labels, one_per_patient)

# The metrics and the fold splitter moved to `harness` in step 4.2, unchanged,
# so that the histology arms are scored by the same code rather than by a
# second copy of it. Nothing here computes a metric of its own any more except
# `calibration_slope`, which is a Cox fit and belongs beside the Cox machinery.


# ---- Cox ------------------------------------------------------------------

def cox_nll_scores(s, e):
    """Breslow partial likelihood of a vector of risk scores.

    Rows arrive sorted by descending time, so the risk set of row i is rows
    0..i and a cumulative sum is the whole thing. Split out from `cox_nll`
    because eval_mlp fits the same likelihood on a score that comes from an MLP
    rather than from `x @ w`; both arms must use one implementation, or the
    comparison to KFRE is between two different objectives.
    """
    m = jnp.max(s)
    risk = jnp.log(jnp.cumsum(jnp.exp(s - m))) + m
    return -jnp.sum((s - risk) * e) / jnp.maximum(e.sum(), 1.0)


def cox_nll(w, x, t, e):
    """The same likelihood for the linear arm, whose score is `x @ w`."""
    return cox_nll_scores(x @ w, e)


def fit_cox(x, t, e, cfg, ridge=None):
    ridge = cfg.ridge if ridge is None else ridge
    o = np.argsort(-t)
    x, t, e = jnp.asarray(x[o]), jnp.asarray(t[o]), jnp.asarray(e[o], float)
    loss = lambda w: cox_nll(w, x, t, e) + ridge * jnp.sum(w**2)
    w = jnp.zeros(x.shape[1])
    opt = optax.adam(cfg.lr)
    state = opt.init(w)

    @jax.jit
    def step(w, state):
        g = jax.grad(loss)(w)
        u, state = opt.update(g, state)
        return optax.apply_updates(w, u), state

    for _ in range(cfg.steps):
        w, state = step(w, state)
    return np.asarray(w)


def breslow(score, time, event):
    """Cumulative baseline hazard at each event time."""
    o = np.argsort(time)
    t, s, e = time[o], score[o], event[o]
    exp_s = np.exp(s)
    times, H, run = [], [], 0.0
    for i in range(len(t)):
        if not e[i]:
            continue
        ar = exp_s[i:].sum()
        if ar > 0:
            run += 1.0 / ar
        times.append(t[i])
        H.append(run)
    return np.asarray(times), np.asarray(H)


def risk_at(times, H, score, horizon):
    if not len(times):
        return np.full(len(score), 0.5)
    h0 = H[times <= horizon][-1] if (times <= horizon).any() else 0.0
    return 1.0 - np.exp(-h0 * np.exp(score))


def fit_model(Xtr, ttr, etr, cfg, ridge=None):
    """Everything the fit produces, kept rather than thrown away.

    Split out of `fit_predict` for step 3.6: the coefficients are the most
    informative single output of this whole file -- they say directly whether
    our populations reweight KFRE's predictors or only shift its baseline --
    and the old shape computed them and dropped them on the floor.
    """
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    w = fit_cox((Xtr - mu) / sd, ttr, etr, cfg, ridge)
    times, H = breslow(((Xtr - mu) / sd) @ w, ttr, etr)
    return dict(w=w, mu=mu, sd=sd, times=times, H=H, ridge=ridge)


def cox_risks(m, Xte):
    """({horizon: risk}, linear predictor) at every reported horizon.

    A FITTED Cox arm needs no `kfre_rank`: it carries a Breslow baseline, so
    its risk at one and three years is computable rather than only rankable.
    That is the difference between a refit and a published KFRE, and it is
    worth keeping visible -- the published equations are missing a baseline
    survival at those horizons, not a model.
    """
    s = ((Xte - m["mu"]) / m["sd"]) @ m["w"]
    return ({float(h): risk_at(m["times"], m["H"], s, h * YEAR)
             for h in RISK_HORIZONS}, s)


def apply_model(m, Xte):
    """2- and 5-year risk, and the linear predictor calibration needs."""
    r, s = cox_risks(m, Xte)
    return r[2.0], r[5.0], s


def fit_predict(Xtr, ttr, etr, Xte, cfg, ridge=None):
    """2- and 5-year risk for Xte from a Cox fitted only on Xtr."""
    p2, p5, _ = apply_model(fit_model(Xtr, ttr, etr, cfg, ridge), Xte)
    return p2, p5


# ---- the two populations --------------------------------------------------

def site_of(d):
    """Per-row site as an array, or None if the row set has no site column.

    The refit table calls it `site` with lowercase values and labels.csv calls
    it `cohort` with uppercase ones, so both are folded to one casing here --
    otherwise `uf` and `UF` would report as two strata of the same hospital.
    """
    col = "site" if "site" in d.columns else ("cohort" if "cohort" in d.columns
                                              else None)
    if col is None:
        return None
    return d[col].astype(str).str.lower().to_numpy()


def by_site(d):
    """`uf 12,043  iu 31,882`. The refit table names the column `site` and
    labels.csv names it `cohort`, so this reads whichever is there rather than
    silently printing nothing for one of them."""
    col = "site" if "site" in d.columns else "cohort"
    if col not in d.columns:
        return ""
    return "  ".join(f"{k} {v:,}" for k, v in sorted(d[col].value_counts().items()))


def refit_path(cfg):
    """The refit table, LOOKED UP rather than derived from a window.

    Deriving it as `compiled/structured_<window>d` is what I did first, and it
    silently read the wrong table: `compiled/structured_365d` is the pre-
    re-extraction build from 2026-08-07, and the re-extracted one lives beside
    it as `structured_reextract_365d`. Both exist, both are 365-day, both have
    identical schemas, and the derived path picked the stale one without
    anything looking wrong.

    So `refit_window` selects from a list of builds that base_config names
    explicitly, which is step 3.7: both windows side by side, one place that
    says which build is current, and a switch between them that is a config key
    rather than a path edit. `refit_table` still overrides with a literal path,
    for deliberately reading a superseded build -- deliberate being the whole
    difference from what happened before.
    """
    if cfg.refit_table:
        return data_root() / cfg.refit_table
    builds = BASE.data.structured_builds.current
    window = str(cfg.refit_window)
    if window not in builds:
        raise SystemExit(
            f"REJECTED: refit_window={cfg.refit_window!r}. base_config names "
            f"builds for {sorted(builds)}; add one there rather than passing a "
            f"path, so every consumer keeps agreeing about which build is "
            f"current.")
    return data_root() / builds[window] / "KFRE_refit.csv"


def sites_in(cfg):
    """The sites the refit table actually holds.

    Read from the table rather than from a `SITES` constant, so that a build
    which gained or lost a hospital is caught by `row_sets` refusing to name
    "the other site" instead of by a third hard-coded copy of the site list
    silently disagreeing with the data.
    """
    return sorted(set(pd.read_csv(refit_path(cfg), usecols=["site"])["site"]))


def load_refit(cfg, site=None):
    """The non-imaged G3+ cohort, which is what the refit arms are actually for.

    `site` defaults to `cfg.site` and is passed explicitly only by `row_sets`,
    to load the OTHER site as an application set. The exclusions below are the
    reason that is worth a parameter rather than a second reader: an external
    row set assembled by different code would drift out of agreement with the
    fitted one on exactly the three filters that decide who is in it.

    Three exclusions, each for a different reason:

    prevalent_krt   already on dialysis or transplanted at the anchor, so their
                    outcome is known before the prediction is made.
    in_image_cohort held out of fitting ENTIRELY. The imaged cohort is where
                    KFRE and the image models are compared, so a KFRE fitted on
                    those same patients would be graded on its own training
                    data while the image model is graded honestly. That is not
                    a comparison. They come back as an application set below.
    time_days < 0   a date inconsistency rather than a censoring case;
                    convert_structured already drops these, asserted here.
    """
    path = refit_path(cfg)
    if not path.exists():
        near = sorted(q.name for q in (data_root() / "compiled").glob("structured*")) \
            if (data_root() / "compiled").exists() else []
        raise SystemExit(
            f"REJECTED: no refit table at {path}\n"
            f"Run `convert-structured` first, set ${BASE.data.env_var}, or point "
            f"`refit_table` at one of: {near}")
    site = cfg.site if site is None else site
    d = pd.read_csv(path, dtype={"patient_id": str})
    n0 = len(d)
    if site != "both":
        if site not in set(d["site"]):
            raise SystemExit(
                f"REJECTED: site={site!r} is not in {sorted(set(d['site']))}")
        d = d[d["site"] == site]
    n1 = len(d)
    d = d[~d["prevalent_krt"].astype(bool)]
    n2 = len(d)
    d = d[~d["in_image_cohort"].astype(bool)]
    n3 = len(d)
    d = d[d["time_days"] >= 0]
    print(f"\n{path}")
    print(f"  {n0:>8,}  rows in the table")
    print(f"  {n1:>8,}  after site={site}")
    print(f"  {n2:>8,}  minus prevalent KRT")
    print(f"  {n3:>8,}  minus the imaged cohort (it is the application set)")
    print(f"  {len(d):>8,}  minus negative follow-up")
    if d.empty:
        raise SystemExit("REJECTED: no rows left to fit on.")
    return d.reset_index(drop=True)


def internal_split(d, cfg):
    """70/30 within site, stratified on event, seeded and fingerprinted.

    Within site because a validation slice that is 90% one hospital measures
    the hospital as much as the model -- the same reason build_cohort
    stratifies on site. Stratified on event because events are the scarce
    thing and an unstratified draw can hand one side a materially different
    event rate at these proportions.

    The fingerprint exists so that a rerun which moves patients between sides
    is visible in the output rather than only in the numbers it changes.
    """
    rng = np.random.default_rng(cfg.split_seed)
    split = np.array(["development"] * len(d), dtype=object)
    for _, g in d.groupby([d["site"], d["event"].astype(bool)]):
        take = round(len(g) * cfg.val_fraction)
        split[rng.permutation(g.index.to_numpy())[:take]] = "validation"
    d = d.assign(split=split)
    pairs = ",".join(sorted(f"{p}:{s}" for p, s in zip(d["patient_id"], d["split"])))
    return d, hashlib.sha256(pairs.encode()).hexdigest()[:16]


def check_sex_coding(d, where):
    """male = 1, asserted rather than trusted.

    Verified two ways on 2026-08-07 -- body-size markers at both sites, and
    `gender_concept_id = 8507` at source -- but a re-extract that flipped the
    coding would silently invert one KFRE coefficient and change every risk,
    and nothing else in the pipeline would complain. So it is checked here,
    on creatinine, which is higher in men for reasons that have nothing to do
    with kidney disease.
    """
    sex = pd.to_numeric(d.get("sex"), errors="coerce")
    cr = pd.to_numeric(d.get("Creatinine_Standard", pd.Series(dtype=float)),
                       errors="coerce")
    values = set(sex.dropna().unique())
    if not values <= {0.0, 1.0}:
        raise SystemExit(
            f"REJECTED: {where} codes sex as {sorted(values)}; expected 0/1.")
    if cr.notna().sum() < 100:
        print(f"  sex coding: no creatinine in {where} to check it against")
        return
    male, female = cr[sex == 1].median(), cr[sex == 0].median()
    print(f"  sex coding: median creatinine male {male:.2f} vs female "
          f"{female:.2f}")
    if not male > female:
        raise SystemExit(
            f"REJECTED: {where} has median creatinine {male:.2f} for sex=1 and "
            f"{female:.2f} for sex=0. Male is meant to be 1 and is the higher "
            f"of the two; this coding is inverted and every risk would be "
            f"wrong in a way no other check would catch.")


# ---- the AKI-free cohort --------------------------------------------------

def aki_excluded_ids(cfg):
    """Patients with a KDIGO-B AKI on or before their own index date.

    Delegates to `history.aki_before_anchor` rather than restating the rule,
    so the comparator arms are excluded by exactly the code that built the
    teacher and student cohorts. Two implementations of "pre-index AKI" that
    agree today would not stay agreeing, and the entire point of this run is
    that KFRE sits on the SAME rows the models were scored on.

    An EXCLUSION set, not a keep-list. Filtering to the patients present in
    the AKI-free history builds would have been cheaper -- those npz files
    already carry their survivors -- but `teacher_cohort` also drops rows for
    unparseable anchors, so absence from that file does not mean AKI. A
    positive exclusion list cannot over-drop that way.

    The index date differs by row set and the difference is load-bearing: a
    non-imaged patient is anchored at their G3 date, an imaged one at the
    BIOPSY (`history.imaged_cohort`, leakage rule 2). Both conventions go into
    one scan because the two populations are disjoint -- asserted below rather
    than assumed, since a table that stopped flagging the imaged patients
    would otherwise hand some of them an arbitrary anchor and silently apply
    the exclusion at the wrong date.
    """
    from spie.data.history import AKI_FLAG, aki_before_anchor

    src = data_root() / BASE.data.structured_builds.current[str(cfg.refit_window)]
    enc = src / "encounters_all.csv.gz"
    if not enc.exists():
        raise SystemExit(
            f"REJECTED: exclude_aki needs the encounter extract at {enc}, "
            f"which is where {AKI_FLAG} lives. KFRE_refit does not carry it.")

    tab = pd.read_csv(refit_path(cfg), dtype={"patient_id": str},
                      usecols=["patient_id", "anchor_date", "in_image_cohort"])
    g3 = tab[~tab["in_image_cohort"].astype(bool)]
    g3 = pd.DataFrame({"patient_id": g3["patient_id"].astype(str),
                       "anchor_date": pd.to_datetime(g3["anchor_date"],
                                                     errors="coerce")})
    lab = one_per_patient(load_labels(LABELS))
    bx = pd.DataFrame({"patient_id": lab["patient_id"].astype(str),
                       "anchor_date": pd.to_datetime(lab["biopsy_date"],
                                                     errors="coerce")})
    both = pd.concat([g3, bx], ignore_index=True)
    both = both[both["anchor_date"].notna()]
    dup = int(both["patient_id"].duplicated().sum())
    if dup:
        raise SystemExit(
            f"REJECTED: {dup:,} patients carry both a G3 anchor and a biopsy "
            f"anchor. `in_image_cohort` is what keeps those populations apart; "
            f"if it no longer does, one anchor gets picked arbitrarily and "
            f"those rows are excluded as of the wrong index date.")

    print(f"\nexclude_aki: scanning {enc.name} for {AKI_FLAG} on or before "
          f"each patient's own index date")
    print(f"  {len(g3):>8,}  anchored at the G3 date (non-imaged)")
    print(f"  {len(bx):>8,}  anchored at the BIOPSY (imaged)")
    hit = aki_before_anchor(enc, both)
    print(f"  {len(hit):>8,}  patients excluded")
    if not hit:
        raise SystemExit(
            "REJECTED: exclude_aki matched nobody. The flag is positive on "
            "~6% of encounter rows, so an empty set means the scan did not "
            "read what it thinks it read -- silently keeping everyone would "
            "label a full-cohort run as AKI-free.")
    return hit


def drop_excluded(S, hit):
    """Apply the exclusion to every row set, reporting rows AND events.

    Events separately because they are the scarce thing: a row set can lose a
    tenth of its patients and a third of its events, and only the second
    number says what happened to the power.
    """
    print(f"\n  {'row set':<14}{'rows':>9}{'kept':>9}{'events':>9}{'kept':>9}")
    out = {}
    for name, d in S.items():
        keep = ~d["patient_id"].astype(str).isin(hit)
        ev = d["event"].astype(bool)
        print(f"  {name:<14}{len(d):>9,}{int(keep.sum()):>9,}"
              f"{int(ev.sum()):>9,}{int((ev & keep).sum()):>9,}")
        if not int((ev & keep).sum()):
            raise SystemExit(
                f"REJECTED: the AKI exclusion leaves {name!r} with no events, "
                f"so nothing fitted or scored on it would mean anything.")
        out[name] = d[keep].reset_index(drop=True)
    return out


def row_sets(cfg):
    """Named row sets. Exactly one is 'development' and is the ONLY fit set.

    Returned as a dict rather than a pair because source=refit has up to four:
    development, validation, the other site's non-imaged patients, and the
    imaged cohort carried over at the end.

    `other_site` is the external-validation row set and exists only when the
    fit was site-restricted. A fit on `site=both` has no other site, and
    inventing one by re-splitting would be a within-population holdout wearing
    an external label -- so it is absent rather than empty, and the report says
    so.
    """
    hit = aki_excluded_ids(cfg) if cfg.exclude_aki else None

    if cfg.source == "imaged":
        lab = one_per_patient(load_labels(LABELS))
        S = {s: lab[lab["split"] == s].sort_values("patient_id")
                  .reset_index(drop=True)
             for s in ("development", "validation")}
        if hit is not None:
            # The frozen image split is filtered, never redrawn -- the same
            # thing the student did, and for the same reason: a split that
            # moved would confound the exclusion with a new partition.
            S = drop_excluded(S, hit)
        if cfg.g3_only:
            # BOTH splits, because this is a cohort restriction and not a
            # scoring one. Nothing is fitted under source=imaged, so it changes
            # only what the published equation is scored on -- but the arms
            # this row is the reference for ARE refitted on their restricted
            # development split, and a reference standing on a wider cohort
            # than the arms beside it is the confound the restriction exists
            # to remove.
            S = {k: hold_to_g3(v, label=k) for k, v in S.items()}
        # The reference row of the results table has to sit on the same
        # patients as the arms it is the reference for, and morphometry is
        # what binds that row set. Nothing is fitted here -- source=imaged
        # scores the published equation -- so this restricts only what is
        # reported and what the figures read. After the AKI filter, not
        # before: both are row filters on the same frame, and running the
        # exclusion first keeps `common_rows` meaning the same thing it means
        # on every other arm -- the morphometry-carrying subset of whatever
        # cohort this run is scoring.
        if cfg.common_rows:
            S["validation"] = hold_to_common(S["validation"],
                                             label="validation")
        print(f"\nsource=imaged   {LABELS}")
        for name, d in S.items():
            print(f"  {name:<12}{len(d):>8,} patients  "
                  f"{int(d['event'].sum()):>6,} events   {by_site(d)}")
        return S, None
    if cfg.source != "refit":
        raise SystemExit(
            f"REJECTED: source={cfg.source!r}. Use 'imaged' or 'refit'.")

    refit = load_refit(cfg)
    check_sex_coding(refit, str(refit_path(cfg)))
    if hit is not None:
        # BEFORE the split, not after. `history.build` drops AKI rows and then
        # the teacher splits what is left, so drawing the 70/30 here on the
        # already-filtered pool is what puts the comparator on the same
        # footing. Filtering afterwards would instead leave a split whose
        # strata were balanced for a population that is no longer the one
        # being fitted. The fingerprint changes, and should.
        refit = drop_excluded({"fit pool": refit}, hit)["fit pool"]
    d, fingerprint = internal_split(refit, cfg)
    S = {s: d[d["split"] == s].sort_values("patient_id").reset_index(drop=True)
         for s in ("development", "validation")}
    # The other site, as an application set. Unseen by construction: the fit
    # was restricted to cfg.site, so no row here was available to it. This is
    # the only genuinely EXTERNAL number in the table -- validation is the same
    # hospital and the imaged cohort is a curated subset of both.
    other = [s for s in sites_in(cfg) if s != cfg.site]
    if cfg.site == "both":
        print("\nsite=both, so there is no other site to carry to. The "
              "external row set is absent from this run by construction, not "
              "empty.")
    elif len(other) != 1:
        raise SystemExit(
            f"REJECTED: site={cfg.site!r} leaves {other} as 'the other site'. "
            f"`other_site` names one hospital and the table holds "
            f"{sorted(sites_in(cfg))}; say which one rather than pooling them "
            f"under a label that reads as external validation.")
    else:
        S["other_site"] = load_refit(cfg, site=other[0]).sort_values(
            "patient_id").reset_index(drop=True)
    # 3.4: the imaged cohort as a further application set. Never fitted on --
    # load_refit excluded it above, so these patients are unseen by the model.
    imaged = one_per_patient(load_labels(LABELS))
    S["imaged"] = imaged.sort_values("patient_id").reset_index(drop=True)

    # The CROSS-SITE application set, which is the arm Harrison asked for on
    # 2026-08-09 and which the six-arm table did not contain. When the fit is
    # one site, every non-imaged patient of the OTHER site is unseen by the
    # model -- so applying to them is external validation in the ordinary
    # sense, and external validation on iu is the reason iu is in the study
    # at all. There is no such set when the fit is pooled, and
    # `site=both` is therefore unchanged.
    if cfg.site != "both":
        every = pd.read_csv(refit_path(cfg), dtype={"patient_id": str},
                            usecols=["site"])
        for other in sorted(set(every["site"]) - {cfg.site}):
            ext = load_refit(cfg, site=other)
            S[f"external_{other}"] = (ext.sort_values("patient_id")
                                      .reset_index(drop=True))
    if hit is not None:
        # The application sets are assembled after the split and have not been
        # through the filter yet. Development and validation have, and are
        # passed again on purpose: they must come back unchanged, and a line
        # showing they did is worth more than a comment claiming it.
        S = drop_excluded(S, hit)
    print(f"\nsource=refit  site={cfg.site}  "
          f"split fingerprint {fingerprint}  (seed {cfg.split_seed})")
    for name, part in S.items():
        print(f"  {name:<12}{len(part):>8,} patients  "
              f"{int(part['event'].sum()):>6,} events   {by_site(part)}")
    return S, fingerprint


# ---- choosing the ridge ---------------------------------------------------

def choose_ridge(X, t, e, cfg):
    """Pick the ridge by k-fold CV inside the development set.

    DECIDED 2026-08-09, confirmed by Kirill. The committed value
    was 1.0, chosen when the refit had ~50 usable training rows; at thousands
    of rows it is a heavy brake that shrinks real coefficients and makes the
    refit arms look worse than they are. Left alone it would have produced a
    quietly wrong table -- "refitting does not help" as an artifact of a config
    line -- which is why this is chosen rather than inherited.

    **Folds are scored by the held-out PARTIAL LOG-LIKELIHOOD, not by C-index.**
    Changed 2026-08-09, Kirill's call, after the six-arm run made the old rule's
    failure visible: 3 of 18 cells picked ridge 1.0 and came out with
    calibration slopes of 1.7-2.1.

    The reason is that a ridge SHRINKS every coefficient by roughly a common
    factor, and a rank metric cannot see a common factor. Halving every
    coefficient halves every score, leaves the order untouched, and leaves
    C-index and AUROC untouched with it. Measured across the grid at 16,706
    rows (job 39012485): C-index spread 0.0005 and AUROC-5y spread 0.0014,
    while the calibration slope went from 1.00 to 20.45. C-index even peaked at
    ridge 1.0, by 0.0005 -- so the old rule was taking the argmax of a flat
    noisy curve and calling the winner.

    The partial likelihood is not scale-free. It asks, at each event time, how
    much probability the model put on the patient who actually failed among
    those still at risk, and that probability depends on the SIZE of the score
    gaps and not only their order. Shrinking toward zero drives every risk set
    toward a uniform 1/n and costs likelihood. So it has a genuine optimum, and
    it is the standard criterion for penalised Cox.

    Held out, because in-sample a larger coefficient can always fit the
    training rows harder; only on rows the fit never saw does over-fitting
    start to cost.

    The validation split is not touched here, by construction: this only ever
    sees the development rows handed to it.

    Returns (chosen, table) where each row is
    (ridge, mean held-out PLL, sd, folds, mean C-index). The C-index rides
    along so the report can show that it did not discriminate between
    candidates -- which is the whole reason it was replaced.
    """
    if not isinstance(cfg.ridge, str):
        return float(cfg.ridge), []
    if cfg.ridge != "cv":
        raise SystemExit(
            f"REJECTED: ridge={cfg.ridge!r}. Give a number to pin it, or 'cv' "
            f"to choose it by cross-validation.")

    parts = folds(e, cfg.ridge_folds, cfg.seed)
    table = []
    for value in cfg.ridge_grid:
        losses, cs = [], []
        for held in parts:
            keep = np.setdiff1d(np.arange(len(t)), held)
            if not e[keep].any() or not e[held].any():
                continue
            mu, sd = X[keep].mean(0), X[keep].std(0) + 1e-8
            w = fit_cox((X[keep] - mu) / sd, t[keep], e[keep], cfg, value)
            score_held = ((X[held] - mu) / sd) @ w
            # the partial likelihood wants rows in descending time, so the
            # risk set of row i is rows 0..i and a cumulative sum is the whole
            # denominator. Same convention `fit_cox` uses.
            o = np.argsort(-t[held])
            losses.append(float(cox_nll_scores(
                jnp.asarray(score_held[o]), jnp.asarray(e[held][o], float))))
            cs.append(c_index(score_held, t[held], e[held]))
        losses = [v for v in losses if np.isfinite(v)]
        if losses:
            table.append((float(value), float(np.mean(losses)),
                          float(np.std(losses)), len(losses),
                          float(np.nanmean(cs)) if cs else np.nan))
    if not table:
        raise SystemExit(
            "REJECTED: no ridge candidate could be scored on any fold. Too few "
            "events to tune on; pin a value instead of asking for cv.")
    # a NEGATIVE log-likelihood, so the best candidate is the smallest
    chosen = min(table, key=lambda r: r[1])[0]
    return chosen, table


# ---- calibration, and the coefficients themselves --------------------------

def calibration_slope(s, time, event, cfg):
    """Cox coefficient on the model's own linear predictor in a NEW set.

    1.0 means the spread of predicted risk is right. Below 1 means the model
    is over-confident -- its high-risk patients are not as high-risk as it
    says; above 1 means it is under-confident.

    Deliberately unstandardised and unpenalised: standardising would rescale
    the very quantity being measured, and a ridge would shrink the slope
    toward zero and manufacture the appearance of over-confidence.
    """
    if not event.any() or np.std(s) < 1e-12:
        return np.nan
    o = np.argsort(-time)
    x, e = jnp.asarray(s[o]), jnp.asarray(event[o], float)
    loss = lambda b: cox_nll_scores(b * x, e)
    b = jnp.asarray(1.0)
    opt = optax.adam(0.05)
    state = opt.init(b)
    for _ in range(400):
        g = jax.grad(loss)(b)
        u, state = opt.update(g, state)
        b = optax.apply_updates(b, u)
    return float(b)


# Tangri 2011, exactly as spie.models.kfre applies them, and the unit each is
# stated in. Our design matrix is in raw units, so a fitted coefficient is
# multiplied by `scale` to be comparable: age enters published KFRE per DECADE
# and eGFR per 5 mL/min, and comparing a per-year coefficient against a
# per-decade one would look like a tenfold disagreement that is not there.
PUBLISHED = {
    "kfre4_refit": [("age", 10.0, -0.2201), ("sex (male)", 1.0, 0.2467),
                    ("egfr", 5.0, -0.5567), ("log uacr", 1.0, 0.4510)],
    "kfre8_refit": [("age", 10.0, -0.1992), ("sex (male)", 1.0, 0.1602),
                    ("egfr", 5.0, -0.4919), ("log uacr", 1.0, 0.3364),
                    ("Albumin_Serum", 1.0, -0.3441),
                    ("Phosphate_Serum", 1.0, 0.2604),
                    ("Calcium_Serum", 1.0, -0.2228),
                    ("Bicarbonate_Serum", 1.0, -0.07354)],
}


def coefficient_rows(arm, model):
    """Fitted coefficients beside the published ones, in published units."""
    spec = PUBLISHED[arm]
    beta = np.asarray(model["w"]) / np.asarray(model["sd"])
    if len(beta) != len(spec):
        raise SystemExit(
            f"REJECTED: {arm} fitted {len(beta)} coefficients but {len(spec)} "
            f"published ones are recorded. The design matrix and PUBLISHED "
            f"have drifted apart, and the table would pair the wrong columns.")
    return [dict(arm=arm, term=name, fitted=float(b * scale), published=pub,
                 ratio=float(b * scale / pub) if pub else np.nan)
            for (name, scale, pub), b in zip(spec, beta)]


# ---- metrics --------------------------------------------------------------
# c_index, auc_at, known_n, km_failure and linear_predictor now live in
# spie.evaluate.harness and are imported above. `score` composes them.

def empty_row():
    """The shape `score` returns for an arm that could score nobody."""
    row = dict(n=0, c_index=np.nan, auc_5yr=np.nan, n_5yr=0,
               slope=np.nan, citl_2yr=np.nan, citl_5yr=np.nan)
    for h in AUC_HORIZONS:
        row[f"auc_{h}yr"] = np.nan
        row[f"n_{h}yr"] = 0
    return row


def score(rank, p2, p5, time, event, cfg=None):
    """Metrics over the patients the arm could produce a number for.

    `rank[h]` IS THE SCORE THIS ARM RANKS PATIENTS BY AT h YEARS, one entry per
    horizon in `AUC_HORIZONS`, and it is a required argument rather than a
    keyword with a default so that an arm cannot forget to say. Twice this
    project has reported a two-year AUC computed on a five-year risk, and both
    times the mechanism was a caller choosing which array a horizon-named
    metric got. Here the caller states the whole mapping or gets a TypeError.

    `p2` and `p5` are PROBABILITIES and are a separate argument for a separate
    reason: calibration-in-the-large, the calibration slope and Brier read the
    value rather than the ordering, and only two horizons have a published
    baseline survival to be calibrated against. So the rank horizons are 1, 2
    and 3 and the value horizons are 2 and 5, and they are not the same set.

    The two coincide for a hazard-head arm, which passes its own risk at each
    horizon; `rank[2]` is then `p2` exactly. They do not coincide for KFRE,
    which has ONE ordering at every horizon -- both its published risks are
    monotone transforms of one linear predictor, Spearman exactly 1.000 across
    all four variants -- so it passes that linear predictor for all three. An
    AUROC is invariant to monotone transforms, so KFRE's 1- and 3-year columns
    are exact and need no baseline survival Tangri never published.

    `auc_5yr` is computed here and is on NO table: at five years the held-out
    75 is 25 cases against 13 controls. It is unambiguous in a way the others
    are not -- `p5` is the five-year risk, so the five-year AUC is the one
    horizon whose ranking cannot be mismatched -- and it stays as a diagnostic
    that reproduction notes compare across runs.
    """
    missing = set(AUC_HORIZONS) - set(rank)
    extra = set(rank) - set(AUC_HORIZONS)
    if missing or extra:
        raise ValueError(
            f"`rank` must hold exactly the reported AUROC horizons "
            f"{list(AUC_HORIZONS)}; got {sorted(rank)}"
            + (f", missing {sorted(missing)}" if missing else "")
            + (f", unexpected {sorted(extra)}" if extra else "")
            + ". A horizon with no ranking is a column this arm cannot fill, "
              "and one with a ranking nobody asked for is a column no table "
              "has a place for.")

    ok = np.isfinite(p2) & np.isfinite(p5)
    for h in AUC_HORIZONS:
        ok &= np.isfinite(np.asarray(rank[h], float))
    if not ok.any():
        return empty_row()
    t, e = time[ok], event[ok]
    row = dict(n=int(ok.sum()),
               c_index=c_index(p5[ok], t, e),
               auc_5yr=auc_at(p5[ok], t, e, 5), n_5yr=known_n(t, e, 5))
    for h in AUC_HORIZONS:
        # the horizon indexes the ranking AND the metric, in one expression, so
        # the two cannot drift apart in a later edit
        row[f"auc_{h}yr"] = auc_at(np.asarray(rank[h], float)[ok], t, e, h)
        # the denominator travels with the AUC or the column is a number whose
        # population is invisible: at five years it is 13 controls
        row[f"n_{h}yr"] = known_n(t, e, h)
    # calibration-in-the-large: mean predicted risk minus the KM failure
    # probability. Positive means the arm over-predicts.
    for years, p in ((2, p2[ok]), (5, p5[ok])):
        row[f"citl_{years}yr"] = float(np.mean(p) - km_failure(t, e, years * YEAR))
    row["slope"] = (calibration_slope(linear_predictor(p5[ok]), t, e, cfg)
                    if cfg is not None else np.nan)
    return row


def kfre_rank(p5):
    """A PUBLISHED KFRE's ordering, for every AUROC horizon, from its 5-year risk.

    For the published equations only. A refit Cox arm has a Breslow baseline
    and so has a real risk at every horizon -- `cox_risks` -- and uses it.

    ONE ORDERING, DELIBERATELY REPEATED. Tangri publishes a baseline survival
    at two years and five, so there is no KFRE *probability* at one or three --
    but the risk at every horizon is `1 - S0**exp(L)` for one L, which is
    monotone in L, so there is a KFRE *ordering* at every horizon and it is the
    same one. AUROC reads only the ordering.

    `linear_predictor` recovers L up to a constant by complementary log-log,
    and it clips both ends, which is what keeps this finite where a risk of
    exactly 0 or 1 would give +-inf and drop the patient out of `score`'s `ok`.

    This is also what makes the asymmetry in `tab:main` real rather than an
    artifact, and it is worth a sentence in the caption: KFRE's AUROC moves
    across the 1/2/3-year columns only because the case and control sets move,
    while a hazard-head arm re-ranks at each horizon -- Spearman between its
    2- and 5-year risks is 0.97 for the distilled students and 0.49 and 0.61
    for the direct ones.
    """
    lp = linear_predictor(np.asarray(p5, float))
    return {h: lp for h in AUC_HORIZONS}


def kfre_columns(p2, p5):
    """(rank, p2, p5) for a published KFRE arm: what `score` and `write` take."""
    return kfre_rank(p5), p2, p5


# ---- arms -----------------------------------------------------------------

def main():
    cfg = load_config("kfre", sys.argv[1:])
    out = ROOT / cfg.outdir
    out.mkdir(parents=True, exist_ok=True)
    S, fingerprint = row_sets(cfg)

    X = {s: {"kfre4_refit": design(d), "kfre8_refit": design(d, KFRE8_LABS)}
         for s, d in S.items()}
    # (rank, p2, p5) per arm from here down, which is what `score` and `write`
    # both take. The published arms rank by their linear predictor at every
    # horizon and the refits by their own risk at each -- see `kfre_rank` and
    # `cox_risks` -- so the difference between the two lives in this one place
    # instead of at the four call sites below.
    published = {s: {"kfre4": kfre_columns(kfre4_from(d, 2), kfre4_from(d, 5)),
                     "kfre8": kfre_columns(kfre8_from(d, 2), kfre8_from(d, 5))}
                 for s, d in S.items()}

    # one fit per refit arm, on every development row its covariates exist for
    dev = S["development"]
    tdev, edev = dev["time_days"].to_numpy(float), dev["event"].to_numpy(bool)
    refit = {}
    chosen = {}
    models = {}
    for arm in ("kfre4_refit", "kfre8_refit"):
        xtr = X["development"][arm]
        tr = np.isfinite(xtr).all(1)
        # per arm, because kfre8 fits twice the covariates on fewer rows and
        # there is no reason one value should suit both
        ridge, grid = choose_ridge(xtr[tr], tdev[tr], edev[tr], cfg)
        chosen[arm] = (ridge, grid)
        models[arm] = fit_model(xtr[tr], tdev[tr], edev[tr], cfg, ridge)
        for split, d in S.items():
            x = X[split][arm]
            ok = np.isfinite(x).all(1)
            # NaN wherever the covariates are missing, at every horizon, so a
            # patient this arm cannot score is absent from every column of it
            # rather than from some -- `score` intersects them and would
            # otherwise report a different population per column.
            full = {float(h): np.full(len(d), np.nan) for h in RISK_HORIZONS}
            fitted, _ = cox_risks(models[arm], x[ok])
            for h, v in fitted.items():
                full[h][ok] = v
            refit[arm, split] = (rank_of(full), full[2.0], full[5.0])

    rows = []
    for split, d in S.items():
        t = d["time_days"].to_numpy(float)
        e = d["event"].to_numpy(bool)
        site = site_of(d)
        arms = dict(published[split],
                    **{a: refit[a, split] for a in ("kfre4_refit", "kfre8_refit")})
        for arm, (rank, p2, p5) in arms.items():
            rows.append(dict(arm=arm, split=split, stratum="all",
                             **score(rank, p2, p5, t, e, cfg)))
            # A pooled C-index rewards a model that only learned to tell
            # Florida from Indiana. Reporting it per site is what separates
            # discrimination from a site effect, so it is computed wherever
            # the row set actually has both.
            if site is not None and len(set(site)) > 1:
                for value in sorted(set(site)):
                    m = site == value
                    rows.append(dict(arm=arm, split=split, stratum=value,
                                     **score({h: r[m] for h, r in rank.items()},
                                             p2[m], p5[m], t[m], e[m], cfg)))
            write(d, rank, p2, p5, out / f"predictions_{split}_{arm}.csv")

    coefs = pd.DataFrame([r for arm, m in models.items()
                          for r in coefficient_rows(arm, m)])
    coefs.to_csv(out / "kfre_coefficients.csv", index=False)

    table = pd.DataFrame(rows)
    table["ridge"] = table["arm"].map(lambda a: chosen.get(a, (cfg.ridge, ()))[0])
    table["source"] = cfg.source
    table["site"] = cfg.site if cfg.source == "refit" else "imaged"
    # the covariate window, so a merged table across windows can tell its rows
    # apart. `refit_table` overrides the window, and a literal path is recorded
    # as itself rather than as a window it may not correspond to.
    table["window"] = (str(cfg.refit_table) if cfg.refit_table
                       else str(cfg.refit_window))
    table["split_fingerprint"] = fingerprint or ""
    # Travels with the metrics, so a merged table cannot put an AKI-free row
    # beside a full-cohort one without the difference being visible in it. Same
    # for the G3a+ restriction, and it matters more there: the sensitivity
    # table is meant to be read beside the main one, every C-index in it is
    # expected to be LOWER, and a row that lost its provenance would read as a
    # regression rather than as a harder cohort.
    table["excluded_aki"] = bool(cfg.exclude_aki)
    table["g3_only"] = bool(cfg.g3_only)
    table.to_csv(out / "kfre_metrics.csv", index=False)
    report(table, cfg, out, chosen, fingerprint, coefs)


def write(d, rank, p2, p5, path):
    """One arm's per-patient columns: a ranking per AUROC horizon, and the two
    risks that are probabilities.

    TWO KINDS OF COLUMN, NAMED DIFFERENTLY ON PURPOSE. `risk_2yr` and
    `risk_5yr` are risks: calibration, calibration-in-the-large and Brier read
    their VALUES, and only those two horizons have a published baseline
    survival to be read against. `rank_1yr`, `rank_2yr` and `rank_3yr` are
    scores: only their ORDERING is ever read, by `auc_at`.

    So `rank_1yr` for KFRE is a linear predictor and not a probability, and
    calling it `risk_1yr` would be a one-year risk that KFRE cannot compute
    sitting in a column named as though it could. For a hazard-head arm
    `rank_2yr` and `risk_2yr` are the same numbers, and the duplication is the
    price of a consumer that never has to ask which arm wrote the file.

    `paired_bootstrap.risk_column` is the consumer. It maps `auc_Nyr` to
    `rank_Nyr` for the horizons written here -- `AUC_HORIZONS`, so 1, 2 and 3 --
    and `auc_5yr` to `risk_5yr`, because five years is a horizon with a real
    risk for every arm and so was never given a rank column of its own. That
    last mapping was wrong until 2026-08-14 and named `rank_5yr`; this
    docstring asserted the exception did not exist, which is why nobody found
    it by reading.
    """
    cols = {"patient_id": d["patient_id"]}
    cols.update({f"rank_{h}yr": rank[h] for h in AUC_HORIZONS})
    cols.update({"risk_2yr": p2, "risk_5yr": p5})
    pd.DataFrame(cols).to_csv(path, index=False)


def report(table, cfg, out, chosen=None, fingerprint=None, coefs=None):
    print(f"\nsource={cfg.source}  site={cfg.site}  ridge={cfg.ridge}  "
          f"steps={cfg.steps}  lr={cfg.lr}"
          f"{'  AKI-FREE COHORT' if cfg.exclude_aki else ''}")
    if fingerprint:
        print(f"internal split fingerprint {fingerprint}")
    for arm, (value, grid) in (chosen or {}).items():
        if not grid:
            continue
        print(f"\n{arm}: ridge chosen by {cfg.ridge_folds}-fold CV inside "
              f"development -> {value:g}  (held-out partial log-likelihood, "
              f"lower is better)")
        print(f"  {'ridge':>10}{'held-out PLL':>14}{'sd':>8}{'folds':>7}"
              f"{'C-index':>10}")
        for r, mean, sd, n, c in grid:
            mark = "  <-" if r == value else ""
            print(f"  {r:>10g}{mean:>14.4f}{sd:>8.4f}{n:>7}{c:>10.4f}{mark}")
        best = min(m for _, m, _, _, _ in grid)
        close = [f"{r:g}" for r, m, sd, _, _ in grid
                 if m - sd <= best and r != value]
        if close:
            print(f"  within one fold-sd of the winner: {', '.join(close)}")
        cs = [c for *_, c in grid if np.isfinite(c)]
        if cs:
            print(f"  C-index spread across the whole grid: {max(cs) - min(cs):.4f}"
                  f" -- which is why it is no longer the criterion")
    print(f"\n{'arm':<13}{'split':<13}{'site':<7}{'n':>7}{'C':>8}"
          f"{'AUC 2y':>9}{'n@2y':>8}{'AUC 5y':>9}{'n@5y':>8}"
          f"{'slope':>8}{'CITL 2y':>9}{'CITL 5y':>9}")
    for _, r in table.iterrows():
        print(f"{r.arm:<13}{r.split:<13}{r.stratum:<7}{r.n:>7,}{r.c_index:>8.3f}"
              f"{r.auc_2yr:>9.3f}{r.n_2yr:>8,}{r.auc_5yr:>9.3f}{r.n_5yr:>8,}"
              f"{r.slope:>8.2f}{r.citl_2yr:>+9.3f}{r.citl_5yr:>+9.3f}")
    print("\n`slope` is the calibration slope on this row set: 1.0 is right,"
          "\nbelow 1 is over-confident. `CITL` is mean predicted risk minus the"
          "\nKaplan-Meier failure probability, so positive means the arm predicts"
          "\nmore failure than happened. `n@2y`/`n@5y` are how many patients each"
          "\nAUC is actually computed over -- everyone censored before the horizon"
          "\nhas no known status at it and is in neither group.")
    print("\nC-index is over 5-year risk. The published arms are not fitted at all,"
          "\nso every one of their rows is honest; the refit arms' development row"
          "\nis in-sample and a diagnostic, not a result. n is the patients the arm"
          "\ncould score -- kfre8 loses whoever is missing one of the four labs.")
    if "other_site" in set(table["split"]):
        print("\nThe `other_site` rows are the external result: a different"
              "\nhospital, no row of which was available to the fit. `validation`"
              "\nis the same hospital and is not a substitute for it.")
    if "imaged" in set(table["split"]):
        print("\nThe `imaged` rows are the transfer result: those patients were"
              "\nexcluded from fitting entirely, so their number is what the model"
              "\ndoes on the population the paper is actually about.")
    if coefs is not None and len(coefs):
        print(f"\n{'arm':<13}{'term':<20}{'fitted':>10}{'published':>11}{'ratio':>8}")
        for _, r in coefs.iterrows():
            print(f"{r.arm:<13}{r.term:<20}{r.fitted:>10.4f}"
                  f"{r.published:>11.4f}{r.ratio:>8.2f}")
        print("\nCoefficients are in the published units -- age per decade, eGFR"
              "\nper 5 mL/min -- so `ratio` near 1 means our population weights"
              "\nthat predictor the way Tangri's did. A coefficient that flips"
              "\nsign is the finding worth chasing; one that is merely larger is"
              "\nusually the cohort being sicker, not the predictor behaving"
              "\ndifferently.")
    print(f"\nwrote {out / 'kfre_metrics.csv'}")
    print(f"wrote {out / 'kfre_coefficients.csv'}\n")


if __name__ == "__main__":
    main()
