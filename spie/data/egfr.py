"""One eGFR equation, so that `egfr` means the same thing at both sites.

The extracts report two eGFR columns, `EGFR` and `EGFR_EPI`, and neither is
computed by us -- both are lab-reported values mapped from OMOP measurement
concepts. Measured against race-free CKD-EPI 2021 recomputed from creatinine,
age and sex over the first 300,000 rows of each extract:

| column         |      n | mean(reported - recomputed) |  RMSE |
|----------------|--------|-----------------------------|-------|
| uf `EGFR`      | 75,320 |                       -0.20 |  2.90 |
| uf `EGFR_EPI`  |  3,475 |                       +8.39 | 11.19 |
| iu `EGFR`      | 66,169 |                       -0.50 | 10.52 |
| iu `EGFR_EPI`  | 83,147 |                       -1.00 |  6.64 |

So uf's `EGFR` already *is* CKD-EPI 2021 to within rounding, despite the
manifest mapping it to MDRD concepts -- the concept names do not describe what
the lab reported. iu is the dispersed site: its best column is centred but
scatters at RMSE 6.6, consistent with its manifest's six concepts mixing the
2021 equation, its pre-2021 race-stratified predecessor, and cystatin-C-based
estimates. A cystatin-C estimate is a different measurement, not a different
formula for the same one, so a mixed-site arm fitted on the reported column is
partly fitting the assay.

Recomputing removes that. It also costs nothing in coverage: `Creatinine_Standard`
is on more rows than either eGFR field at both sites.

`ckd_epi_2021` is a verbatim port of the function of the same name in the
sibling HistoCKD pipeline (`PathCKD/compute/repo_v4/data/processing/
build_cache.py`), which is where the recalculated eGFR the two projects have
been talking past each other about actually lives: it is computed there at cache
build time as `EGFR_CKDEPI2021` and has never been a column in any delivered
file. Keeping the port verbatim is deliberate -- the two projects should not
disagree about a patient's eGFR.

**This does not fix the anchor.** `CONFIRMED_CKD_STAGE`, which decides who is in
the G3+ cohort at all, is derived by the extractor from the *reported* columns
with `egfr_staging.preference: [EGFR_EPI, EGFR]`. At uf that preference selects
the worse of the two columns wherever the sparse one exists. Re-deriving the
anchor means reimplementing the extractor's confirmation rule (90-day minimum
separation, confirming measurement required, recovery resets the run, highest
confirmed stage to date) over the full longitudinal extract, which is a separate
and larger decision. Until then the anchor is site-inconsistent and the derived
covariate sits inside a cohort that was not selected with it.
"""

import numpy as np

# implausible eGFR outside this range -> treated as missing. Same bounds as the
# sibling pipeline's EGFR_CLIP, so an audit compares like with like.
CLIP = (0.0, 200.0)

DERIVED = "egfr_ckdepi2021"


def ckd_epi_2021(creatinine_mg_dl, age_years, is_male):
    """Race-free CKD-EPI (Inker et al., NEJM 2021), mL/min/1.73 m2.

    The 2009 equation's race coefficient is deliberately absent. Race is a social
    rather than a physiological variable, the 2021 refit is current guidance, and
    the extract's RACE_1/RACE_2 are a crude White/Black/everything-else-zero
    encoding that should not be load-bearing on the study's primary outcome.
    """
    kappa = np.where(is_male, 0.9, 0.7)
    alpha = np.where(is_male, -0.302, -0.241)
    ratio = creatinine_mg_dl / kappa
    return (
        142.0
        * np.minimum(ratio, 1.0) ** alpha
        * np.maximum(ratio, 1.0) ** -1.200
        * 0.9938**age_years
        * np.where(is_male, 1.0, 1.012)
    )


def derive(creatinine, age, sex):
    """The equation over three pandas Series, with the clip and NaN rules.

    `sex` is the extract's `GENDER`, where 1 is male -- straight from
    `p.gender_concept_id = 8507` in the extraction SQL. A missing creatinine,
    age or sex yields NaN, which is the correct "no eGFR here" rather than a
    number computed from a default.
    """
    scr = creatinine.to_numpy(dtype="float64")
    yrs = age.to_numpy(dtype="float64")
    male = sex.to_numpy(dtype="float64") == 1.0
    known_sex = np.isfinite(sex.to_numpy(dtype="float64"))
    with np.errstate(invalid="ignore", divide="ignore"):
        egfr = ckd_epi_2021(scr, yrs, male)
    egfr = np.where(np.isfinite(scr) & np.isfinite(yrs) & known_sex, egfr, np.nan)
    return np.where((egfr > CLIP[0]) & (egfr <= CLIP[1]), egfr, np.nan)
