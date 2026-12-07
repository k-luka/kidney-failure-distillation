"""An interval on a DIFFERENCE between two arms, on the same held-out biopsies.

    python -m spie.evaluate.paired_bootstrap
    python -m spie.evaluate.paired_bootstrap draws=20000 metric=c_index

WHY THIS EXISTS. The Results section says distillation improves the tissue arms
"drastically". The table behind that word reports two point estimates per
representation and no interval, so the sentence rests on 0.768 against 0.633
being a large number -- which it is, but "large" is the reader's judgement and
not a measurement. A reviewer's first question about a 75-row held-out set is
what a difference of 0.135 on it is worth, and the honest answer has an interval
in it.

WHY PAIRED. Both arms of every comparison score the IDENTICAL biopsies -- one
frozen split, drawn once at `cohort.seed` and filtered out of `data/labels.csv`
by every arm. So a resample draws one set of patients and scores both arms on
it, never two independent sets. `cohort()` enforces that by intersecting the row
sets of every arm in `PAIRS`, which is also why an arm scored on a narrower
population than the rest cannot be added to that tuple without pulling every
other comparison down to it -- see the note there.

**How much that is worth depends on the two arms and is measured, not assumed.**
The narrowing comes entirely from the correlation between the two arms' scores
across resamples: arms that make their mistakes on the same patients have a
difference with much lower variance than two independent draws, and arms that
share no error structure gain nothing from pairing. On a synthetic pair sharing
its signal the paired interval is about half the width; on one sharing none it
is the same width or wider. `tests/test_paired_bootstrap.py` asserts both halves
of that, and the correlation for each real comparison is printed beside its
interval so the reader can see which case they are in.

The general rule is worth stating because this project has now been wrong about
it in both directions: **the spread of two arms' individual scores is an upper
bound on the spread of their difference, not an estimate of it.** That is why
the seed asymmetry was overstated earlier today, and it is why an unpaired
bootstrap here would understate a real finding.

TWO THINGS ARE RESAMPLED, and for a while only one of them was. The held-out
biopsies, and the FITS. Holding the fits fixed answers "what if we had drawn a
different 75 biopsies" and leaves out "what if we had drawn different fits",
and on 2026-08-11 that omission was the difference between a result and no
result: morphometry's distilled-minus-direct difference had a fit-to-fit sd of
0.068 against a patient sd of 0.034 -- the fit component was the LARGER of the
two -- so its conditional interval read [0.025, 0.159] and the honest one
crossed zero. The tissue arms are the opposite case, fit sd 0.010 and 0.014
against patient sd 0.052 and 0.059, and they do not move. Both intervals are
reported: `lo`/`hi` carry both levels and are what the paper prints,
`lo_fixedfits`/`hi_fixedfits` hold the fits, and the gap between them is the
fit component made visible rather than asserted.

The fit resample is shared across arms exactly as the patient resample is. Fit
s of a direct arm and fit s of its distilled pair share an initialisation
stream and an inner early-stopping fold, so they are paired, and drawing fits
independently per arm would discard that and widen every difference for
nothing.

THE G3a+ ROWS ARE A SUBGROUP EVALUATION AND NOT THE `g3` STAGE. Both restrict
to the patients with a demonstrated eGFR below 60, and they are different
experiments:

  here            the SHIPPED models -- fitted on the whole development split
                  -- scored on the held-out biopsies that qualify. Nothing is
                  refitted, so the only thing that moves between the two
                  populations is who is scored.
  `run_g3`        every arm REFITTED on the restricted development split, around
                  130 biopsies rather than 220, and then scored on the same set.

Reporting either as "the G3a+ table" without saying which one is how a day was
spent arguing about a number. On 2026-08-11 the refit was read as a population
effect: morphometry's distilled-minus-direct AUROC gain was +0.099 on the full
cohort and -0.039 refitted on 127, which looked like the gain vanishing outside
KFRE's derivation population. Held to the same fits it is +0.078. The sign flip
was 81 training rows, not 13 patients.

So a caption saying the table exists to score inside KFRE's derivation
population is describing THIS, because that is a statement about who is scored.
The refit answers what happens when the training set is also cut, which is a
training-size sensitivity and is worth reporting under that name.

`full - g3a_subgroup` is the population effect with the fits held: both
populations are scored from the same draw of patients, so the 62 in a resample
are the members of that resample which qualify, and the difference is paired at
the patient level rather than being two intervals compared by eye. It exists
because "consistent in sign across three fits" is not evidence about patients:
both populations are scored with the SAME fits, so the fit term cancels out of
that comparison by construction and consistency across seeds is what you would
expect whether or not the drop is bigger than patient noise.

WHAT IT STILL DOES NOT DO. Neither level says anything about a different
cohort, a different site, or a different set of 296 biopsies to split. The
subgroup rows say nothing about a model FITTED on that population -- that is
the refit, and it is not in this file.

THE INTERVAL IS AROUND THE NUMBER ON THE TABLE, which took two attempts to get
right and is the subtlest thing in this file. **The mean of three C-indices is
not the C-index of the mean risk.** The `predictions_validation_*.csv` files
carry the mean over fit seeds of each patient's risk -- one ensembled risk
column -- and scoring that gives a *different and systematically higher* number
than the table's, because averaging three models' risks is itself a fourth and
better model. On the slide arms it was 0.777 against the table's 0.766 and 0.652
against 0.633, so the first version of this module printed an interval on a
difference of 0.125 beside a table reporting 0.133.

An interval has to bound the estimator that is reported, so every arm here is
scored the way `tab:main` scores it: within each resample, each fit seed is
scored on the resampled patients and the seeds are averaged. The per-seed risks
are on disk -- `mlp_predictions_*.csv` and `student_predictions_*.csv` -- so
this costs three passes rather than a refit. The ensembled number is computed
too and printed beside it, because it is what the figures draw and the gap
between the two is a real fact about ensembling rather than an error.

BOOTSTRAPPING A C-INDEX IS NOT BOOTSTRAPPING A MEAN. A resample that happens to
draw few events has few usable pairs, and one that draws none has none at all,
so `c_index` returns NaN. Those draws are counted and reported rather than
dropped quietly: an interval computed over 9,600 of 10,000 draws is a different
object from one computed over all of them, and the count is how a reader tells.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from spie.config import LABELS, ROOT, load_config
from spie.data.dataloader import G3_EGFR, g3_rows
from spie.evaluate import harness as H
from spie.models.kfre import load_labels, one_per_patient

# The comparisons the paper's claims rest on, as (label, arm, baseline).
#
# Every one is WITHIN a representation, which is deliberate and is the same
# discipline `tab:main`'s caption states: a difference taken across
# representations would carry the two arms' fit-set gap inside it. Taken within
# one, the fit set is identical on both sides and cancels.
#
# THE FOUR MORPHOMETRY PAIRS AND ALL THREE CONTRASTS WERE REMOVED ON
# 2026-08-13, with the morphometry rows, and removing them here is
# NOT cosmetic. `cohort()` below intersects the row sets of every arm named in
# this tuple, once, for all comparisons -- so a single morphometry arm left in
# this list holds every OTHER comparison down to the morphometry-carrying
# subset of the held-out split. With `common_rows: false` in the configs, that
# would have silently produced exactly the numbers this run exists to replace.
# Re-adding a morphometry pair therefore means re-deciding the config flag too;
# `test_the_bootstrap_arms_and_the_config_flag_agree` holds the two together.
PAIRS = (
    ("slide embedding, distilled - direct",
     "student_distil_wsi", "student_direct_wsi"),
    ("tiles, distilled - direct",
     "student_distil_tiles", "student_direct_tiles"),
    # The standing comparator, for the sentence about substituting for KFRE
    # rather than the one about distillation.
    ("tiles distilled - KFRE-4", "student_distil_tiles", "kfre4"),
    ("slide distilled - KFRE-4", "student_distil_wsi", "kfre4"),
)

# Every arm named above, once.
ARMS_OF_PAIRS = tuple(sorted({a for _, arm, base in PAIRS for a in (arm, base)}))

# ARMS THAT GET AN INTERVAL BUT NO COMPARISON (2026-08-13). The main
# table carries a CI beside every row, and Clinical is a row of it while being
# in no comparison the paper makes -- it is a baseline, not a distillation pair.
# Naming it here rather than inventing a PAIR for it keeps "what the paper
# compares" and "what the paper tabulates" separate, which they are.
#
# ANYTHING ADDED HERE JOINS THE ROW-SET INTERSECTION in `cohort()`, exactly as a
# PAIR arm does, and that is deliberate: an arm whose interval is printed in the
# same table must have been scored on the same patients as the rest of it. The
# cost is the same trap -- an arm on a narrower population silently pulls every
# comparison down to it -- so an addition here needs its `n_scored` checked
# against the others, which `test_every_tabulated_arm_is_on_the_shared_row_set`
# does for the run rather than in the abstract.
#
# `teacher_applied` IS ABSENT AND CANNOT BE ADDED FROM THE FILES ON DISK. It is
# a row of the main table, but no stage writes its per-patient validation risks:
# it appears inside `student_*.csv` as an already-scored arm. Giving it an
# interval means `eval_student` writing that file and the student stage running
# again -- which regenerates the teacher checkpoint, and that is not
# reproducible on this GPU, so the four tissue rows would move too. That is a
# decision about the table, not a gap to quietly paper over.
ARMS_TABULATED_ONLY = ("mlp_clinical_both",)

ARMS = tuple(dict.fromkeys(ARMS_OF_PAIRS + ARMS_TABULATED_ONLY))

# A CONTRAST IS A DIFFERENCE OF TWO PAIRS' GAINS, and it needs its own interval
# or it is being asserted from two intervals that overlap zero differently.
#
# EMPTY SINCE 2026-08-13. All three contrasts were tissue-gain minus
# morphometry-gain, or one morphometry width's gain minus the other's, so
# cutting the morphometry rows cuts every one of them. The mechanism stays --
# `effect_rows` and the loop over this tuple are untouched -- because the next
# difference-of-differences the paper wants is one line here.
#
# The history is worth keeping: this comment used to state, in capitals, that
# the paper's claim WAS that distillation buys the foundation-model
# representations something and hand-engineered morphometry nothing. That came
# from a morphometry gain of -0.004 which was one seed and an error, and the
# line survived three edits to this file after the result died, because a
# comment asserting a result is not checked by anything. Nothing in this file
# should say which way a comparison will come out.
CONTRASTS = ()

# ALL FOUR HORIZONS SINCE 2026-08-14, because `tab:distil` now prints the
# five-year row and a table the repo cannot regenerate is worse than a table
# with more rows in it. Reviewer Jing asked whether the AUROC gains are as
# reliable as the C gain; they are not, and showing that is the answer, so the
# rows are in the paper and therefore have to be in the committed output.
#
# THE MEASUREMENT THAT ARGUED AGAINST auc_5yr STANDS, and is the reason the
# caption gives a denominator per row. On the held-out 76 a five-year AUC is 26
# cases against THIRTEEN CONTROLS: median follow-up is 1.69 years, so 37
# patients are censored before the horizon and enter neither group. C over the
# same patients uses 1,363 usable pairs; that AUC uses 338. Its interval is
# correspondingly the widest in the table, which is a fact about follow-up and
# not about the estimator -- and a reader who sees the width without the
# denominator will blame the test. One year is 15 cases against 53 controls and
# three years 24 against 21, so those two are on firmer ground than five.
#
# THE MULTIPLICITY COST IS REAL AND UNPAID: each population now carries 28
# comparisons where it carried 14. Nothing here corrects for it. That is
# defensible only because no AUROC row clears zero -- the paper's claim rests
# on C, and these rows exist to show the reader what does not separate rather
# than to add a claim. If an AUROC row is ever argued FROM, the family needs
# handling first.
#
# `risk_column` had to be fixed in the same commit: it mapped `auc_5yr` to
# `rank_5yr`, a column no stage writes, so this tuple could not simply be
# widened. See its docstring.
METRICS = ("c_index", "auc_1yr", "auc_2yr", "auc_3yr", "auc_5yr")

# The two populations every comparison above is reported on, and the difference
# between them. `full` is the frozen held-out set; `g3a_subgroup` is the part of
# it with a demonstrated eGFR below 60, scored by the SAME fits -- see the
# module docstring for why that is not the `g3` stage.
FULL = "full"
SUBGROUP = "g3a_subgroup"
POPULATION_EFFECT = f"{FULL} - {SUBGROUP}"

# The arms that are not fitted on biopsies and so genuinely have no fit seeds.
# Every OTHER arm is fitted, which makes a missing per-seed file for it a stale
# output directory rather than an arm without seeds -- and the two look
# identical from here. So this module stops rather than scoring a three-fit arm
# as one fit and printing an interval that claims to be the table's estimator.
UNFITTED = ("kfre4", "kfre8", "kfre4_refit", "kfre8_refit", "teacher_applied")


def score(risk, time, event, metric):
    """One metric of one arm on one row set. `H` and not a second copy.

    The horizon is PARSED OUT OF THE METRIC NAME rather than listed per
    metric, so `auc_3yr` cannot be dispatched to a four-year AUC by a typo in
    a branch nobody reads. `risk_column` picks the column by the same parse.
    """
    if metric == "c_index":
        return H.c_index(risk, time, event)
    if metric.startswith("auc_") and metric.endswith("yr"):
        return H.auc_at(risk, time, event, int(metric[4:-2]))
    raise SystemExit(f"unknown metric {metric!r}; one of {METRICS}")


def predictions(arm, outdir):
    """One arm's per-patient validation risks, indexed by patient.

    The same file `figures.py` reads and `eval_kfre`, `eval_mlp` and
    `eval_student` all write -- `patient_id`, a `rank_Nyr` per AUROC horizon,
    and `risk_2yr` and `risk_5yr`. Reading the metrics tables instead would
    mean reading a number someone had already aggregated; this reads the
    per-patient scores the aggregate came from, which is the only thing a
    bootstrap can resample.
    """
    path = Path(outdir) / f"predictions_validation_{arm}.csv"
    if not path.exists():
        raise SystemExit(
            f"no predictions for {arm!r} at {path}. Run the stage that writes "
            f"it first -- student for the tissue arms, naive and student for "
            f"morphometry, kfre for kfre4.")
    d = pd.read_csv(path)
    if d.patient_id.duplicated().any():
        raise SystemExit(
            f"REFUSING TO RESAMPLE {path}: it has repeated patient_ids, so a "
            f"resample would draw one patient's two biopsies as independent "
            f"rows. Decide which biopsy the comparison is on before bootstrapping.")
    return d.set_index("patient_id")


def per_seed_predictions(arm, outdir):
    """One arm's validation risks at EACH fit seed, or None if it has no seeds.

    `eval_mlp` and `eval_student` both write their unaveraged per-seed risks
    beside the averaged file, for exactly this: the table's number is the mean
    of the per-seed C-indices and nothing else on disk can reconstruct it.
    KFRE-4 is not fitted and has no seeds, which is what None means -- not a
    missing file, and the caller treats it as a single arm rather than
    substituting the averaged file for a seed it does not have. A FITTED arm
    with no per-seed file stops the run: see `UNFITTED`.
    """
    out = Path(outdir)

    def by_seed(d, path):
        groups = {}
        for seed, g in d.groupby("seed"):
            g = g.set_index("patient_id")
            if g.index.duplicated().any():
                raise SystemExit(
                    f"REFUSING TO RESAMPLE {path}: seed {seed} has repeated "
                    f"patient_ids, so a resample would draw one patient's two "
                    f"biopsies as independent rows.")
            groups[int(seed)] = g
        return groups

    path = out / f"mlp_predictions_{arm}.csv"
    if path.exists():
        d = pd.read_csv(path)
        return by_seed(d[d["split"] == "validation"], path)

    # `student_predictions_<rep>.csv` holds both arms of a representation in one
    # file, keyed by an `arm` column without the representation suffix, so
    # `student_distil_wsi` is `student_distil` inside `..._wsi.csv`.
    for rep in ("wsi", "tiles"):
        if not arm.endswith(f"_{rep}"):
            continue
        path = out / f"student_predictions_{rep}.csv"
        if not path.exists():
            continue
        d = pd.read_csv(path)
        d = d[(d["split"] == "validation") & (d["arm"] == arm[: -len(rep) - 1])]
        if not len(d):
            raise SystemExit(
                f"{path} exists but has no validation rows for {arm!r}. Its "
                f"arms are {sorted(pd.read_csv(path)['arm'].unique())}.")
        return by_seed(d, path)

    if arm in UNFITTED:
        return None
    raise SystemExit(
        f"{arm!r} is fitted, so it has fit seeds, but neither "
        f"{out / f'mlp_predictions_{arm}.csv'} nor a student_predictions_*.csv "
        f"carrying it exists. That is a stale or partial output directory, not "
        f"an arm without seeds -- rerun the stage that fits it. Scoring it from "
        f"the seed-averaged file instead would put an ensemble's number under "
        f"an interval labelled as the table's.")


def risk_column(metric):
    """Which column a metric is computed on, and it is not one column for all.

    `auc_Nyr` ranks patients at N years and reads `rank_Nyr` for the horizons
    a ranking is WRITTEN at, which is `H.AUC_HORIZONS` -- 1, 2 and 3. Five is
    the exception, and it is the producers' shape rather than a special case
    invented here: every arm has a real five-year risk, KFRE included, because
    Tangri publishes a baseline survival there, so no separate ranking column
    was ever needed and none is written. The five-year risk IS the five-year
    ordering.

    That exception was missing until 2026-08-14 and this returned `rank_5yr`,
    a column no stage has ever emitted. It was unreachable while `METRICS` held
    only `c_index` and `auc_2yr`, so nothing failed -- the mapping was wrong
    and dead at the same time, which is why the comment above METRICS claimed
    adding `auc_5yr` back was "one word". It was one word plus this line, and
    without it the stage dies on `KeyError: 'rank_5yr'`.

    The orderings genuinely differ between horizons:
    the hazard head emits a conditional hazard per half-year bin, so a patient
    with a steep early profile can outrank another at two years and fall
    behind by five. Spearman between an arm's 2- and 5-year risks is 0.97 for
    the distilled students and 0.49 and 0.61 for the direct ones -- these are
    not monotone transforms of each other.

    A `rank_Nyr` column is a SCORE and not a risk, which is why it is not
    called `risk_Nyr`. For a hazard-head arm it is exactly that arm's risk at
    N years. For KFRE it is the published linear predictor, at every horizon,
    because Tangri publishes a baseline survival at two years and five and so
    KFRE has no one- or three-year risk to rank by -- only an ordering, which
    is all an AUROC reads. `eval_kfre.write` is the producer.

    This module used to read `risk_5yr` and score all three metrics from it.
    `c_index` was unaffected -- both this and the reporting modules rank on the
    five-year risk, so it agreed to sixteen digits, which is what made the
    defect look like nothing. `auc_2yr` was wrong by about 0.04: measured on
    the morphometry rows, the modules print 0.630 and 0.730 where this printed
    0.590 and 0.686. Every auc_2yr interval written before 2026-08-11 was an
    interval on the two-year AUC of the five-year risk.
    """
    if metric.startswith("auc_") and metric.endswith("yr"):
        h = int(metric[4:-2])
        if h in H.AUC_HORIZONS:
            return f"rank_{h}yr"
        if h == 5:
            return "risk_5yr"
        # NOT a fallback to the five-year risk. A horizon with neither a rank
        # column nor a published baseline has no ordering of its own here, and
        # ranking it on a neighbouring horizon's is exactly the defect the
        # paragraph above records -- an auc_2yr computed off risk_5yr, wrong by
        # 0.04 and plausible enough to survive.
        raise SystemExit(
            f"no ranking column for {metric!r}. Arms write a rank at "
            f"{H.AUC_HORIZONS} years and a risk at 2 and 5; a {h}-year AUROC "
            f"would have to borrow another horizon's ordering.")
    return "risk_5yr"


def n_used(metric, time, event):
    """How many patients the metric is computed over, which is not `n_scored`.

    `n_scored` is the size of the row set -- 76, the same for every row of a
    population, because that is what the arms were intersected down to. An
    AUROC at a horizon is computed over far fewer: anyone censored before it
    has no known status at it and is neither a case nor a control, so the
    five-year row rests on 39 of the 76 and the two-year row on 56.

    THIS EXISTS BECAUSE THE CAPTION NEEDS IT. `tab:distil` prints a denominator
    per row -- without one a reader sees the five-year interval, sees it is the
    widest in the table, and concludes the test is at fault rather than that
    median follow-up is 1.69 years. Those three numbers were measured by hand
    on 2026-08-14 and were nowhere in the output, so a table the repo can
    regenerate had a caption it could not. Reading `n_scored` for them gives 76
    three times, which is wrong and looks right.

    `H.known_n` and not a second count, so this cannot disagree with the
    denominator `auc_at` actually used.
    """
    if metric.startswith("auc_") and metric.endswith("yr"):
        return H.known_n(time, event, int(metric[4:-2]))
    return int(len(time))


def subgroup_mask(shared, announce=True):
    """Which of `shared` are G3a+, from `g3_rows` and not from a second filter.

    The cohort restriction is defined once, in `dataloader.g3_rows`, and the
    `g3` stage and this module have to mean the identical set of patients by it
    or a difference between the two populations is partly a difference between
    two definitions of the population. So this imports it rather than reading
    `egfr < 60` off labels.csv a second time -- including the part that is easy
    to get wrong on a re-derivation, that a patient with no eGFR at all is
    excluded because the rule cannot be SHOWN to hold for them, not because
    they are known to be above the threshold.

    `g3_rows` keys on `patient_id` as a string and `shared` carries whatever
    dtype the label frame has, so the two are compared as strings and the count
    is checked. A dtype mismatch selects nothing and would otherwise show up as
    a subgroup interval on an empty row set rather than as an error.
    """
    keep = g3_rows()
    mask = np.array([str(p) in keep for p in shared], dtype=bool)
    if not mask.any() or mask.all():
        raise SystemExit(
            f"the G3a+ subgroup is {int(mask.sum())} of {len(shared)} held-out "
            f"patients, which is not a subgroup. `g3_rows` returned "
            f"{len(keep)} patient_ids and the held-out index is "
            f"{shared.dtype}; if those are the same patients under two dtypes "
            f"this comparison is silently empty.")
    if announce:
        print(f"{int(mask.sum())} of {len(shared)} held-out patients have a "
              f"demonstrated eGFR below {G3_EGFR:g} and make up the "
              f"{SUBGROUP} population. The other {int((~mask).sum())} are "
              f"scored only in `{FULL}`.")
    return mask


def cohort(arms, outdir, column="risk_5yr", announce=True):
    """(time, event, {arm: [risk per seed]}, {arm: mean risk}) over shared rows.

    Restricted to the patients EVERY arm scored, and the count of anyone dropped
    is printed, for the reason `figures.cohort` gives: a difference between two
    arms computed on two row sets is not a difference between two arms.

    Two risk views come back because the module reports two numbers. The per-seed
    list is what the interval is computed on, because it is what the table
    reports; the mean risk is the ensembled column the figures draw.

    `column` is the horizon's risk -- see `risk_column`. It is a parameter
    rather than a constant because scoring a two-year AUC on the five-year
    risk is a silent error: it returns a plausible number for the wrong
    ordering.
    """
    lab = one_per_patient(load_labels(LABELS))
    lab = lab[lab["split"] == "validation"].set_index("patient_id")

    loaded = {a: predictions(a, outdir) for a in arms}
    seeded = {a: per_seed_predictions(a, outdir) for a in arms}
    shared = lab.index
    for a, d in loaded.items():
        shared = shared.intersection(d.index)
        for g in (seeded[a] or {}).values():
            shared = shared.intersection(g.index)
    dropped = len(lab) - len(shared)
    if dropped and announce:
        print(f"{dropped} of {len(lab)} held-out patients are not scored by "
              f"every arm and are left out of every comparison below")
    if not len(shared):
        raise SystemExit("no patient is scored by every arm")

    time = lab.loc[shared, "time_days"].to_numpy(float)
    event = lab.loc[shared, "event"].to_numpy(bool)
    mean_risk = {a: d.loc[shared, column].to_numpy(float)
                 for a, d in loaded.items()}
    seed_risk = {}
    for a in arms:
        if seeded[a] is None:
            seed_risk[a] = [mean_risk[a]]
        else:
            seed_risk[a] = [g.loc[shared, column].to_numpy(float)
                            for _, g in sorted(seeded[a].items())]
    return shared, time, event, seed_risk, mean_risk


def draw_indices(n, draws, seed):
    """`draws` resamples of `n` row indices, with replacement. One array.

    Drawn ONCE and reused for every arm, every pair and every metric, which is
    what makes the comparisons paired and also what makes two runs of this
    module comparable. Generating them per pair would leave each pair a slightly
    different experiment and the contrasts below would be differences between
    two different resamplings.
    """
    return np.random.default_rng(seed).integers(0, n, size=(draws, n))


def per_draw(risk, time, event, idx, metric, keep=None):
    """One FIT's metric on every resample. NaN where the draw cannot support it.

    `keep` is a boolean mask over the ROWS, and it is applied INSIDE each draw:
    a resample is one draw of patients, and the subgroup number is that draw's
    qualifying members. So the subgroup's size varies from draw to draw, which
    is correct and is the point -- it carries the uncertainty in which patients
    are in the subgroup as well as in how they are ranked.

    Resampling the subgroup separately instead would be an unpaired comparison
    between two populations that are nested, and the difference between the two
    would be much wider than it is. `tests/test_paired_bootstrap.py` pins that
    by masking everything in: a subgroup that is the whole set must give a
    difference of exactly zero on every draw, which only holds if both
    populations read the same draw.
    """
    out = np.empty(len(idx))
    for b, rows in enumerate(idx):
        if keep is not None:
            rows = rows[keep[rows]]
            if len(rows) < 2:
                out[b] = np.nan
                continue
        out[b] = score(risk[rows], time[rows], event[rows], metric)
    return out


def score_arm(risks, time, event, metric):
    """An arm's metric: the MEAN OVER FIT SEEDS of the per-seed metric.

    Not `score(mean(risks), ...)`, which is the metric of an ensemble of the
    seeds and a different, higher number. This is the estimator `tab:main`
    reports, so it is the estimator the interval has to be around.
    """
    return float(np.mean([score(r, time, event, metric) for r in risks]))


def per_fit_draws(risks, time, event, idx, metric, keep=None):
    """(fits x draws) — every fit's metric on every patient resample.

    The matrix both levels are built from, computed once per arm so that adding
    the second level costs indexing rather than another pass over the draws.
    `keep` restricts each draw to a subgroup; see `per_draw`.
    """
    return np.stack([per_draw(r, time, event, idx, metric, keep) for r in risks])


def per_draw_arm(mat, seed_idx=None):
    """One arm's statistic on every resample, from `per_fit_draws`.

    With `seed_idx` None this averages ALL fits inside each patient resample,
    which is the estimator the table reports held over the fits we actually
    drew. The interval that comes out is then CONDITIONAL on those fits: it
    answers "another 75 biopsies", not "another 75 biopsies and another set of
    fits". At three seeds that mattered — morphometry's fit-to-fit sd was 0.068
    against a patient sd of 0.034, so the conditional interval was about half
    the width of the honest one and it was the row the paper rested on.

    With `seed_idx`, shape (draws, fits), each draw also resamples the FITS with
    replacement, so the interval carries both components. A one-fit arm ignores
    it: KFRE-4 is published weights and has no fit variation to resample.

    THE SAME `seed_idx` MUST BE PASSED TO BOTH ARMS OF A COMPARISON, for the
    reason the patient resample is shared — fit s of `student_direct` and fit s
    of `student_distil` share an initialisation stream and an inner fold, so
    they are paired, and drawing fits independently per arm would throw that
    pairing away and widen every difference for no reason.
    """
    if seed_idx is None or len(mat) == 1:
        return mat.mean(axis=0)
    return mat[seed_idx, np.arange(mat.shape[1])[:, None]].mean(axis=1)


def draw_seed_indices(n_fits, draws, seed):
    """`draws` resamples of `n_fits` fit indices, with replacement.

    Drawn once and shared by every arm and every metric, exactly as the patient
    indices are, and from a stream offset off the patient seed so the two levels
    are not the same numbers used twice.

    A single fit resamples to itself, which is correct and not a special case
    worth branching on: the bootstrap of one number is that number.
    """
    return np.random.default_rng(seed + 1).integers(0, n_fits,
                                                    size=(draws, n_fits))


def interval(values, level=0.95):
    """Percentile interval, and the count it was computed over.

    `values` are the per-draw differences. NaN draws are excluded and counted:
    the bootstrap of a C-index has draws where the statistic does not exist, and
    an interval that silently spans fewer draws than it claims is worse than one
    that says so.
    """
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    kept = v[ok]
    lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
    if len(kept) < 2:
        return dict(mean=np.nan, lo=np.nan, hi=np.nan, draws=int(ok.sum()),
                    undefined=int((~ok).sum()), p_le_zero=np.nan)
    return dict(mean=float(kept.mean()),
                lo=float(np.quantile(kept, lo_q)),
                hi=float(np.quantile(kept, hi_q)),
                draws=int(ok.sum()), undefined=int((~ok).sum()),
                # the share of resamples in which the difference reverses sign.
                # NOT a p-value: it is one-sided, it is a bootstrap proportion,
                # and it is reported because "the interval excludes zero" and
                # "no resample crossed zero" are different statements.
                p_le_zero=float((kept <= 0).mean()))


def fixed_only(values, level=0.95):
    """The conditional interval, under names that say what it conditions on.

    Reported beside the two-level one rather than instead of it, because the gap
    between them IS the fit component and a reader should be able to see its
    size rather than take on trust that resampling the fits mattered.
    """
    r = interval(values, level)
    return {"lo_fixedfits": r["lo"], "hi_fixedfits": r["hi"]}


def population_rows(arms, risk, mean_risk, time, event, idx, sidx, metric,
                    nseed, level, population, keep=None):
    """Every PAIR and CONTRAST on one population.

    Returns `(rows, diffs, fixed_diffs, arm_rows)`.

    Factored out so the full set and the G3a+ subgroup go through the identical
    code path with nothing between them but `keep`. The per-draw difference
    arrays come back beside the rows because the population effect is built
    from them: it is a difference of two things measured on the SAME draws, so
    it cannot be assembled from the two intervals afterwards.

    `arm_rows` is ONE ARM'S OWN INTERVAL, added 2026-08-13 at a co-author's ask so
    the main table can carry a CI beside each arm's C. It is the same draws and
    the same estimator as everything else here -- `curves[a]` before any
    subtraction -- so it costs nothing extra to compute and cannot disagree with
    the pair rows about what an arm scored.

    **AN ARM'S INTERVAL IS NOT THE TEST, and the two files exist separately so
    that a caption has to choose.** Whether two arms differ is `PAIRS`, whose
    interval is on the DIFFERENCE and is paired: both arms score the identical
    biopsies and their scores co-move across resamples -- `corr_across_draws` is
    0.35 to 0.66 on this run -- so the difference has materially lower variance
    than two independent draws. Reading significance off whether two per-arm
    intervals overlap discards that pairing and is the weaker, and frequently
    wrong, comparison. It is also the reason this module was written.
    """
    rows_of = lambda v: v if keep is None else v[keep]
    t, e = rows_of(time), rows_of(event)
    mats = {a: per_fit_draws(risk[a], time, event, idx, metric, keep)
            for a in arms}
    curves = {a: per_draw_arm(mats[a], sidx) for a in arms}
    fixed = {a: per_draw_arm(mats[a]) for a in arms}
    points = {a: score_arm([rows_of(r) for r in risk[a]], t, e, metric)
              for a in arms}
    ensembled = {a: score(rows_of(mean_risk[a]), t, e, metric) for a in arms}

    arm_rows = [dict(arm=a, metric=metric, population=population,
                     point=points[a], point_ensembled=ensembled[a],
                     fits=nseed[a], n_scored=int(len(t)), n_used=n_used(metric, t, e),
                     **interval(curves[a], level),
                     **fixed_only(fixed[a], level))
                for a in arms]

    diffs, fixed_diffs, rows = {}, {}, []
    for label, arm, base in PAIRS:
        diffs[label] = curves[arm] - curves[base]
        fixed_diffs[label] = fixed[arm] - fixed[base]
        # how much the two arms co-move across resamples. This is what the
        # pairing buys, and it is printed rather than assumed: at a
        # correlation near zero the paired interval is no tighter than an
        # unpaired one, and a reader should be able to see which case a row
        # is rather than take "paired" on trust.
        ok = np.isfinite(curves[arm]) & np.isfinite(curves[base])
        corr = (float(np.corrcoef(curves[arm][ok], curves[base][ok])[0, 1])
                if ok.sum() > 2 else np.nan)
        rows.append(dict(comparison=label, metric=metric, population=population,
                         point=points[arm] - points[base],
                         arm=arm, baseline=base,
                         point_arm=points[arm], point_baseline=points[base],
                         fits_arm=nseed[arm], fits_baseline=nseed[base],
                         n_scored=int(len(t)), n_used=n_used(metric, t, e),
                         point_ensembled=ensembled[arm] - ensembled[base],
                         corr_across_draws=corr,
                         **interval(diffs[label], level),
                         **fixed_only(fixed_diffs[label], level)))
    for label, a, b in CONTRASTS:
        by_label = {r["comparison"]: r for r in rows}
        rows.append(dict(comparison=label, metric=metric, population=population,
                         point=by_label[a]["point"] - by_label[b]["point"],
                         arm=a, baseline=b,
                         point_arm=np.nan, point_baseline=np.nan,
                         fits_arm=np.nan, fits_baseline=np.nan,
                         n_scored=int(len(t)), n_used=n_used(metric, t, e),
                         point_ensembled=(by_label[a]["point_ensembled"]
                                          - by_label[b]["point_ensembled"]),
                         corr_across_draws=np.nan,
                         **interval(diffs[a] - diffs[b], level),
                         **fixed_only(fixed_diffs[a] - fixed_diffs[b], level)))
    return rows, diffs, fixed_diffs, arm_rows


def effect_rows(full, sub, metric, level):
    """The POPULATION effect: every comparison's `full` minus its subgroup one.

    `full` and `sub` are what `population_rows` returned on the two populations,
    and both were computed from the SAME patient draws --
    so subtracting the per-draw arrays gives a difference that is paired at the
    patient level, which is the only way to put an interval on it. Subtracting
    the two published intervals instead would be comparing two intervals by eye,
    which is the error this module exists to stop.

    `corr_across_draws` here is between the two POPULATIONS' differences rather
    than between two arms: the 62 are nested in the 75, so the two move together
    and the effect's interval is far narrower than either of theirs. That number
    is what says so.
    """
    (f_rows, f_diffs, f_fixed, _), (s_rows, s_diffs, s_fixed, _) = full, sub
    by_f = {r["comparison"]: r for r in f_rows}
    by_s = {r["comparison"]: r for r in s_rows}
    out = []
    for label in [r["comparison"] for r in f_rows]:
        if label in f_diffs:
            d = f_diffs[label] - s_diffs[label]
            fd = f_fixed[label] - s_fixed[label]
            ok = np.isfinite(f_diffs[label]) & np.isfinite(s_diffs[label])
            corr = (float(np.corrcoef(f_diffs[label][ok],
                                      s_diffs[label][ok])[0, 1])
                    if ok.sum() > 2 else np.nan)
        else:
            # a CONTRAST: assembled from its two pairs on each population, so
            # its effect is the difference of their effects and is built the
            # same way the contrast itself is.
            a, b = by_f[label]["arm"], by_f[label]["baseline"]
            d = (f_diffs[a] - s_diffs[a]) - (f_diffs[b] - s_diffs[b])
            fd = (f_fixed[a] - s_fixed[a]) - (f_fixed[b] - s_fixed[b])
            corr = np.nan
        out.append(dict(comparison=label, metric=metric,
                        population=POPULATION_EFFECT,
                        point=by_f[label]["point"] - by_s[label]["point"],
                        arm=by_f[label]["arm"], baseline=by_f[label]["baseline"],
                        point_arm=np.nan, point_baseline=np.nan,
                        fits_arm=np.nan, fits_baseline=np.nan,
                        n_scored=by_f[label]["n_scored"] - by_s[label]["n_scored"],
                        n_used=by_f[label]["n_used"] - by_s[label]["n_used"],
                        point_ensembled=(by_f[label]["point_ensembled"]
                                         - by_s[label]["point_ensembled"]),
                        corr_across_draws=corr,
                        **interval(d, level),
                        **fixed_only(fd, level)))
    return out


def report(rows, metric, population):
    print(f"\n{metric} -- {population}")
    print(f"  {'comparison':<38}{'point':>8}{'lo':>8}{'hi':>8}"
          f"{'<=0':>8}{'| fits held':>13}{'':>8}{'corr':>7}{'draws':>7}")
    for r in rows:
        corr = r["corr_across_draws"]
        print(f"  {r['comparison']:<38}{r['point']:>8.3f}"
              f"{r['lo']:>8.3f}{r['hi']:>8.3f}{r['p_le_zero']:>8.3f}"
              f"{r['lo_fixedfits']:>13.3f}{r['hi_fixedfits']:>8.3f}"
              f"{'      -' if corr != corr else f'{corr:>7.2f}'}"
              f"{r['draws']:>7}")


def report_arms(rows, metric, population):
    """One arm per line, printed under a heading that says what it is not.

    The heading is not decoration. Two per-arm intervals side by side look like
    a comparison and are not one, and this is the place a reader meets them.
    """
    print(f"\n{metric} -- {population}, EACH ARM ON ITS OWN")
    print("  Not a comparison: whether two arms differ is the paired difference "
          "above,\n  which is narrower than these because the arms co-move. Do "
          "not read\n  significance off whether two of these intervals overlap.")
    print(f"  {'arm':<38}{'point':>8}{'lo':>8}{'hi':>8}{'| fits held':>13}"
          f"{'':>8}{'fits':>7}")
    for r in rows:
        print(f"  {r['arm']:<38}{r['point']:>8.3f}{r['lo']:>8.3f}"
              f"{r['hi']:>8.3f}{r['lo_fixedfits']:>13.3f}"
              f"{r['hi_fixedfits']:>8.3f}{r['fits']:>7}")


def main(argv=None):
    cfg = load_config("bootstrap", sys.argv[1:] if argv is None else argv)
    out = ROOT / cfg.outdir
    arms = list(ARMS)
    # One load per COLUMN THE METRICS ACTUALLY NEED, derived from `METRICS`
    # rather than listed, so adding a metric here cannot leave the loader
    # fetching the old set of columns. `risk_column` is why there is more than
    # one: an AUC at one horizon computed on another's risk is a different
    # ordering and a silently plausible number. `risk_5yr` is loaded whether or
    # not a metric asks for it, because the announcement and the row-set
    # intersection are printed from it. The row set and the labels are
    # identical across loads, so the later ones announce nothing.
    loaded = {c: cohort(arms, out, c, announce=(c == "risk_5yr"))
              for c in dict.fromkeys(["risk_5yr"]
                                     + [risk_column(m) for m in METRICS])}
    shared, time, event, risk, mean_risk = loaded["risk_5yr"]
    g3 = subgroup_mask(shared)
    nseed = {a: len(risk[a]) for a in arms}
    print(f"\n{len(shared)} held-out patients, {int(event.sum())} events, "
          f"{cfg.draws} paired resamples at seed {cfg.seed}")
    print(f"The {SUBGROUP} population is {int(g3.sum())} of them, "
          f"{int(event[g3].sum())} events -- the SAME FITS scored on fewer "
          f"patients.\nThe `g3` stage is a different experiment: it refits "
          f"every arm on the restricted\ndevelopment split as well. Do not "
          f"read one for the other.")
    print("Fits per arm: " + ", ".join(f"{a} {nseed[a]}" for a in arms))
    print("Every arm is scored as the MEAN OVER ITS FITS of the per-fit metric, "
          "which is\nwhat the results table reports. `ens` is the other number "
          "-- the metric of the\nseed-averaged risk column the figures draw, "
          "which ensembling makes higher.")
    print("TWO LEVELS ARE RESAMPLED: the held-out patients, and the fits. "
          "`lo`/`hi` carry\nboth, which is the interval the paper prints. "
          "`lo_fixedfits`/`hi_fixedfits` hold\nthe fits we drew and vary only "
          "the patients -- narrower, and the right number\nonly for a reader "
          "asking about these particular weights.")

    idx = draw_indices(len(shared), int(cfg.draws), int(cfg.seed))
    # One fit resample, shared by every arm and metric for the same reason the
    # patient resample is: fit s of a direct arm and fit s of its distilled pair
    # share an initialisation stream and an inner fold, so they are paired.
    n_fits = max(nseed.values())
    sidx = draw_seed_indices(n_fits, int(cfg.draws), int(cfg.seed))
    if len(set(nseed.values()) - {1}) > 1:
        raise SystemExit(
            f"the fitted arms do not all have the same number of fits: {nseed}. "
            f"One shared fit resample cannot be paired across them -- rerun the "
            f"stages so every fitted arm carries the same seed list.")

    table, per_arm = [], []
    for metric in METRICS:
        _, _, _, risk, mean_risk = loaded[risk_column(metric)]
        both = {}
        for population, keep in ((FULL, None), (SUBGROUP, g3)):
            both[population] = population_rows(
                arms, risk, mean_risk, time, event, idx, sidx, metric,
                nseed, float(cfg.level), population, keep)
            report(both[population][0], metric, population)
            table += both[population][0]
            per_arm += both[population][3]
        report_arms(both[FULL][3], metric, FULL)
        effect = effect_rows(both[FULL], both[SUBGROUP], metric,
                             float(cfg.level))
        report(effect, metric, POPULATION_EFFECT)
        table += effect

    d = pd.DataFrame(table)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "paired_bootstrap.csv"
    d.to_csv(path, index=False)
    print(f"\nwrote {path}")

    # A SECOND FILE AND NOT A SECOND BLOCK OF ROWS, so that reading an arm's
    # interval takes a different `read_csv` from reading a difference's. They
    # answer different questions and only one of them is the paper's test; see
    # `population_rows`.
    a = pd.DataFrame(per_arm)
    apath = out / "arm_intervals.csv"
    a.to_csv(apath, index=False)
    print(f"wrote {apath}")
    print("\n`point` is the difference of the two arms' scores on the actual "
          "held-out set,\nand `boot` is the mean over resamples. They differ by "
          "the bootstrap's bias,\nwhich is small here and is printed rather "
          "than hidden so it can be checked.\n`<=0` is the share of resamples "
          "in which the difference reversed sign; it is a\nbootstrap proportion "
          "and not a p-value.\n`point` is the table's estimator and `ens` is "
          "the seed-ensembled one; where they\ndiffer, the table and this "
          "interval agree and the figures are the ensemble.")


if __name__ == "__main__":
    main()
