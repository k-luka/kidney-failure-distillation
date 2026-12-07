"""The paired bootstrap, on synthetic risks -- no data root required.

The property worth testing is not that a percentile interval can be computed.
It is that the comparison is PAIRED -- one resample of patients, scored by both
arms -- because nothing in the output distinguishes a paired interval from an
unpaired one and the unpaired one is wrong.

HOW MUCH IT MATTERS IS A PROPERTY OF THE ARMS, NOT OF THIS CODE, and the first
version of this file got that wrong. It asserted the paired interval was at
least 25% narrower on a synthetic pair, which held at four seeds out of six and
came out WIDER at one, because the two synthetic arms barely co-moved across
resamples -- correlation -0.10 there. The narrowing comes entirely from that
correlation: two arms that make the same mistakes on the same patients have a
difference with much lower variance than two independent draws, and two arms
that share nothing gain nothing from pairing. So the test below builds a pair
that shares its signal by construction, which is both the realistic case (two
arms reading the same tissue) and the only one where the mechanism has a size
worth asserting. What the real arms' correlation is, is measured on the run and
printed, not assumed here.

The second property is that a resample which cannot support the statistic is
counted rather than dropped. Bootstrapping a C-index is not bootstrapping a
mean: a draw with no events has no usable pairs at all.

The last test drives `main()` itself over a synthetic output directory it writes,
against the committed `data/labels.csv`. Every other test here reaches a
function; this project's recurring failure is a stage whose pieces all pass and
whose entry point has never been run, so one test pays the cost of building
every file the module reads and running the whole of it.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from omegaconf import OmegaConf

from spie.evaluate import harness as H
from spie.evaluate import paired_bootstrap as PB
from spie.config import CONFIGS, LABELS, ROOT
from spie.models.kfre import load_labels, one_per_patient

YEAR = 365.25


def survival(n=75, seed=3):
    """Follow-up and events at roughly the held-out set's rate: 75 and 27."""
    rng = np.random.default_rng(seed)
    time = rng.uniform(60, 6 * YEAR, size=n)
    event = rng.random(n) < 0.36
    return time, event


def two_arms(time, event, seed=0, share=True):
    """A better arm and a worse one.

    With `share`, the worse arm IS the better one plus an independent
    perturbation, so the two agree about most patients and disagree about some.
    That is the structure pairing exploits and the structure two arms reading
    the same tissue have. Without it they are two independent noisy readings of
    the latent risk, which is the case where pairing buys nothing -- kept so a
    test can say which case it is measuring rather than assuming one.
    """
    rng = np.random.default_rng(seed)
    latent = -np.asarray(time, float) / (6 * YEAR)
    good = latent + rng.normal(0, 0.25, size=len(latent))
    if share:
        return good, good + rng.normal(0, 0.15, size=len(latent))
    return good, latent + rng.normal(0, 0.90, size=len(latent))


def test_score_delegates_to_the_harness():
    """One implementation per metric. A second copy of a C-index is how two
    numbers that disagree end up looking like a modelling result."""
    time, event = survival()
    risk, _ = two_arms(time, event)
    assert PB.score(risk, time, event, "c_index") == H.c_index(risk, time, event)
    assert PB.score(risk, time, event, "auc_2yr") == H.auc_at(risk, time, event, 2)
    assert PB.score(risk, time, event, "auc_5yr") == H.auc_at(risk, time, event, 5)


def test_the_same_resamples_are_used_for_every_arm():
    """The whole point. `draw_indices` is called once and the array reused."""
    a = PB.draw_indices(75, 50, 7)
    b = PB.draw_indices(75, 50, 7)
    assert a.shape == (50, 75)
    assert np.array_equal(a, b), "the same seed must give the same resamples"
    assert not np.array_equal(a, PB.draw_indices(75, 50, 8))
    assert a.min() >= 0 and a.max() < 75
    # with replacement, or it is not a bootstrap: a draw of 75 from 75 without
    # replacement is a permutation and every resample would score identically
    assert any(len(set(rows)) < 75 for rows in a)


def widths(time, event, good, worse, draws=600, seed=11):
    """(paired width, unpaired width) of the interval on the same difference.

    Paired uses ONE resample of patients for both arms, which is what the module
    does. Unpaired gives each arm its own, which is the error being guarded
    against -- and the only structural difference between the two calls is which
    index array the second `per_draw` is handed.
    """
    idx = PB.draw_indices(len(time), draws, seed)
    other = PB.draw_indices(len(time), draws, seed + 1000)
    a = PB.per_draw(good, time, event, idx, "c_index")
    b = PB.per_draw(worse, time, event, idx, "c_index")
    b_other = PB.per_draw(worse, time, event, other, "c_index")
    p, u = PB.interval(a - b), PB.interval(a - b_other)
    return (p["hi"] - p["lo"], u["hi"] - u["lo"], p, u,
            float(np.corrcoef(a, b)[0, 1]))


def test_pairing_narrows_the_interval_when_the_arms_co_move():
    """Two arms reading the same signal: pairing roughly halves the width.

    Asserted at four seeds rather than one, because the first version of this
    test asserted a size at a single seed on a pair that barely co-moved and it
    was wider than unpaired at one of six. If `per_draw` were ever handed a
    fresh resample per arm, every seed here would fail at once.
    """
    for seed in range(4):
        time, event = survival(seed=3 + seed)
        good, worse = two_arms(time, event, seed=seed, share=True)
        wp, wu, p, u, corr = widths(time, event, good, worse, seed=11 + seed)
        assert corr > 0.6, (seed, corr)
        assert wp < 0.65 * wu, (seed, wp, wu, corr)
        # both estimate the same centre; only the spread differs
        assert abs(p["mean"] - u["mean"]) < 0.05, (seed, p["mean"], u["mean"])


def test_pairing_buys_nothing_when_the_arms_do_not_co_move():
    """The honest other half: the narrowing is a property of the arms.

    Two arms that share no error structure have a paired difference no tighter
    than an unpaired one, and this file used to claim otherwise. Kept so the
    docstring's caveat is a test rather than a sentence.
    """
    time, event = survival(seed=6)
    good, worse = two_arms(time, event, seed=3, share=False)
    wp, wu, _, _, corr = widths(time, event, good, worse, seed=14)
    assert abs(corr) < 0.3, corr
    assert wp > 0.75 * wu, (wp, wu, corr)


def test_the_interval_brackets_the_point_estimate():
    time, event = survival()
    good, worse = two_arms(time, event)
    idx = PB.draw_indices(len(time), 400, 5)
    point = (H.c_index(good, time, event) - H.c_index(worse, time, event))
    r = PB.interval(PB.per_draw(good, time, event, idx, "c_index")
                    - PB.per_draw(worse, time, event, idx, "c_index"))
    assert r["lo"] < point < r["hi"], (r, point)
    assert r["draws"] == 400 and r["undefined"] == 0


def test_a_draw_that_cannot_support_the_statistic_is_counted_not_dropped():
    """An interval over 9,600 of 10,000 draws is a different object from one
    over all of them, and only the count tells a reader which they have."""
    v = np.array([0.1, 0.2, np.nan, 0.3, np.nan])
    r = PB.interval(v)
    assert r["draws"] == 3 and r["undefined"] == 2
    assert abs(r["mean"] - 0.2) < 1e-12
    # and a run with nothing usable says so rather than raising or returning 0
    empty = PB.interval(np.array([np.nan, np.nan]))
    assert empty["draws"] == 0 and np.isnan(empty["mean"])


def test_an_eventless_resample_is_undefined_rather_than_zero():
    """`H.c_index` returns NaN with no usable pairs. It must not become 0.5."""
    time = np.array([100.0, 200, 300, 400])
    event = np.zeros(4, bool)
    risk = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.isnan(PB.score(risk, time, event, "c_index"))
    idx = PB.draw_indices(4, 10, 1)
    per = PB.per_draw(risk, time, event, idx, "c_index")
    assert np.isnan(per).all()


def test_no_sign_reversal_and_a_sign_that_reverses_are_told_apart():
    """`p_le_zero` is the share of resamples in which the difference flipped."""
    assert PB.interval(np.full(100, 0.2))["p_le_zero"] == 0.0
    assert PB.interval(np.concatenate([np.full(75, 0.2),
                                       np.full(25, -0.1)]))["p_le_zero"] == 0.25


def three_fits(time, seed=0):
    """Three fits of one arm: one signal, three draws of training noise."""
    rng = np.random.default_rng(seed)
    latent = -np.asarray(time, float) / (6 * YEAR)
    return [latent + rng.normal(0, 0.55, size=len(latent)) for _ in range(3)]


def test_an_arm_is_the_mean_of_its_fits_and_not_the_score_of_their_mean():
    """The estimator the results table reports, which is not the obvious one.

    Averaging three fits' RISK columns builds a fourth model -- an ensemble --
    and scoring it gives a higher number than any of the three. The table
    reports the mean of the three C-indices, so this must too, or the paper
    prints one number and the interval beside it is around another. The first
    version of this module scored the ensemble and the gap on the real slide
    arms was 0.011 of C.
    """
    time, event = survival(seed=5)
    fits = three_fits(time, seed=2)
    per_fit = [H.c_index(r, time, event) for r in fits]
    got = PB.score_arm(fits, time, event, "c_index")
    assert abs(got - float(np.mean(per_fit))) < 1e-12, (got, per_fit)

    ensemble = H.c_index(np.mean(fits, axis=0), time, event)
    # the two really are different, and in the direction ensembling predicts --
    # without this the assertion above would also pass on the wrong estimator
    assert ensemble > got + 0.01, (ensemble, got)
    assert abs(got - ensemble) > 1e-3


def test_the_fits_are_averaged_inside_each_resample_not_outside():
    """A resample is one draw of patients scored by the whole arm.

    Averaging outside would score each fit on its own resample, which is the
    unpaired error one level down: the three fits of an arm must see the same
    patients as each other and as the other arm.
    """
    time, event = survival(seed=8)
    fits = three_fits(time, seed=4)
    idx = PB.draw_indices(len(time), 200, 21)
    got = PB.per_draw_arm(PB.per_fit_draws(fits, time, event, idx, "c_index"))
    want = np.stack([PB.per_draw(r, time, event, idx, "c_index")
                     for r in fits]).mean(axis=0)
    assert np.allclose(got, want, equal_nan=True)

    # and it is NOT the curve of the ensembled risk, which is the defect
    ens = PB.per_draw(np.mean(fits, axis=0), time, event, idx, "c_index")
    assert not np.allclose(got, ens, equal_nan=True)
    assert np.nanmean(ens) > np.nanmean(got) + 0.005, (np.nanmean(ens),
                                                       np.nanmean(got))


def test_a_fit_that_cannot_support_the_draw_makes_the_arm_undefined():
    """Not the mean of the fits that happened to work: an interval whose draws
    average two seeds in some resamples and three in others is not an interval
    on the three-seed estimator."""
    time = np.array([100.0, 200, 300, 400])
    event = np.array([True, False, True, False])
    good = np.array([0.4, 0.3, 0.2, 0.1])
    idx = PB.draw_indices(4, 40, 2)
    one = PB.per_draw(good, time, event, idx, "c_index")
    assert np.isfinite(one).any() and np.isnan(one).any(), "need both kinds"

    eventless = np.zeros(4, bool)
    both = PB.per_draw_arm(
        PB.per_fit_draws([good, good], time, event, idx, "c_index"))
    assert np.allclose(both, one, equal_nan=True)
    dead = PB.per_draw_arm(
        PB.per_fit_draws([good, good], time, eventless, idx, "c_index"))
    assert np.isnan(dead).all()
    # one live fit and one that is undefined everywhere: undefined everywhere
    mixed = np.stack([one, np.full(len(idx), np.nan)]).mean(axis=0)
    assert np.isnan(mixed).all()


def test_an_unfitted_arm_has_no_seeds_and_a_fitted_one_missing_them_stops():
    """The two look identical from here and they are not the same thing.

    KFRE-4 is published weights, so no per-seed file will ever exist for it and
    None is the answer. A fitted arm with no per-seed file is a stale output
    directory, and scoring it from the seed-averaged file would put an
    ensemble's number under an interval labelled as the table's -- silently,
    which is how this project has lost numbers before.
    """
    with tempfile.TemporaryDirectory() as d:
        assert PB.per_seed_predictions("kfre4", d) is None
        for arm in ("student_distil_wsi", "mlp_pathology_features_both"):
            try:
                PB.per_seed_predictions(arm, d)
            except SystemExit as e:
                assert arm in str(e) and "stale" in str(e), str(e)
            else:
                raise AssertionError(f"{arm} was scored without its fit seeds")

    # and every arm the module actually compares is one or the other, so this
    # cannot be satisfied by an arm name no PAIR mentions. The prefixes are the
    # ones the stages write; a feature width appears in the head of the name
    # (`mlp72_`), so a new width must be stated here rather than sliding in on
    # a substring match.
    for _, arm, base in PB.PAIRS:
        for a in (arm, base):
            assert a in PB.UNFITTED or a.startswith(
                ("student_", "mlp_", "distil_", "mlp72_", "distil72_")), a


def test_every_pair_is_within_one_representation():
    """A difference taken across representations carries the 208-against-220 fit
    gap inside it. The paper's caption says every reported difference is within
    one representation; these are the differences, so they must be too."""
    tissue = {"student_distil_wsi", "student_direct_wsi",
              "student_distil_tiles", "student_direct_tiles"}
    # Listed rather than derived from a substring, so that adding an arm makes
    # this test fail until someone states which fit set it belongs to. The two
    # widths are one set: 42 and 72 come from the same workbooks and the same
    # slides, so a patient with one has the other and the row sets are equal.
    morph = {"distil_pathology_features_both", "mlp_pathology_features_both",
             "distil72_pathology_features_both", "mlp72_pathology_features_both"}
    for label, arm, base in PB.PAIRS:
        if base == "kfre4":
            continue                    # the comparator, not a distillation pair
        same = ((arm in morph) == (base in morph))
        assert same, f"{label} crosses the morphometry/tissue fit-set boundary"
        if arm in tissue:
            assert arm.rsplit("_", 1)[1] == base.rsplit("_", 1)[1], label


MORPH_ARMS = frozenset({
    "distil_pathology_features_both", "mlp_pathology_features_both",
    "distil72_pathology_features_both", "mlp72_pathology_features_both",
})


def test_the_bootstrap_arms_and_the_config_flag_agree():
    """`common_rows: false` and a morphometry arm in PAIRS cannot both be true.

    `cohort()` intersects the row sets of EVERY arm in `PAIRS` once and uses
    that one set for all comparisons. While `common_rows: true` held every arm
    to the morphometry-carrying subset anyway, mixing the families there cost
    nothing. With the flag off, the morphometry arms are the only ones scored
    on a narrower set -- so one of them left in this tuple would quietly hold
    the tissue and KFRE intervals down to that subset and label them with the
    full split's name. Nothing else in the run would look wrong: the file is
    written, the count in `n_scored` is real, and only a reader who knew both
    numbers could tell.

    The two are therefore one decision. Putting the morphometry rows back means
    turning `common_rows` back on in the same commit.
    """
    flags = {name: OmegaConf.load(CONFIGS / name / "config.yaml").common_rows
             for name in ("naive", "image", "student", "kfre")}
    in_pairs = sorted({a for _, arm, base in PB.PAIRS
                       for a in (arm, base) if a in MORPH_ARMS})
    if not all(flags.values()):
        assert not in_pairs, (
            f"common_rows is off in {sorted(k for k, v in flags.items() if not v)} "
            f"and {in_pairs} is still bootstrapped: every other comparison is "
            f"being scored on morphometry's row set")
    # and the flag is one decision across the four, not four
    assert len(set(flags.values())) == 1, flags


def test_the_contrasts_name_pairs_that_exist():
    """A contrast is a difference of two of the pairs above; a typo in one of
    those names would raise a StopIteration deep inside `main`."""
    known = {label for label, _, _ in PB.PAIRS}
    for label, a, b in PB.CONTRASTS:
        assert a in known, a
        assert b in known, b


def test_every_tabulated_arm_is_on_the_shared_row_set():
    """On the SHIPPED file: every arm with a published interval, one population.

    `cohort()` intersects the row sets of every arm in `PB.ARMS`, so an arm
    scored on a narrower population does not produce a visibly wrong row -- it
    silently drags every other arm and every difference down to its own set, and
    `n_scored` then reports that smaller number truthfully. Nothing inside one
    run distinguishes that from a run where all the arms really were on the
    shared set.

    What does distinguish them is the count against the cohort the tables claim.
    So this reads `results/arm_intervals.csv` -- the file the paper's CIs come
    from -- and asserts one row count per population across all of it. It is a
    check on the RUN, which is where the failure would live; the synthetic
    end-to-end test above cannot see it, because its fixture writes every arm on
    the same patients by construction.

    Skipped rather than failed when the file is absent, which on a full
    checkout it is not: `results/` is committed precisely so this runs.
    """
    path = ROOT / "results" / "arm_intervals.csv"
    if not path.exists():
        return
    d = pd.read_csv(path)
    assert set(d.arm) == set(PB.ARMS), sorted(set(d.arm) ^ set(PB.ARMS))
    for (metric, population), g in d.groupby(["metric", "population"]):
        assert g.n_scored.nunique() == 1, (
            f"{metric}/{population}: the tabulated arms are on "
            f"{sorted(set(g.n_scored))} rows, so the table is not one "
            f"population -- {g.set_index('arm').n_scored.to_dict()}")


def write_run(out, seeds=(101, 202, 303), seed=0):
    """A complete output directory for `main()`, on the real held-out patients.

    Risks are synthetic -- this tests plumbing, not a result -- but the file
    names, the columns and the arm keys are the ones the stages actually write,
    which is the half of the contract that has broken repeatedly here. The
    averaged file is built as the elementwise mean of the per-seed ones, exactly
    as `eval_mlp` and `eval_student` build theirs, so `ens` is the real ensemble
    of the fits beside it rather than an unrelated column.
    """
    lab = one_per_patient(load_labels(LABELS))
    lab = lab[lab["split"] == "validation"]
    pid = lab["patient_id"].to_numpy()
    latent = -lab["time_days"].to_numpy(float) / (6 * YEAR)
    rng = np.random.default_rng(seed)

    def fits(spread):
        return [latent + rng.normal(0, spread, size=len(pid)) for _ in seeds]

    # Derived from `PB.ARMS` and not from PAIRS alone, so an arm that is
    # tabulated without being compared -- Clinical -- gets its files here too.
    # Building the fixture off the comparisons was what made this test blind to
    # the tabulated-only arms the moment they existed.
    arms = {a: fits(0.3 if "distil" in a else 0.6)
            for a in PB.ARMS if a not in PB.UNFITTED}

    # Every column the real writers emit -- one `rank_Nyr` per reported AUROC
    # horizon and the two risks -- derived from the constants rather than
    # listed, so a horizon added to the table makes this fixture write it too.
    # A fixture that writes yesterday's columns is a loader test that passes
    # while the run's files have moved.
    def columns(r):
        return {**{f"rank_{h}yr": r for h in H.AUC_HORIZONS},
                "risk_2yr": r, "risk_5yr": r}

    def averaged(name, per_seed):
        risk = np.mean(per_seed, axis=0)
        pd.DataFrame({"patient_id": pid, **columns(risk)}
                     ).to_csv(out / f"predictions_validation_{name}.csv",
                              index=False)

    def stacked(per_seed, **extra):
        return pd.concat([pd.DataFrame(dict(extra, seed=s, split="validation",
                                            patient_id=pid, **columns(r)))
                          for s, r in zip(seeds, per_seed)], ignore_index=True)

    out.mkdir(parents=True, exist_ok=True)
    for name, per_seed in arms.items():
        averaged(name, per_seed)
    # Which per-seed layout an arm gets is the loader's rule, not a list: it
    # tries `mlp_predictions_<arm>.csv` first and falls back to the student
    # file keyed by representation suffix. Deriving it here means a morphometry
    # arm added to PAIRS -- a second feature width, say -- gets its per-seed
    # file written rather than tripping the stale-directory error.
    for name in arms:
        if not name.startswith("student_"):
            stacked(arms[name]).to_csv(out / f"mlp_predictions_{name}.csv",
                                       index=False)
    for rep in ("wsi", "tiles"):
        pd.concat([stacked(arms[f"{a}_{rep}"], arm=a)
                   for a in ("student_direct", "student_distil")],
                  ignore_index=True).to_csv(
                      out / f"student_predictions_{rep}.csv", index=False)
    # KFRE-4 is published weights: an averaged file and no per-seed file at all,
    # which is the case `UNFITTED` exists to tell apart from a stale directory.
    averaged("kfre4", [latent + rng.normal(0, 0.2, size=len(pid))])
    return pid


def test_a_horizon_metric_reports_the_denominator_it_was_computed_over():
    """`n_used` is the AUROC's own denominator, not the size of the row set.

    `tab:distil`'s caption gives one per row -- C on all 76, the two-year AUROC
    on 56, the five-year on 39 -- and those three numbers decide whether a
    reader reads the widest interval in the table as thin follow-up or as a
    broken test. `n_scored` is 76 on every row of a population, so a caption
    filled from it would be wrong three times and look right.

    The real held-out set, through `write_run`, because the point is the
    relationship between the two counts on the actual follow-up: 37 of the 76
    are censored before five years, and no synthetic survival curve would
    reproduce that.
    """
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        write_run(out)
        PB.main([f"outdir={out}", "draws=60", "seed=7"])
        got = pd.read_csv(out / "paired_bootstrap.csv")

    full = got[got.population == PB.FULL]
    by = full.groupby("metric")[["n_scored", "n_used"]].agg(["nunique", "max"])

    # one row set, so n_scored cannot vary within a population
    assert set(by[("n_scored", "nunique")]) == {1}, by
    n_rows = int(full.n_scored.max())
    assert int(by.loc["c_index", ("n_used", "max")]) == n_rows

    # and every horizon must be a STRICT subset of it, shrinking with the
    # horizon, because censoring only ever removes patients as it grows
    used = {m: int(by.loc[m, ("n_used", "max")])
            for m in ("auc_1yr", "auc_2yr", "auc_3yr", "auc_5yr")}
    assert n_rows > used["auc_1yr"] > used["auc_2yr"] > used["auc_3yr"] \
        > used["auc_5yr"], (n_rows, used)

    # the denominator is `known_n`'s and not a second count of the same thing
    lab = one_per_patient(load_labels(LABELS))
    lab = lab[lab["split"] == "validation"]
    t, e = lab["time_days"].to_numpy(float), lab["event"].to_numpy(bool)
    for m, n in used.items():
        assert n == H.known_n(t, e, int(m[4:-2])), (m, n)


def test_every_metric_reads_a_column_the_stages_actually_write():
    """`risk_column` over `METRICS`, against the columns a producer emits.

    THE DEFECT THIS EXISTS FOR: `risk_column("auc_5yr")` returned `rank_5yr`
    until 2026-08-14, and no stage has ever written that column -- five years
    is not in `H.AUC_HORIZONS`, because it is the horizon every arm has a real
    RISK at and so never needed a ranking of its own. The mapping was wrong and
    unreachable at the same time: `METRICS` held only `c_index` and `auc_2yr`,
    so nothing asked for it, and the comment above METRICS said adding the
    five-year row back was "one word here". It was one word plus a line in
    `risk_column`, and the stage died on `KeyError: 'rank_5yr'` the moment the
    paper wanted the row.

    `test_main_runs_end_to_end` now covers this too, because the tuple it loops
    over has the horizon in it. This one is here anyway and cheaper, because it
    holds whether or not anyone remembers to put a metric in METRICS: it checks
    the two ends of the contract against each other rather than checking that
    both happen to be exercised.
    """
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        write_run(out)
        written = set(pd.read_csv(
            out / "predictions_validation_kfre4.csv").columns)

    for metric in PB.METRICS:
        column = PB.risk_column(metric)
        assert column in written, (
            f"{metric} reads {column!r}, which no stage writes. The files "
            f"carry {sorted(written)}.")


def test_a_horizon_with_no_ranking_is_refused_rather_than_given_another():
    """An AUROC at a horizon nothing ranks must stop, not borrow.

    The failure being prevented is the one `risk_column`'s docstring records:
    every `auc_2yr` interval written before 2026-08-11 was a two-year AUC of
    the five-year risk, wrong by about 0.04 and plausible enough to survive in
    a table. A silent fallback to `risk_5yr` for an unrecognised horizon would
    rebuild exactly that, so four years -- which has neither a rank column nor
    a published baseline survival -- has to be an error.
    """
    assert PB.risk_column("auc_5yr") == "risk_5yr"
    for h in H.AUC_HORIZONS:
        assert PB.risk_column(f"auc_{h}yr") == f"rank_{h}yr"

    try:
        PB.risk_column("auc_4yr")
    except SystemExit as exc:
        assert "auc_4yr" in str(exc)
    else:
        raise AssertionError("auc_4yr was given a column instead of refused")


def test_main_runs_end_to_end_and_its_contrasts_are_its_own_pairs():
    """The entry point, over every file the stages write. Not a result.

    The gate reaching every function in a module and never reaching `main()` is
    how this project has twice spent GPU hours on a stage that could not have
    run. Here it is cheap: `main()` reads only CSVs, so one temporary directory
    buys coverage of the arm loading, both per-seed layouts, the unfitted arm,
    the pair assembly, the contrast assembly and the write.
    """
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        write_run(out)
        PB.main([f"outdir={out}", "draws=120", "seed=7"])
        got = pd.read_csv(out / "paired_bootstrap.csv")
        arms = pd.read_csv(out / "arm_intervals.csv")

    labels = {label for label, _, _ in PB.PAIRS}
    labels |= {label for label, _, _ in PB.CONTRASTS}
    populations = (PB.FULL, PB.SUBGROUP, PB.POPULATION_EFFECT)
    assert len(got) == len(labels) * len(PB.METRICS) * len(populations), \
        got.groupby(["population", "metric"]).size()
    assert set(got.population) == set(populations), set(got.population)

    for metric in PB.METRICS:
        for population in (PB.FULL, PB.SUBGROUP):
            m = got[(got.metric == metric)
                    & (got.population == population)].set_index("comparison")
            # a contrast IS the difference of its two pairs, in both estimators
            # -- the assembly reads them back out of the rows it just built, so
            # a mislabelled row would show up here rather than as a plausible
            # number
            for label, a, b in PB.CONTRASTS:
                assert abs(m.loc[label, "point"]
                           - (m.loc[a, "point"]
                              - m.loc[b, "point"])) < 1e-12, (label, population)
                assert abs(m.loc[label, "point_ensembled"]
                           - (m.loc[a, "point_ensembled"]
                              - m.loc[b, "point_ensembled"])) < 1e-12, label
                assert np.isnan(m.loc[label, "fits_arm"]), label

            for label, arm, base in PB.PAIRS:
                r = m.loc[label]
                assert r["fits_arm"] == (1 if arm in PB.UNFITTED else 3), label
                assert r["fits_baseline"] == (1 if base in PB.UNFITTED else 3)
                assert r["lo"] <= r["mean"] <= r["hi"], label
                assert r["draws"] + r["undefined"] == 120, label
                assert abs(r["point"]
                           - (r["point_arm"] - r["point_baseline"])) < 1e-12

            # THE PER-ARM FILE AND THE PAIR FILE MUST AGREE ABOUT WHAT AN ARM
            # SCORED. They are built from the same `points` dict, so this is
            # cheap; what it catches is a future refactor computing one of them
            # a second way -- an arm's CI in the main table and the same arm's
            # point inside a difference are the two numbers a reader will hold
            # against each other, and this project has shipped an interval
            # around the wrong estimator before.
            am = arms[(arms.metric == metric)
                      & (arms.population == population)].set_index("arm")
            assert len(am) == len(PB.ARMS), sorted(am.index)
            for label, arm, base in PB.PAIRS:
                for a in (arm, base):
                    assert abs(am.loc[a, "point"]
                               - m.loc[label,
                                       "point_arm" if a == arm
                                       else "point_baseline"]) < 1e-12, a
                    assert am.loc[a, "lo"] <= am.loc[a, "mean"] \
                        <= am.loc[a, "hi"], a
                    assert am.loc[a, "n_scored"] == m.loc[label, "n_scored"], a

        # the population effect is the difference of the two populations' rows,
        # read back off the file rather than recomputed -- a row written under
        # the wrong population label shows up here and nowhere else
        eff = got[(got.metric == metric)
                  & (got.population == PB.POPULATION_EFFECT)
                  ].set_index("comparison")
        full = got[(got.metric == metric)
                   & (got.population == PB.FULL)].set_index("comparison")
        sub = got[(got.metric == metric)
                  & (got.population == PB.SUBGROUP)].set_index("comparison")
        for label in labels:
            assert abs(eff.loc[label, "point"]
                       - (full.loc[label, "point"]
                          - sub.loc[label, "point"])) < 1e-12, label

    # and the two estimators disagree on a three-fit pair, which is the whole
    # reason this file distinguishes them -- if they agreed here the test above
    # would pass on either one
    tissue = got[(got.comparison == "tiles, distilled - direct")
                 & (got.metric == "c_index")
                 & (got.population == PB.FULL)].iloc[0]
    assert abs(tissue["point"] - tissue["point_ensembled"]) > 1e-3, tissue

    # the subgroup is smaller than the full set and the effect row says by how
    # many, so a subgroup that silently selected everybody cannot pass
    n_full = got[got.population == PB.FULL]["n_scored"].unique()
    n_sub = got[got.population == PB.SUBGROUP]["n_scored"].unique()
    assert len(n_full) == len(n_sub) == 1, (n_full, n_sub)
    assert 0 < n_sub[0] < n_full[0], (n_full, n_sub)
    assert set(got[got.population == PB.POPULATION_EFFECT]["n_scored"]) == \
        {n_full[0] - n_sub[0]}


# ---- the G3a+ subgroup, and the population effect ---------------------------
#
# The estimand these guard is the one the paper's sensitivity table reports:
# what changes when the SAME models are scored on the restricted population.
# Everything here is about the pairing between the two populations, because
# that pairing is the whole reason the effect has a usable interval -- the 62
# are nested in the 75, so the two Deltas co-move almost perfectly and their
# difference is far tighter than either of them.


def test_a_subgroup_that_is_everybody_makes_the_effect_exactly_zero():
    """The defect this exists to catch: two populations, two resamples.

    If the subgroup were resampled independently of the full set, `full -
    subgroup` would be a difference between two different draws of patients and
    would have a wide interval around zero even when the subgroup IS the full
    set. Masking everything in makes the correct answer exactly 0 on every
    draw, so this fails loudly against the unpaired version and cannot pass by
    being approximately right.
    """
    time, event = survival()
    risk, _ = two_arms(time, event)
    idx = PB.draw_indices(len(time), 200, 5)
    everybody = np.ones(len(time), bool)

    full = PB.per_draw(risk, time, event, idx, "c_index")
    same = PB.per_draw(risk, time, event, idx, "c_index", everybody)
    assert np.array_equal(full, same, equal_nan=True)

    # and against the unpaired version, which is what the bug looks like
    other = PB.per_draw(risk, time, event,
                        PB.draw_indices(len(time), 200, 6), "c_index")
    assert not np.allclose(full, other)


def test_the_subgroup_is_taken_inside_each_draw_and_not_before_it():
    """A resample's subgroup is its own qualifying members, so its size varies.

    Restricting the rows first and then resampling the survivors would give a
    fixed subgroup n on every draw, which throws away the uncertainty in who is
    in the subgroup -- the smaller half of the question when the subgroup is
    defined by a measured covariate.
    """
    time, event = survival()
    risk, _ = two_arms(time, event)
    keep = np.zeros(len(time), bool)
    keep[: len(time) // 2] = True
    idx = PB.draw_indices(len(time), 300, 5)
    sizes = {int(keep[rows].sum()) for rows in idx}
    assert len(sizes) > 5, sizes

    # spelled out rather than compared against another PB call, because the
    # version of this test that asserted "not equal to the pre-restricted one"
    # passed against a deliberately broken implementation: two different random
    # draws are unequal whether or not either is right. An oracle pins the
    # semantics -- the rows of THIS draw that qualify, in the order drawn.
    expected = []
    for rows in idx:
        r = rows[keep[rows]]
        expected.append(H.c_index(risk[r], time[r], event[r]))
    got = PB.per_draw(risk, time, event, idx, "c_index", keep)
    assert np.allclose(got, expected, equal_nan=True)


def test_a_draw_whose_subgroup_cannot_support_the_statistic_is_undefined():
    """A subgroup of fewer than two rows is NaN, not an invented number."""
    time, event = survival()
    risk, _ = two_arms(time, event)
    keep = np.zeros(len(time), bool)
    keep[0] = True
    got = PB.per_draw(risk, time, event,
                      PB.draw_indices(len(time), 40, 5), "c_index", keep)
    assert np.isnan(got).all()


def test_the_effect_is_tighter_than_the_unpaired_version_of_itself():
    """The property that makes this comparison worth computing at all.

    Both populations are scored from ONE draw, so the patients they share
    cancel out of the difference and what is left is carried by the ones they
    do not. That is why an effect of about 0.02 of C can be resolvable when
    each population's own Delta has an interval several times wider.

    The assertion is against the UNPAIRED version of the same difference and
    not against a fixed ratio, for the reason this file's header gives about
    the pairing between two arms: how much the nesting buys is a property of
    the row sets, and an earlier draft of this test asserted a factor of two
    and got 0.55 on a synthetic subgroup of 100 in 120. What is a property of
    the CODE is that giving the subgroup its own draw is worse, and by a margin
    that does not depend on picking a lucky seed -- so it is checked at
    several.
    """
    width = lambda v: (lambda r: r["hi"] - r["lo"])(PB.interval(v))
    for seed in (2, 3, 4, 5, 6):
        time, event = survival(n=120, seed=seed)
        good, worse = two_arms(time, event, seed=seed)
        keep = np.ones(len(time), bool)
        keep[:20] = False
        idx = PB.draw_indices(len(time), 800, 13)
        other = PB.draw_indices(len(time), 800, 99)

        def delta(mask, draws):
            return (PB.per_draw(good, time, event, draws, "c_index", mask)
                    - PB.per_draw(worse, time, event, draws, "c_index", mask))

        d_full = delta(None, idx)
        paired = d_full - delta(keep, idx)
        unpaired = d_full - delta(keep, other)
        assert width(paired) < width(unpaired), (seed, width(paired),
                                                 width(unpaired))
        # and it is tighter than either population's own Delta, which is the
        # reason a 0.02 effect is worth an interval at all
        assert width(paired) < width(d_full), (seed, width(paired))


def test_the_subgroup_is_the_g3_stage_s_definition_and_not_a_second_filter():
    """`g3_rows`, imported. The two must mean one set of patients.

    WHAT THIS DOES AND DOES NOT CATCH, because the honest version is worth more
    than a test that reads as a live guard and is not one. On the held-out
    split the two definitions AGREE EXACTLY -- all 76 rows carry an eGFR, so
    the exclusion of biopsies with none never fires there, and no held-out
    patient is biopsied twice, so keying on patient_id never fires either. The
    two definitions differ on exactly one patient in the whole cohort (eGFR
    77.5 in 2022 and 41.0 in 2023, both development rows).

    So this pins the WIRING -- the mask is `g3_rows` membership and not a
    re-derivation that happens to match today -- rather than a numerical
    disagreement it could demonstrate on the held-out rows. It catches the
    wrong column, the wrong comparison direction, a mask built off the label
    frame's row order instead of the shared index, and a filter scoped to one
    split: the last of those is what the development index at the end is for.
    """
    from spie.data import dataloader as DL

    lab = one_per_patient(load_labels(LABELS))
    lab = lab[lab["split"] == "validation"].set_index("patient_id")
    mask = PB.subgroup_mask(lab.index, announce=False)

    keep = DL.g3_rows()
    assert list(mask) == [str(p) in keep for p in lab.index]
    # a proper subgroup of the held-out set, which is what a dtype mismatch
    # between the two sides would break
    assert 0 < mask.sum() < len(mask)
    # the direction, which is the one thing agreement with a naive filter can
    # still tell apart: the KEPT rows are the ones BELOW the threshold
    egfr = pd.to_numeric(lab["egfr"], errors="coerce").to_numpy()
    assert (egfr[mask] < DL.G3_EGFR).all()
    assert (egfr[~mask] >= DL.G3_EGFR).all()

    # and it is a function of the index it is HANDED, which is what separates
    # `g3_rows` from a filter that reaches for the held-out split itself. The
    # development patients are not in that split at all, so a re-derivation
    # scoped to validation returns nothing for them and this stops.
    dev = one_per_patient(load_labels(LABELS))
    dev = dev[dev["split"] == "development"].set_index("patient_id")
    dev_mask = PB.subgroup_mask(dev.index, announce=False)
    assert list(dev_mask) == [str(p) in keep for p in dev.index]
    assert 0 < dev_mask.sum() < len(dev_mask)


def test_an_empty_or_total_subgroup_is_an_error_not_an_interval():
    """The dtype mismatch, made loud.

    `g3_rows` keys on patient_id as a string. An index of ints compared against
    it selects nothing, and the failure mode is not an exception -- it is a
    subgroup interval computed on an empty row set, printed beside the real
    one.

    Written without `pytest.raises` ON PURPOSE, and the reason is worth the
    line: `tests/run.py` skips any file that imports pytest, because the
    cluster has none and a gate that dies on an import is useless there. So a
    single import inside a single function drops all 27 tests in this file out
    of the gate -- which is what happened while it was being written, and the
    run still printed "163 passed, 0 failed" with the announcement 160 lines
    above it.
    """
    try:
        PB.subgroup_mask(pd.Index(["no-such-patient", "nor-this"]),
                         announce=False)
    except SystemExit as e:
        assert "not a subgroup" in str(e), e
    else:
        raise AssertionError("an empty subgroup returned a mask instead of "
                             "stopping")


# ---- the horizon's risk ----------------------------------------------------


def test_each_auc_is_scored_on_its_own_horizons_column():
    """The column, not a column.

    This module read `risk_5yr` and scored all three metrics from it. The
    C-index agreed with the reporting modules to sixteen digits, because both
    rank on the five-year risk -- which is exactly what made it invisible. The
    two-year AUC did not: on the morphometry rows the modules print 0.630 and
    0.730 where this printed 0.590 and 0.686.

    Now derived from the metric name, and asserted for EVERY reported horizon
    rather than for the one that was wrong: `auc_Nyr` reads `rank_Nyr`, which
    is what the writers emit, and only the rank metrics read `risk_5yr`.
    """
    from spie.evaluate.paired_bootstrap import risk_column
    for h in H.AUC_HORIZONS:
        assert risk_column(f"auc_{h}yr") == f"rank_{h}yr"
    assert risk_column("c_index") == "risk_5yr"


def test_the_loader_asks_for_the_columns_the_writers_write():
    """PRODUCER AND CONSUMER, CHECKED AGAINST EACH OTHER, not against a list.

    Three runs have died on a stage's writer and its reader disagreeing about
    a path or a name, each after every stage it depended on had spent its GPU
    time. This is the same check one level down: `eval_kfre.write` is what
    every arm's predictions file goes through, and `risk_column` is what reads
    one back, so the columns the first emits must cover the columns the second
    can ask for -- for `METRICS` as it stands and for every horizon the table
    reports, since turning one of those on is meant to be a one-word change.
    """
    import inspect

    from spie.evaluate import eval_kfre
    from spie.evaluate.paired_bootstrap import METRICS, risk_column

    frame = {"patient_id": ["a", "b", "c"]}
    rank = {h: np.array([0.1, 0.2, 0.3]) for h in H.AUC_HORIZONS}
    p = np.array([0.1, 0.2, 0.3])
    path = Path(tempfile.mkdtemp()) / "predictions_validation_probe.csv"
    eval_kfre.write(frame, rank, p, p, path)
    written = set(pd.read_csv(path).columns)

    wanted = {risk_column(m) for m in METRICS}
    wanted |= {risk_column(f"auc_{h}yr") for h in H.AUC_HORIZONS}
    missing = wanted - written
    assert not missing, (
        f"`risk_column` asks for {sorted(missing)} and `eval_kfre.write` does "
        f"not write it. Every arm's predictions file goes through that writer, "
        f"so the bootstrap would die on a KeyError after the whole run.")
    # and the writer is what every arm actually calls, or the check above is
    # about a function nobody uses
    for mod in ("eval_student", "eval_mlp"):
        src = inspect.getsource(__import__(f"spie.evaluate.{mod}",
                                           fromlist=[mod]))
        assert "write(" in src, f"{mod} no longer writes predictions"


def test_the_two_horizons_can_rank_patients_differently():
    """The premise of the fix, asserted rather than assumed.

    If the 2- and 5-year risks were monotone transforms of each other, every
    rank-based metric would be identical on either and the column would not
    matter. They are not: the head emits a conditional hazard per half-year
    bin, so a steep early profile can outrank a flat one at two years and fall
    behind it by five. This builds exactly that pair and shows the AUC differs.
    """
    import numpy as np
    from spie.evaluate import harness as H

    #                      steep early      flat, heavier late
    risk_2yr = np.array([0.60, 0.10, 0.55, 0.15])
    risk_5yr = np.array([0.65, 0.90, 0.60, 0.85])
    time = np.array([300.0, 3000.0, 300.0, 3000.0])
    event = np.array([True, False, True, False])

    a2 = H.auc_at(risk_2yr, time, event, 2)
    a5on2 = H.auc_at(risk_5yr, time, event, 2)
    assert a2 != a5on2, (
        "the two-year AUC came out the same on both risk columns, so this "
        "example no longer demonstrates that the column matters -- pick one "
        "where the orderings differ")
    assert a2 > a5on2, "the two-year risk should rank the early failures first"


def noisy_arm(time, spread, seed, n_fits=8, strength=1.0):
    """`n_fits` fits of one arm: a fixed character plus per-fit noise.

    The fixed part is drawn ONCE and shared by every fit, so it is the arm's
    quality rather than its instability, and `strength` sets how much of the
    latent risk it recovers. Only `spread` varies across fits.

    That separation is the whole point and the first version of this helper did
    not have it: it made every arm `latent + per-fit noise`, so two arms were
    near-identical whenever the spread was small, their difference was almost
    all fit noise however small that noise was, and the ratio of the two
    interval widths came out at 1.5 even with a fit-to-fit sd of 0.0016. The
    fixture was measuring a difference between two copies of the same arm.
    """
    rng = np.random.default_rng(seed)
    latent = -np.asarray(time, float) / (6 * YEAR)
    character = strength * latent + rng.normal(0, 0.25, size=len(latent))
    return [character + rng.normal(0, spread, size=len(latent))
            for _ in range(n_fits)]


def test_resampling_the_fits_widens_the_interval_and_holding_them_does_not():
    """The component the conditional interval leaves out, and its size.

    On 2026-08-11 the morphometry difference had a fit-to-fit sd larger than
    its patient sd, so holding the fits fixed halved the width of the interval
    the paper's second claim rested on. This asserts both halves of that: a
    noisy-fit arm gets a materially wider interval when the fits are resampled,
    and a stable-fit arm does not.
    """
    time, event = survival(n=120, seed=9)
    idx = PB.draw_indices(len(time), 400, 31)
    sidx = PB.draw_seed_indices(8, 400, 31)

    def widths(spread):
        # two arms of genuinely different quality, so their difference has real
        # patient-sampling variance and `spread` is the only thing being varied
        a = PB.per_fit_draws(noisy_arm(time, spread, 1, strength=1.0),
                             time, event, idx, "c_index")
        b = PB.per_fit_draws(noisy_arm(time, spread, 2, strength=0.35),
                             time, event, idx, "c_index")
        two = PB.interval(PB.per_draw_arm(a, sidx) - PB.per_draw_arm(b, sidx))
        one = PB.interval(PB.per_draw_arm(a) - PB.per_draw_arm(b))
        return two["hi"] - two["lo"], one["hi"] - one["lo"]

    noisy_two, noisy_one = widths(0.9)
    assert noisy_two > 1.15 * noisy_one, (noisy_two, noisy_one)

    stable_two, stable_one = widths(0.02)
    assert stable_two < 1.05 * stable_one, (stable_two, stable_one)


def test_the_same_fits_are_drawn_for_both_arms_of_a_comparison():
    """Pairing at the fit level, for the reason it exists at the patient level.

    Fit s of a direct arm and fit s of its distilled pair share an
    initialisation stream and an inner fold. Drawing fits independently per arm
    throws that away, and the only visible symptom is an interval that is wider
    than it should be -- which looks like caution rather than like a bug.
    """
    time, event = survival(n=120, seed=12)
    idx = PB.draw_indices(len(time), 400, 5)
    shared = PB.draw_seed_indices(6, 400, 5)
    other = PB.draw_seed_indices(6, 400, 77)

    base = noisy_arm(time, 0.5, 3, n_fits=6)
    # a paired arm: same fit-to-fit structure, shifted -- the realistic case
    rng = np.random.default_rng(4)
    pair = [r + rng.normal(0.3, 0.05, size=len(time)) for r in base]

    A = PB.per_fit_draws(base, time, event, idx, "c_index")
    B = PB.per_fit_draws(pair, time, event, idx, "c_index")
    paired = PB.interval(PB.per_draw_arm(A, shared) - PB.per_draw_arm(B, shared))
    split = PB.interval(PB.per_draw_arm(A, shared) - PB.per_draw_arm(B, other))
    assert (paired["hi"] - paired["lo"]) < (split["hi"] - split["lo"]), (
        paired, split)


def test_an_arm_with_one_fit_ignores_the_fit_resample():
    """KFRE-4 is published weights. Resampling one fit is that fit, and the
    code must not index a (draws, n) array into a one-row matrix."""
    time, event = survival(seed=2)
    idx = PB.draw_indices(len(time), 50, 3)
    sidx = PB.draw_seed_indices(4, 50, 3)
    one = PB.per_fit_draws([-time.astype(float)], time, event, idx, "c_index")
    assert one.shape == (1, 50)
    assert np.allclose(PB.per_draw_arm(one, sidx), PB.per_draw_arm(one),
                       equal_nan=True)


def test_the_two_levels_do_not_reuse_one_stream():
    """Patient and fit indices come from the same config seed and must not be
    the same numbers twice; and both are reproducible."""
    a = PB.draw_seed_indices(5, 40, 11)
    assert np.array_equal(a, PB.draw_seed_indices(5, 40, 11))
    assert not np.array_equal(a, PB.draw_seed_indices(5, 40, 12))
    assert a.shape == (40, 5) and a.min() >= 0 and a.max() < 5
    assert any(len(set(row)) < 5 for row in a), "must be with replacement"
    # the patient stream at the same config seed is a different stream
    assert not np.array_equal(PB.draw_indices(5, 40, 11), a)
