"""The reported horizons, across the three modules that have to agree on them.

Added 2026-08-12, when the results table dropped its five-year AUROC column and
gained a one- and a three-year one. The horizons themselves are a reporting
decision; what is testable is that every module means the same thing by them.

Four separate places have to agree, and each has failed this project before:

  - the HEAD has to emit a risk at each horizon, off a bin that ENDS there,
    or the number is an interpolation wearing a bin's name;
  - the SCORER has to hand each horizon-named metric the ranking for that
    horizon -- three instances of that defect so far, one of them found the
    same night this file was written;
  - the COMPARATOR has to be computable at each horizon, and KFRE is not, at
    one or three years, in the way people assume it is: it has an ordering
    there and no probability;
  - the GRID must not have moved, or every committed checkpoint predicts a
    different number of bins from the one the code now reads.

The last is the quiet one. Adding a horizon is free only because 1.0 and 3.0
were already bin boundaries the code never read; a horizon past five years
would change `N_BINS` and invalidate every fitted arm without any test that
mentions checkpoints failing.
"""

import numpy as np

from spie.evaluate import harness as H
from spie.evaluate.eval_kfre import kfre_rank
from spie.models import hazard
from spie.models import kfre


# ---- the head and the grid -------------------------------------------------

def test_every_reported_horizon_is_a_bin_boundary():
    """Or the risk at it is interpolated between two bins and not predicted.

    `hazard.HORIZONS` is the head's list and `H.RISK_HORIZONS` is the
    reporting one; the second must be inside the first. They are separate
    constants because the head is a model and the horizons are a table, and
    this is the join between them.
    """
    for h in H.RISK_HORIZONS:
        assert float(h) in hazard.HORIZON_BIN, (
            f"{h} years is reported but is not a bin this head emits")
        lo, hi = hazard.EDGES[hazard.HORIZON_BIN[float(h)]]
        assert abs(hi - h * hazard.YEAR_DAYS) < 1e-6, (
            f"the bin for {h} years ends at {hi / hazard.YEAR_DAYS:g} years")


def test_the_bin_grid_did_not_move_when_the_horizons_did():
    """THE CHECKPOINT GUARD, and the reason adding two columns cost no refit.

    `_ENDS` is built from `max(HORIZONS)`, so a horizon past five years would
    lengthen the grid, change `N_BINS`, and change the output width of every
    arm in the project -- silently, at load time, against weights fitted for
    ten bins. 1.0 and 3.0 were already boundaries of this grid and were simply
    never read, which is why they were free.

    Ten half-year bins to five years, which is what every committed checkpoint
    was fitted against.
    """
    assert hazard.N_BINS == 10, hazard.N_BINS
    assert hazard.BIN_WIDTH_YEARS == 0.5
    assert hazard.EDGES[0] == (0.0, 0.5 * hazard.YEAR_DAYS)
    assert abs(hazard.EDGES[-1][1] - 5.0 * hazard.YEAR_DAYS) < 1e-9
    assert max(H.RISK_HORIZONS) == 5, (
        "a horizon past five years would lengthen the bin grid and invalidate "
        "every checkpoint in `output/` -- that is a refit, not a column")


def test_risks_at_refuses_a_horizon_that_is_not_a_bin_end():
    """Four and a quarter years falls inside a bin. Answering anyway would
    return the four-year risk under a name nobody would check."""
    logits = np.zeros((3, hazard.N_BINS), "float32")
    try:
        hazard.risks_at(logits, (4.25,))
    except ValueError as exc:
        assert "no bin ends" in str(exc), exc
    else:
        raise AssertionError("risks_at interpolated instead of refusing")


def test_risks_at_reads_the_bin_each_horizon_ends_on():
    """The value, hand-computed, at every reported horizon.

    With every logit zero the per-bin hazard is 0.5, so survival through j+1
    bins is 0.5**(j+1) and the risk by a horizon is 1 - 0.5**(bin + 1). The
    one- and three-year columns are new and are the ones worth the arithmetic:
    they sit at bins 1 and 5 of the ten, which the old two-horizon `risks`
    never touched.
    """
    logits = np.zeros((4, hazard.N_BINS), "float32")
    r = hazard.risks_at(logits, H.RISK_HORIZONS)
    for h in H.RISK_HORIZONS:
        want = 1 - 0.5 ** (hazard.HORIZON_BIN[float(h)] + 1)
        assert np.allclose(r[float(h)], want), (h, r[float(h)][0], want)
    # and they are four DIFFERENT numbers, or a test that a metric read the
    # right one could not fail
    assert len({round(float(v[0]), 9) for v in r.values()}) == len(r)


def test_risks_is_still_the_calibration_pair():
    """`risks` keeps returning (2 y, 5 y) and keeps meaning the probabilities.

    Brier, the calibration slope and calibration-in-the-large read a VALUE and
    only these two horizons have a published baseline survival to be read
    against. Widening this to four would put two uncalibratable columns into
    the calibration path.
    """
    logits = np.zeros((2, hazard.N_BINS), "float32")
    p2, p5 = hazard.risks(logits)
    r = hazard.risks_at(logits, (2.0, 5.0))
    assert np.array_equal(p2, r[2.0]) and np.array_equal(p5, r[5.0])


# ---- the comparator --------------------------------------------------------

def covariates(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return dict(age=rng.uniform(30, 85, n), male=rng.integers(0, 2, n) * 1.0,
                egfr=rng.uniform(10, 55, n), uacr=rng.uniform(30, 3000, n))


def test_kfre_refuses_a_horizon_it_has_no_baseline_survival_for():
    """Paper Boy's flag, and the defect is that it USED to answer.

    `s0 = 0.9751 if years == 2 else 0.9240` returns the five-year baseline for
    any horizon that is not two, with no error: ask it for three years and it
    hands back a five-year risk. It was one line away from being called that
    way while the three-year column was being built.
    """
    x = covariates()
    for years in (1, 3, 4, 2.5):
        for fn, args in ((kfre.kfre4, ()),
                         (kfre.kfre8, (np.full(40, 4.0), np.full(40, 3.9),
                                       np.full(40, 9.3), np.full(40, 25.0)))):
            try:
                fn(x["age"], x["male"], x["egfr"], x["uacr"], *args, years)
            except SystemExit as exc:
                assert "baseline survival" in str(exc), exc
            else:
                raise AssertionError(
                    f"{fn.__name__} answered at {years} years, where Tangri "
                    f"publishes no S0 -- with the five-year one, silently")


def test_the_two_kfre_horizons_are_different_numbers():
    """So the substitution above would have MATTERED. A guard against a wrong
    value is worth nothing if the wrong value happens to equal the right one."""
    x = covariates()
    p2 = kfre.kfre4(x["age"], x["male"], x["egfr"], x["uacr"], 2)
    p5 = kfre.kfre4(x["age"], x["male"], x["egfr"], x["uacr"], 5)
    assert (p5 > p2).all(), "a five-year risk below a two-year one"
    assert np.abs(p5 - p2).max() > 0.05


def test_kfre_has_one_ordering_at_every_horizon():
    """THE PREMISE OF `kfre_rank`, asserted rather than argued.

    Both published risks are `1 - S0**exp(L)` for one L, so they are monotone
    transforms of each other and rank patients identically -- which is why a
    KFRE AUROC at one or three years is exact despite there being no published
    baseline survival there. AUROC reads only the ordering.

    If this were false, the 1- and 3-year KFRE cells would be inventions and
    the comparator would have to be blank in those columns.
    """
    import pandas as pd

    x = covariates(seed=4)
    p2 = kfre.kfre4(x["age"], x["male"], x["egfr"], x["uacr"], 2)
    p5 = kfre.kfre4(x["age"], x["male"], x["egfr"], x["uacr"], 5)
    rho = pd.Series(p2).corr(pd.Series(p5), method="spearman")
    assert abs(rho - 1.0) < 1e-12, rho

    # and the ranking `kfre_rank` hands the scorer gives the same AUROC as the
    # published risk does, at the one horizon where both exist
    time = np.linspace(100, 2200, len(p5))
    event = np.arange(len(p5)) % 3 == 0
    rank = kfre_rank(p5)
    for h in H.AUC_HORIZONS:
        assert np.array_equal(rank[h], rank[H.AUC_HORIZONS[0]]), (
            "kfre_rank handed a different ordering at two horizons; KFRE has "
            "one")
    assert abs(H.auc_at(rank[2], time, event, 2)
               - H.auc_at(p2, time, event, 2)) < 1e-12


def test_kfre_rank_is_finite_where_a_risk_at_the_endpoints_is_not():
    """`score` drops any patient whose ranking is not finite, so an infinite
    one would silently shrink the row set rather than fail.

    cloglog of a risk of exactly 0 or 1 is -inf and +inf; `linear_predictor`
    clips both ends for that reason, and this is the test that the clip is
    what `kfre_rank` inherits.
    """
    rank = kfre_rank(np.array([0.0, 1.0, 0.5, 1e-12]))
    for h, v in rank.items():
        assert np.isfinite(v).all(), (h, v)


# ---- the registry that caused it twice -------------------------------------

def test_default_metrics_carries_no_horizon_named_auc():
    """The shape of the defect, deleted rather than patched a third time.

    `default_metrics` returns callables of ONE prediction array. A caller
    holding a two-year and a five-year risk can pass only one of them, so any
    horizon-named metric in here is scored on whichever the caller chose --
    which is how `eval_student` reported a two-year AUC of the five-year risk
    for a day, and how `eval_teacher` was still doing it on 2026-08-12.

    Everything left ranks on the five-year risk, so one array is the right
    interface for all of it.
    """
    for probability in (True, False):
        names = H.default_metrics(probability=probability)
        bad = [n for n in names if n.startswith("auc_")]
        assert not bad, (
            f"{bad} is back in a registry whose callables take one risk "
            f"array; an AUROC at a horizon goes through `eval_kfre.score`")
    assert "harrell_c" in H.default_metrics()
    assert "uno_c" in H.default_metrics()


def test_every_call_of_the_one_scorer_passes_a_ranking():
    """THE GATE DOES NOT RUN `main()`, so a stale call site is invisible to it.

    `eval_kfre.score` took `(p2, p5, time, event, cfg)` and now takes
    `(rank, p2, p5, time, event, cfg)`. Four modules call it, and `eval_tabular`
    was missed on the first pass: it runs in `run_naive`, it is imported by no
    test, and the whole suite passed green with a call in it that would have
    raised `TypeError` a minute into the stage -- which is this project's
    recurring failure exactly, a stage whose pieces all pass and whose entry
    point has never been run.

    Read from the syntax tree rather than by importing and calling, since
    calling would need the cluster's data root.

    THE ARGUMENT COUNT IS NOT ENOUGH and the first version of this test was
    wrong for that reason: the old form `score(p2, p5, t, e, cfg)` also has
    five arguments, so `len(args) >= 5` passed on exactly the call it was
    written to catch. What is checked instead is the SHAPE of the first
    argument -- a ranking is built by `rank_of`, by `kfre_rank`, or as a dict
    literal, and a risk array is none of those.
    """
    import ast
    from pathlib import Path

    from spie.evaluate import eval_kfre

    def builds_a_ranking(node):
        if isinstance(node, (ast.Dict, ast.DictComp)):
            return True
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            return name in ("rank_of", "kfre_rank")
        if isinstance(node, ast.Name):
            return "rank" in node.id
        return False

    root = Path(eval_kfre.__file__).parent
    checked = []
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text())
        # only where the name is bound to THIS function; `paired_bootstrap`
        # has a local `score(risk, time, event, metric)` that is a different
        # function with the same name and four arguments by design
        binds_it = path.name == "eval_kfre.py" or any(
            isinstance(n, ast.ImportFrom) and n.module == "spie.evaluate.eval_kfre"
            and any(a.name == "score" for a in n.names)
            for n in ast.walk(tree))
        if not binds_it:
            continue
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "score"
                    and node.args):
                checked.append(f"{path.name}:{node.lineno}")
                assert builds_a_ranking(node.args[0]), (
                    f"{path.name}:{node.lineno} passes "
                    f"{ast.dump(node.args[0])[:60]} where `score` takes the "
                    f"horizon-to-ranking mapping. A call left in the old "
                    f"`score(p2, p5, time, event, cfg)` form has the right "
                    f"number of arguments and puts the two-year risk where "
                    f"the ranking goes.")
    assert len(checked) >= 5, (
        f"only {checked} call sites of `score` found; eval_kfre, eval_student, "
        f"eval_image, eval_mlp and eval_tabular each have at least one, so "
        f"this test has stopped looking where the calls are")
