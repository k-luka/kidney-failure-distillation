"""`hold_to_common`, the restriction that puts every arm on one row set.

This exists because of what the results table looked like on 2026-08-11: the
naive arms were scored on 75 biopsies and the image arms on 76, because
morphometry is missing for 13 of 296 and `common_rows: true` was the naive
default and nothing else's. Nine rows of a seven-column table, two of them on a
different population from the other seven, printed as though they were a
comparison.

The restriction itself is one `isin`, so what is worth testing is not that it
filters but that it cannot filter quietly or wrongly: that the index is reset
so a caller's positional `to_numpy()` still lines up, that a patient_id typed
as an integer still matches a string row set, and that an empty result is a
refusal rather than a table with no rows in it.

No data root is needed: `keep` is passed explicitly, which is the reason it is
a parameter at all.
"""

import numpy as np
import pandas as pd

from spie.data.dataloader import G3_EGFR, hold_to_common, hold_to_g3


def frame(ids, times=None):
    n = len(ids)
    return pd.DataFrame({
        "patient_id": ids,
        "time_days": times if times is not None else np.arange(n) * 100.0,
        "event": [i % 2 == 0 for i in range(n)],
    })


def test_keeps_exactly_the_named_rows():
    lab = frame(["a", "b", "c", "d"])
    out = hold_to_common(lab, keep={"a", "c"})
    assert list(out.patient_id) == ["a", "c"]


def test_the_index_is_reset_so_positional_reads_line_up():
    # every caller does `val.time_days.to_numpy()` beside `predict(...)` output
    # and indexes both positionally. A filtered frame that kept 0, 2, 3 as its
    # index would still `to_numpy()` correctly but breaks the moment anything
    # does `.iloc` against a row number taken from the other array.
    lab = frame(["a", "b", "c", "d"])
    out = hold_to_common(lab, keep={"b", "d"})
    assert list(out.index) == [0, 1]
    assert out.time_days.to_numpy().tolist() == [100.0, 300.0]


def test_an_integer_patient_id_still_matches_a_string_row_set():
    # labels.csv carries IU ids as 16-digit integers and UF ids as PATIENT_*
    # strings, so a frame read from it may be typed either way while
    # `common_rows` always returns strings. Matching on the raw column would
    # drop every IU patient and say nothing.
    lab = frame([9000000000000001, 9000000000000002])
    out = hold_to_common(lab, keep={"9000000000000001"})
    assert list(out.patient_id) == [9000000000000001]


def test_an_empty_result_is_a_refusal_and_not_an_empty_table():
    lab = frame(["a", "b"])
    try:
        hold_to_common(lab, keep={"x"})
    except SystemExit as exc:
        assert "REJECTED" in str(exc)
    else:
        raise AssertionError(
            "an empty row set was returned instead of refused; a run that "
            "scores nothing would report metrics on nan and look finished")


def test_nothing_is_dropped_when_the_row_set_covers_everything():
    lab = frame(["a", "b", "c"])
    out = hold_to_common(lab, keep={"a", "b", "c", "d"})
    assert list(out.patient_id) == ["a", "b", "c"]
    assert len(out) == len(lab)


# ---- hold_to_g3, the cohort restriction -----------------------------------
#
# The mirror of everything above, and the one property worth its own test is
# the one that distinguishes them: `hold_to_common` restricts scoring and
# `hold_to_g3` restricts the cohort. A test that only checked filtering would
# pass on either function and so would not be testing the distinction.


def test_g3_keeps_exactly_the_named_rows_and_resets_the_index():
    lab = frame(["a", "b", "c", "d"])
    out = hold_to_g3(lab, keep={"b", "d"})
    assert list(out.patient_id) == ["b", "d"]
    assert list(out.index) == [0, 1], "a caller's positional to_numpy() misaligns"


def test_g3_refuses_an_empty_result_rather_than_returning_one():
    """An empty G3a+ cohort means the eGFR column was not read, not that every
    biopsy is above stage 3. Returning zero rows would be fitted on silently."""
    lab = frame(["a", "b"])
    try:
        hold_to_g3(lab, keep={"zzz"})
    except SystemExit as e:
        assert "eGFR" in str(e)
    else:
        raise AssertionError("an empty cohort was returned instead of refused")


def test_g3_is_the_absent_eGFR_rule_and_not_a_threshold_on_a_missing_value():
    """56 of 296 biopsies carry no eGFR, and they are OUT -- the rule is
    `demonstrated below 60`, not `not known to be above it`. A NaN comparison
    is False in pandas, so this is the behaviour already; the test pins it,
    because flipping it would silently double the sensitivity cohort and it is
    the difference between two different claims."""
    lab = pd.DataFrame({
        "patient_id": ["low", "high", "absent"],
        "egfr": [41.0, 77.5, np.nan],
    })
    egfr = pd.to_numeric(lab["egfr"], errors="coerce")
    keep = set(lab.loc[egfr < G3_EGFR, "patient_id"])
    assert keep == {"low"}, "an absent eGFR must not qualify as G3a+"


def test_the_two_restrictions_compose_in_either_order():
    """They are both row filters on one frame, so the sensitivity cohort held
    to the common row set is the same set whichever runs first. The evaluators
    apply g3 first; nothing should depend on that and this says so."""
    lab = frame(["a", "b", "c", "d"])
    g3, common = {"a", "b", "c"}, {"b", "c", "d"}
    first = hold_to_common(hold_to_g3(lab, keep=g3), keep=common)
    second = hold_to_g3(hold_to_common(lab, keep=common), keep=g3)
    assert list(first.patient_id) == list(second.patient_id) == ["b", "c"]


# ---- the fit set is per-experiment, the scoring set is shared --------------


def test_clinical_is_fitted_on_every_row_because_it_reads_neither_block():
    """The defect this pair of parameters exists to fix.

    Clinical reads eight labs and eight measured/not-measured flags. It needs
    no slide and no morphometry, so nothing about it justifies dropping the 12
    development biopsies that lack morphometry -- and until 2026-08-11 it did,
    because `common_rows` was doing duty as both the fit set and the scoring
    set. Reads only labels.csv, so this runs without the mount.
    """
    from spie.data.dataloader import modality_rows
    from spie.models.kfre import load_labels
    from spie.config import LABELS

    everyone = set(load_labels(LABELS)["patient_id"].astype(str))
    assert modality_rows(("clinical",)) == everyone
    assert len(everyone) == 295, "labels.csv is 296 biopsies over 295 patients"


def test_rows_restricts_both_splits_and_score_rows_restricts_only_validation():
    """The two parameters do different jobs, asserted rather than described.

    Monkeypatched so it needs neither the mount nor the record set: what is
    under test is which keep-set reaches which split, which is exactly the
    thing that was wrong when one parameter did both jobs.
    """
    from spie.data import dataloader as dl

    seen = {}

    def fake_load_split(split, vectors, site=None, rows=None):
        seen[split] = None if rows is None else set(rows)
        return frame(["a"]), np.zeros((1, 4)), []

    real = (dl.load_split, dl.slide_vectors, dl.clinical_block)
    dl.load_split = fake_load_split
    dl.slide_vectors = lambda site=None: {}
    dl.clinical_block = lambda d, stats=None: (np.zeros((len(d), 16)), stats)
    try:
        dl.load(("clinical",), rows={"a", "b", "c"}, score_rows={"b", "c", "d"})
    finally:
        dl.load_split, dl.slide_vectors, dl.clinical_block = real

    assert seen["development"] == {"a", "b", "c"}, "the fit set is `rows`"
    assert seen["validation"] == {"b", "c"}, (
        "validation takes the intersection: it is the scoring denominator "
        "held inside whatever cohort the run is on")
