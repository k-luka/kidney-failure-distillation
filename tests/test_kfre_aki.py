"""The AKI-free cohort option in eval_kfre, against the ways it could lie.

Added 2026-08-11. The teacher and student were rerun on an AKI-free cohort and
the comparator had to move with them, or the sensitivity table would compare a
model on one population to a KFRE on another.

There are three ways this could produce a wrong number while looking right,
and each has a test:

  - the exclusion could be applied at the wrong index date for the imaged
    patients, who are anchored at the BIOPSY and not at their G3 date;
  - it could over-drop, removing patients who are simply absent from a
    downstream file for some other reason;
  - it could silently match nobody and label a full-cohort run AKI-free.

`aki_excluded_ids` itself reads a 19.8M-row extract and is not unit-testable
here; what is tested is the filter it feeds and the invariants the caller
depends on. The rule itself is covered in test_history.py, which is the point
of having one implementation of it.
"""

import numpy as np
import pandas as pd

from spie.evaluate import eval_kfre as K


def rows(ids, events):
    return pd.DataFrame({"patient_id": list(ids), "event": list(events),
                         "time_days": [100.0] * len(ids)})


def test_drop_excluded_removes_exactly_the_named_patients():
    S = {"development": rows(["a", "b", "c"], [1, 0, 1])}
    out = K.drop_excluded(S, {"b"})
    assert list(out["development"]["patient_id"]) == ["a", "c"]


def test_drop_excluded_does_not_touch_ids_it_was_not_given():
    """An exclusion SET, not a keep-list. A patient missing from the AKI-free
    history npz may be missing for an unrelated reason -- teacher_cohort also
    drops unparseable anchors -- so filtering by presence in that file would
    quietly remove people no AKI rule ever named."""
    S = {"development": rows(["a", "b", "c"], [1, 1, 1])}
    out = K.drop_excluded(S, {"zzz-not-in-any-row-set"})
    assert list(out["development"]["patient_id"]) == ["a", "b", "c"]


def test_drop_excluded_is_idempotent():
    """row_sets passes development and validation through the filter twice --
    once before the split, once with the application sets. The second pass must
    be a no-op, because that is the only evidence in the log that the first one
    already happened."""
    S = {"development": rows(["a", "b", "c"], [1, 0, 1])}
    once = K.drop_excluded(S, {"b"})
    twice = K.drop_excluded(once, {"b"})
    assert list(once["development"]["patient_id"]) \
        == list(twice["development"]["patient_id"])


def test_drop_excluded_compares_ids_as_text():
    """patient_id is read with dtype=str in some paths and inferred in others.
    An integer-typed column silently matching nothing would leave every patient
    in place and report a full cohort as AKI-free."""
    S = {"development": pd.DataFrame({"patient_id": [1, 2, 3],
                                      "event": [1, 1, 1],
                                      "time_days": [100.0] * 3})}
    out = K.drop_excluded(S, {"2"})
    assert list(out["development"]["patient_id"]) == [1, 3]


def test_drop_excluded_refuses_a_row_set_with_no_events_left():
    """Rows alone are not the constraint -- events are. A set that keeps
    patients but loses every event still cannot be fitted or scored, and
    returning it would put a C-index of nan into the table instead of an
    error."""
    S = {"validation": rows(["a", "b"], [1, 0])}
    try:
        K.drop_excluded(S, {"a"})
    except SystemExit as e:
        assert "no events" in str(e), e
    else:
        raise AssertionError("kept a row set with no events")


def test_drop_excluded_reports_events_not_just_rows():
    """The attrition print is the only place the cost is stated. Rows and
    events fall at different rates -- 20.9% of imaged biopsies against 18.6%
    of their events on 2026-08-11 -- and only the event number says what
    happened to the power."""
    S = {"development": rows(["a", "b", "c", "d"], [1, 1, 0, 0])}
    out = K.drop_excluded(S, {"a"})
    assert int(out["development"]["event"].sum()) == 1
    assert len(out["development"]) == 3
