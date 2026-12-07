from pathlib import Path

import numpy as np
import pandas as pd

# the four labs kfre8 adds to kfre4, in the order kfre8() takes them: each has
# its own coefficient by position, so this list is not reorderable
KFRE8_LABS = ("Albumin_Serum", "Phosphate_Serum", "Calcium_Serum", "Bicarbonate_Serum")


def design(d, labs=()):
    """The covariate matrix a refit arm is fitted on. NaN rows are excluded by
    the caller; log-uACR matches the published form.

    Lives here rather than in `evaluate/eval_kfre.py` because it also defines
    who is SCOREABLE -- `np.isfinite(design(d)).all(1)` is the rule deciding
    which patients a KFRE arm can produce a number for, and
    `competing_death.py` needs that rule too. Importing it from eval_kfre
    would drag jax into a file that only counts deaths, so the shared piece
    moved down to the model module, which is numpy and pandas only.
    """
    g = lambda c: pd.to_numeric(d[c], errors="coerce").to_numpy(float)
    cols = [g("age"), g("sex"), g("egfr"), np.log(np.clip(g("uacr"), 1, None))]
    return np.column_stack(cols + [g(c) for c in labs])


def load_labels(path: Path) -> pd.DataFrame:
    lab = pd.read_csv(path)
    for col in ("patient_id", "split", "time_days", "event"):
        if col not in lab.columns:
            raise SystemExit(f"REJECTED: labels.csv has no {col!r} column")
    return lab


def one_per_patient(lab):
    """Collapse per-biopsy rows to one row per patient, keeping the first.

    `labels.csv` is one row per BIOPSY, because a patient biopsied twice gives
    the image models two training examples from two pieces of tissue. The
    structured side of the study is not like that: KFRE reads one patient's
    labs and predicts one failure, so a patient must appear once or the
    C-index counts them twice and the two sides are scored on row sets of
    different sizes.

    `assign_split` guarantees every biopsy of a patient carries the same split,
    so which row survives cannot move anyone across the split. Taking the first
    makes it deterministic rather than dependent on file order.

    Image-side code -- `dataloader.load_split` -- must NOT call this.
    """
    if "biopsy_date" not in lab.columns:
        raise SystemExit(
            "REJECTED: labels.csv has no 'biopsy_date' column, so per-biopsy "
            "rows cannot be collapsed deterministically.")
    return (lab.sort_values(["patient_id", "biopsy_date"])
               .drop_duplicates("patient_id", keep="first"))


# Tangri's baseline survival, per equation, AT THE TWO HORIZONS HE PUBLISHES
# ONE FOR. There is no S0 at one, three or four years anywhere in the paper,
# and there is no way to derive one from these coefficients.
#
# A DICT AND NOT `0.9751 if years == 2 else 0.9240`, which is what this was
# until 2026-08-12. That expression answers a request for a three-year risk
# with the five-year baseline, silently and with no error, and returns a
# plausible number -- flagged by Paper Boy while the 1- and 3-year AUROC
# columns were being added, which is exactly when someone would have called it
# that way. The AUROC columns do not need it: a KFRE AUROC at any horizon
# reads only the ORDERING, which is the same at every horizon because both
# risks are monotone in one linear predictor (Spearman exactly 1.000 across
# all four variants). Calibration and Brier do need it, and stay at 2 and 5.
S0_KFRE4 = {2: 0.9751, 5: 0.9240}
S0_KFRE8 = {2: 0.9780, 5: 0.9301}


def _baseline(table, years, equation):
    # EQUALITY AND NOT `table[int(years)]`, which was the first version of this
    # and truncated: it answered a request for 2.5 years with the two-year
    # baseline, silently, which is the same defect one horizon over. A float
    # 2.0 still matches the integer key; a 2.5 and a "2" do not.
    for horizon, s0 in table.items():
        if years == horizon:
            return s0
    raise SystemExit(
            f"no published baseline survival for {equation} at {years} years. "
            f"Tangri publishes S0 at {sorted(table)} only, so a risk at "
            f"{years} years cannot be computed -- it would be this equation's "
            f"five-year risk wearing another horizon's name. An AUROC at that "
            f"horizon needs no S0: rank by the linear predictor, which is what "
            f"`eval_kfre.kfre_rank` does.") from None


def kfre4(age, male, egfr, uacr, years):
    L = (
        -0.2201 * (age / 10 - 7.036)
        + 0.2467 * (male - 0.5642)
        - 0.5567 * (egfr / 5 - 7.222)
        + 0.4510 * (np.log(uacr) - 5.137)
    )
    return 1.0 - _baseline(S0_KFRE4, years, "kfre4") ** np.exp(L)


def kfre8(age, male, egfr, uacr, albumin, phosphate, calcium, bicarbonate, years):
    L = (
        -0.1992 * (age / 10 - 7.036)
        + 0.1602 * (male - 0.5642)
        - 0.4919 * (egfr / 5 - 7.222)
        + 0.3364 * (np.log(uacr) - 5.137)
        - 0.3441 * (albumin - 3.997)
        + 0.2604 * (phosphate - 3.916)
        - 0.2228 * (calcium - 9.355)
        - 0.07354 * (bicarbonate - 25.57)
    )
    return 1.0 - _baseline(S0_KFRE8, years, "kfre8") ** np.exp(L)


def kfre4_from(lab, years):
    """kfre over a labels frame, so column order cannot be mismatched.

    GENDER is numeric with male=1. Reading it as a string would make every
    patient female and shift every KFRE risk, silently.
    """
    g = lambda c: pd.to_numeric(lab[c], errors="coerce").to_numpy(float)
    return kfre4(g("age"), g("sex"), g("egfr"), np.clip(g("uacr"), 1, None), years)


def kfre8_from(lab, years):
    """kfre8 over a labels frame. NaN wherever the four extra labs are missing."""
    if not all(c in lab.columns for c in KFRE8_LABS):
        return np.full(len(lab), np.nan)
    g = lambda c: pd.to_numeric(lab[c], errors="coerce").to_numpy(float)
    return kfre8(
        g("age"),
        g("sex"),
        g("egfr"),
        np.clip(g("uacr"), 1, None),
        *(g(c) for c in KFRE8_LABS),
        years,
    )
