"""The paper figures: one arm against a reference arm, on the validation split.

Two figures per comparison, both two-panel (2-year, 5-year):

    roc_<arm>.png          ROC of the reference against the arm, AUC in the legend
    disagreement_<arm>.png the arm's risk against the reference's, one point per patient

Both `reference` and `arms` are prediction-file names -- whatever `eval-kfre`
and `eval-mlp` wrote under, with no naming convention imposed here -- so any
arm can be drawn against any other without touching this file.

Run after the eval runs, which write the prediction files this reads. Nothing
is recomputed: the AUC in a legend is the same number `harness.auc_at` puts in
the metrics table, computed by the same function on the same patients, so a
figure cannot drift from the table.

    make-figures                                   # config defaults
    make-figures arms=[jax_both,jax_image]         # a different pair of arms
    make-figures reference=kfre8                   # a different comparator
    make-figures outdir=figs                       # somewhere else
    make-figures format=pdf                        # vector, for the paper

The paper's results figure is the tile student against published KFRE-4, which
`eval-student` has to have run first because it writes the arm's prediction
file:

    eval-student representation=tiles
    make-figures arms=[student_distil_tiles] reference=kfre4
"""

import sys

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from spie.config import LABELS, ROOT, YEAR, load_config
from spie.evaluate.harness import auc_at
from spie.models.kfre import load_labels, one_per_patient

# prediction-file name -> how that arm is labelled on a figure. An arm missing
# from here is drawn under its own name rather than refused: the table is a
# courtesy for the arms the paper names differently from the files.
LABELS_BY_ARM = {
    "kfre4": "Tangri KFRE-4",
    "kfre8": "Tangri KFRE-8",
    "kfre4_refit": "KFRE-4, refit on this cohort",
    "kfre8_refit": "KFRE-8, refit on this cohort",
    "jax_both": "Ours (fused)",
    "jax_image": "Ours (WSI only)",
    "jax_clinical": "Ours (clinical)",
    "cox_both": "Ours (fused, Cox head)",
    "cox_image": "Ours (WSI only, Cox head)",
    "cox_clinical": "Ours (clinical, Cox head)",
    "student_distil_tiles": "Ours (tiles, distilled)",
    "student_distil_wsi": "Ours (slide embedding, distilled)",
    "student_direct_tiles": "Ours (tiles, direct)",
    "student_direct_wsi": "Ours (slide embedding, direct)",
}

# the same arms again, short enough for a quadrant label and a monospace box.
# The legend has room for a sentence; those two do not.
SHORT_BY_ARM = {
    "kfre4": "Tangri",
    "kfre8": "KFRE-8",
    "kfre4_refit": "refit",
    "kfre8_refit": "refit-8",
    "jax_both": "ours",
    "jax_image": "ours",
    "jax_clinical": "ours",
    "cox_both": "ours",
    "cox_image": "ours",
    "cox_clinical": "ours",
    "student_distil_tiles": "ours",
    "student_distil_wsi": "ours",
    "student_direct_tiles": "ours",
    "student_direct_wsi": "ours",
}


def label_of(arm):
    return LABELS_BY_ARM.get(arm, arm)


def short_of(arm):
    return SHORT_BY_ARM.get(arm, arm)

HORIZONS = (2, 5)

REFERENCE_COLOUR = "#1f6fb4"
ARM_COLOUR = "#c8352b"
EVENT_COLOUR = "#c8352b"
CENSORED_COLOUR = "#b0b0b0"

# the citation under a figure describes the reference arm, so it is keyed by
# it. A reference with no entry gets no footnote rather than the wrong one.
FOOTNOTES = {
    "kfre4": ("Tangri Kidney Failure Risk Equation, 4-variable North American "
              "calibration\n(Tangri et al. JAMA 2011, PMID: 21482743)"),
    "kfre8": ("Tangri Kidney Failure Risk Equation, 8-variable North American "
              "calibration\n(Tangri et al. JAMA 2011, PMID: 21482743)"),
}


def configure(argv):
    """configs/figures/config.yaml, then `key=value` overrides."""
    return load_config("figures", argv)


def predictions(arm):
    """The per-patient validation risks one arm wrote, indexed by patient."""
    path = ROOT / "output" / f"predictions_validation_{arm}.csv"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run eval-kfre and eval-mlp first")
    return pd.read_csv(path).set_index("patient_id")


def cohort(arm, reference):
    """Validation rows with both arms' risks attached, on shared patients.

    A figure comparing two arms is only honest on the patients both could
    score, so patients only one of them scored are dropped and counted out
    loud rather than silently plotted as an unpaired comparison.
    """
    lab = one_per_patient(load_labels(LABELS))
    lab = lab[lab["split"] == "validation"].set_index("patient_id")
    ref, ours = predictions(reference), predictions(arm)

    shared = lab.index.intersection(ref.index).intersection(ours.index)
    dropped = len(lab) - len(shared)
    if dropped:
        print(f"  {dropped} of {len(lab)} validation patients are not scored by "
              f"both arms and are left out of the figure")

    d = lab.loc[shared, ["time_days", "event"]].copy()
    for horizon in HORIZONS:
        d[f"ref_{horizon}"] = ref.loc[shared, f"risk_{horizon}yr"]
        d[f"ours_{horizon}"] = ours.loc[shared, f"risk_{horizon}yr"]
    return d


def known_at(d, years):
    """Cases and controls at a horizon, the same split `auc_at` scores on.

    Cases failed by the horizon, controls were still followed at it. A patient
    censored before it has no known status and is in neither -- counting them
    as controls would invent survivors.
    """
    h = years * YEAR
    time, event = d["time_days"].to_numpy(float), d["event"].to_numpy(bool)
    return event & (time <= h), time >= h


def roc_points(risk, case, ctrl):
    """Empirical ROC over the cases and controls, one step per threshold.

    Ties are handled by sweeping unique risk values, so a threshold never
    splits patients who carry the same score.
    """
    a, b = risk[case], risk[ctrl]
    cuts = np.concatenate([[np.inf], np.unique(risk)[::-1], [-np.inf]])
    tpr = np.array([(a >= c).mean() for c in cuts])
    fpr = np.array([(b >= c).mean() for c in cuts])
    return fpr, tpr


def roc_figure(d, label, ref_label, footnote, path):
    """The reference against the arm, one panel per horizon, AUC from `auc_at`."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 8.4 * 0.72))
    time, event = d["time_days"].to_numpy(float), d["event"].to_numpy(bool)

    for ax, horizon in zip(axes, HORIZONS):
        case, ctrl = known_at(d, horizon)
        for col, colour, name in ((f"ref_{horizon}", REFERENCE_COLOUR, ref_label),
                                  (f"ours_{horizon}", ARM_COLOUR, label)):
            risk = d[col].to_numpy(float)
            fpr, tpr = roc_points(risk, case, ctrl)
            auc = auc_at(risk, time, event, horizon)
            ax.plot(fpr, tpr, color=colour, lw=2.2,
                    label=f"{name} (AUC = {auc:.3f})")

        ax.plot([0, 1], [0, 1], ls="--", lw=1.0, color="#bbbbbb")
        ax.set_title(f"{horizon}-yr kidney failure risk", fontsize=19,
                     fontweight="bold", pad=14)
        ax.set_xlabel("False positive rate (1 - specificity)", fontsize=11)
        ax.set_ylabel("True positive rate (sensitivity)", fontsize=11)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_axisbelow(True)
        # n is on the figure because it is double digits, and a reader who does
        # not see it will read these steps as if they came from a large cohort
        ax.legend(loc="lower right", fontsize=10.5, framealpha=0.95,
                  title=f"n = {case.sum() + ctrl.sum()} "
                        f"({case.sum()} events, {ctrl.sum()} event-free)",
                  title_fontsize=9)

    if footnote:
        fig.text(0.5, 0.015, footnote, ha="center", fontsize=10.5, style="italic")
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  wrote {path}")


def agreement(d, horizon, case, ctrl, short, ref_short):
    """The text of the agreement box: correlation, direction, counts."""
    ref = d[f"ref_{horizon}"].to_numpy(float)
    ours = d[f"ours_{horizon}"].to_numpy(float)
    above = ours > ref

    def pct(mask):
        return f"{100 * above[mask].mean():.1f}%" if mask.any() else "n/a"

    unknown = ~(case | ctrl)
    return "\n".join([
        "Agreement statistics:",
        "",
        f"Pearson r   = {stats.pearsonr(ref, ours).statistic:.4f}",
        f"Spearman rho = {stats.spearmanr(ref, ours).statistic:.4f}",
        "",
        f"% {short} > {ref_short} (above y=x):",
        f"  overall    = {pct(np.ones(len(ref), bool))}",
        f"  events     = {pct(case)}",
        f"  non-events = {pct(ctrl)}",
        "",
        "Cohort counts:",
        f"  total N    = {len(ref)}",
        f"  KF events  = {int(case.sum())}",
        f"  non-events = {int(ctrl.sum())}",
        f"  censored   = {int(unknown.sum())}",
        "  (all points plotted)",
    ])


def disagreement_figure(d, label, ref_label, short, ref_short, footnote, path):
    """The arm's risk against the reference's, one point per patient, quadrants at 0.5."""
    # the gap between panels is where each agreement box goes, as in the
    # reference figure -- inside the axes it lands on the quadrant labels
    fig, axes = plt.subplots(1, 2, figsize=(21.0, 10.48 * 0.78),
                             gridspec_kw=dict(wspace=0.42))

    for ax, horizon in zip(axes, HORIZONS):
        case, ctrl = known_at(d, horizon)
        unknown = ~(case | ctrl)
        ref = d[f"ref_{horizon}"].to_numpy(float)
        ours = d[f"ours_{horizon}"].to_numpy(float)

        # censored-before-horizon patients are drawn hollow rather than dropped
        # or coloured as survivors: their status at this horizon is not known
        ax.scatter(ref[unknown], ours[unknown], s=46, facecolors="none",
                   edgecolors=CENSORED_COLOUR, lw=1.1, zorder=2,
                   label=f"Censored before {horizon}yr")
        ax.scatter(ref[ctrl], ours[ctrl], s=44, color=CENSORED_COLOUR,
                   alpha=0.85, zorder=3, label="Non-event")
        ax.scatter(ref[case], ours[case], s=52, color=EVENT_COLOUR,
                   alpha=0.9, zorder=4, label=f"KF event ({horizon}yr)")

        ax.plot([0, 1], [0, 1], ls="--", lw=1.0, color="#444444", zorder=1)
        ax.axhline(0.5, ls="--", lw=1.8, color="#666666", zorder=1)
        ax.axvline(0.5, ls="--", lw=1.8, color="#666666", zorder=1)

        for x, y, text, colour in (
            (0.75, 0.90, "Agreed\nby both", "#1a3d66"),
            (0.25, 0.90, f"Only predicted\nby {short}", "#c8352b"),
            (0.75, 0.30, f"Only predicted\nby {ref_short}", "#3d7fbf"),
            (0.25, 0.10, "Agreed\nby both", "#1a3d66"),
        ):
            ax.text(x, y, text, ha="center", va="center", fontsize=15,
                    fontweight="bold", color=colour, zorder=5)

        ax.set_title(f"{horizon}-yr kidney failure risk", fontsize=20,
                     fontweight="bold", pad=14)
        ax.set_xlabel(f"{ref_label} predicted KF risk", fontsize=11)
        ax.set_ylabel(f"{label} predicted KF risk", fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2, lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(loc="lower right", fontsize=10, framealpha=0.95)

        ax.text(1.035, 0.995, agreement(d, horizon, case, ctrl, short, ref_short),
                transform=ax.transAxes, ha="left", va="top", fontsize=9.2,
                family="monospace", zorder=6,
                bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                          edgecolor="#cccccc"))

    if footnote:
        fig.text(0.5, 0.02, footnote, ha="center", fontsize=11, style="italic")
    fig.subplots_adjust(left=0.05, right=0.80, top=0.92, bottom=0.13)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  wrote {path}")


def main():
    cfg = configure(sys.argv[1:])
    out = ROOT / cfg.outdir
    out.mkdir(parents=True, exist_ok=True)

    ref_label, ref_short = label_of(cfg.reference), short_of(cfg.reference)
    footnote = FOOTNOTES.get(cfg.reference, "")
    for arm in cfg.arms:
        label, short = label_of(arm), short_of(arm)
        print(f"\n{arm} against {cfg.reference}")
        d = cohort(arm, cfg.reference)
        roc_figure(d, label, ref_label, footnote,
                   out / f"roc_{arm}.{cfg.format}")
        disagreement_figure(d, label, ref_label, short, ref_short, footnote,
                            out / f"disagreement_{arm}.{cfg.format}")

    print(f"\nthese are the validation split, which is {len(d)} patients. The"
          "\ncurves are step functions because that is what an ROC on this many"
          "\npatients is, and no interval is drawn because none is computed.\n")


if __name__ == "__main__":
    main()
