"""The teacher's reference row for the rotation table, on the SAME 139 biopsies.

WHY THIS IS A SCRIPT AND NOT A NOTE

The rotation table has no KFRE row -- a population defined by KFRE-4 being
incomputable cannot have one -- so the teacher is the only reference line under
the four image arms, and its three numbers are printed in the paper. A number in
a table needs a producer in the repository; this was a `.scratch/` one-off, which
is how a published cell comes to have no way back to the code that made it.

THE POPULATION IS `rotating_patients`, NOT `~kfre4`

Those two differ by one biopsy: the cohort's repeat-biopsy patient has a second,
computable biopsy, so they are reachable by KFRE-4 and the rotation excludes
them. Scoring the teacher on 140 and printing it beside four arms scored on 139
would be an off-by-one nobody catches in a caption. It is not a rounding
difference either -- it moves C from 0.789 to 0.800 and the five-year AUROC from
0.832 to 0.856, because the dropped biopsy is a five-year control the teacher
ranks above most of the cases.

THE HORIZON BINDING IS `eval_kfre.score`

`score` takes the ranking arrays as a required mapping, so a two-year AUROC here
cannot be handed the five-year risk. Same binding as every other arm.

THE VERIFICATION IS AN ASSERT, NOT A PRINT

The same pass also scores the paper's held-out 76 and REFUSES to write if it does
not reproduce the published 0.876 / 0.946 / 0.953. The teacher checkpoint differs
run to run on the cluster GPU, so "a teacher" scored here is not evidence about
the one the students distilled from; only the shipped checkpoint is.

    python scripts/teacher_on_the_rotation.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import jax.numpy as jnp

import spie
assert Path(spie.__file__).resolve().is_relative_to(ROOT), spie.__file__

from spie.config import COHORT_LABELS
from spie.data.rotate_holdout import rotating_patients
from spie.evaluate import harness as H
from spie.evaluate.eval_kfre import score
from spie.evaluate.eval_teacher import load_teacher
from spie.models import hazard

HISTORY = ROOT / "output/history_imaged_365d_v32.npz"
CHECKPOINT = ROOT / "output/checkpoints/teacher_history_365d_seed101.npz"
OUT = ROOT / "output/rotation/teacher_reference.csv"

# Table A, the published row. Three decimals is the table's own precision.
PUBLISHED_76 = {"C": 0.876, "AUROC_2y": 0.946, "AUROC_5y": 0.953}


def risks(model, meta, z):
    x, m = np.asarray(z["x"], "float32"), np.asarray(z["m"], "float32")
    gap, vis = np.asarray(z["gap"], "float32"), np.asarray(z["visit_mask"], "float32")
    static = np.asarray(z["static"], "float32")
    zz = np.where(m > 0, (x - meta["centre"]) / meta["scale"], 0.0).astype("float32")
    gg = np.where(vis > 0, gap / float(meta["gap_scale"]), 0.0).astype("float32")
    out = []
    for s in range(0, len(zz), 2048):
        sl = slice(s, s + 2048)
        out.append(np.asarray(model(jnp.asarray(zz[sl]), jnp.asarray(m[sl]),
                                    jnp.asarray(gg[sl]), jnp.asarray(vis[sl]),
                                    jnp.asarray(static[sl]), deterministic=True)))
    return hazard.risks_at(np.concatenate(out), H.RISK_HORIZONS)


def row(sub, label):
    t, e = sub.time_days.to_numpy(float), sub.event.to_numpy(bool)
    rank = {h: sub[f"r{h:g}"].to_numpy(float) for h in H.AUC_HORIZONS}
    s = dict(score(rank, sub.r2.to_numpy(float), sub.r5.to_numpy(float), t, e, None))
    return {"population": label, "n": len(sub), "events": int(e.sum()),
            "C": s["c_index"],
            "AUROC_2y": s["auc_2yr"], "n_2yr": s["n_2yr"],
            "AUROC_5y": s.get("auc_5yr"), "n_5yr": s["n_5yr"]}


def main():
    for p in (HISTORY, CHECKPOINT, COHORT_LABELS):
        if not p.exists():
            raise SystemExit(f"REFUSING: no {p}. Run the cohort and teacher stages first.")

    lab = pd.read_csv(COHORT_LABELS, dtype={"patient_id": str, "bkey": str})
    rot_bkey = set(lab.loc[lab.patient_id.isin(set(rotating_patients(lab))), "bkey"])

    z = np.load(HISTORY, allow_pickle=False)
    assert bool(z["imaged"]), "this is the EHR history, not the imaged one"
    model, meta = load_teacher(CHECKPOINT)
    assert [str(s) for s in z["labs"]] == [str(s) for s in meta["labs"]]
    assert int(z["window"]) == int(meta["window"])

    r = risks(model, meta, z)
    d = pd.DataFrame({
        "bkey": [str(s) for s in z["bkey"]],
        "split": [str(s) for s in z["image_split"]],
        "time_days": np.asarray(z["time_days"], float),
        "event": np.asarray(z["event"]).astype(bool),
    })
    for h in H.RISK_HORIZONS:
        d[f"r{h:g}"] = r[float(h)]

    rot = d[d.bkey.isin(rot_bkey)]
    if len(rot) != len(rot_bkey):
        raise SystemExit(
            f"REFUSING: {len(rot_bkey)} rotation biopsies but {len(rot)} of them "
            f"carry a history tensor. The reference row would be on a subset "
            f"wearing the population's name.")

    check = row(d[d.split == "validation"], "paper's held-out 76")
    off = {k: (check[k], v) for k, v in PUBLISHED_76.items()
           if abs(check[k] - v) > 5e-4}
    if off:
        raise SystemExit(
            f"REFUSING: this checkpoint does not reproduce Table A on the 76: "
            f"{off}. It is not the teacher the students distilled from, so its "
            f"number on the 139 is about a different model.")

    t = pd.DataFrame([row(rot, "rotation's 139"), check])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
