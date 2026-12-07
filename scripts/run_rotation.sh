#!/usr/bin/env bash
#
# The held-out rotation over the biopsies no KFRE-4 can score.
#
#   scripts/run_rotation.sh              all five folds
#   scripts/run_rotation.sh 0 3          only folds 0 and 3
#   DRY=1 scripts/run_rotation.sh        print what each fold would run
#
# Five separate runs of `run_all.sh image student`, each against a labels file
# whose `split` column holds out one fifth of those biopsies and whose every
# other column is byte-identical to data/labels.csv. Their out-of-fold
# predictions are pooled into ONE estimate on the 139 by
# `spie.evaluate.pool_rotation`, which is where every reported number comes
# from -- no fold's number is read on its own.
#
# See spie/data/rotate_holdout.py for why this is a rotation and not a 30-patient
# holdout, and why it is not cross-validation.
#
# WHAT IS SHARED ACROSS FOLDS, AND WHY
#
# The teacher and the imaged history build. The teacher trains on EHR patients
# with every imaged patient excluded (leakage rule 1), so it cannot see a fold's
# held-out biopsies whichever fold they are in -- it is fold-invariant by
# construction, and refitting it five times would add noise belonging to no
# question this experiment asks. Both are passed in rather than rebuilt, and
# this script REFUSES to start without them: discovering a missing checkpoint at
# the student stage of fold 0 costs the image stage that ran before it.
#
# WHAT IS NOT SHARED
#
# Everything else. Each fold gets its own $SPIE_OUT, so its checkpoints,
# metrics and prediction files cannot land on another fold's. A fold reading
# another fold's predictions is the one failure here that would produce a
# plausible table.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FOLDS="${FOLDS:-5}"
BASE_OUT="${SPIE_ROTATION_OUT:-$ROOT/output/rotation}"

# The published run's teacher and imaged build. Named here, checked here.
TEACHER="${SPIE_TEACHER:-$ROOT/output/checkpoints/teacher_history_365d_seed101.npz}"
IMAGED="${SPIE_IMAGED:-$ROOT/output/history_imaged_365d_v32.npz}"

wanted=("$@")
if [ ${#wanted[@]} -eq 0 ]; then
  wanted=()
  for ((j = 0; j < FOLDS; j++)); do wanted+=("$j"); done
fi

if [ "${DRY:-0}" != 1 ]; then
  for f in "$TEACHER" "$IMAGED"; do
    if [ ! -f "$f" ]; then
      echo "REFUSING: no $f"
      echo "The rotation reuses the published run's teacher and imaged history"
      echo "rather than rebuilding them. Stage them into output/ first, or point"
      echo "\$SPIE_TEACHER / \$SPIE_IMAGED at them."
      exit 1
    fi
  done
fi

echo "rotation over $FOLDS folds -> $BASE_OUT"
echo "  teacher: $TEACHER"
echo "  imaged:  $IMAGED"
echo "  folds:   ${wanted[*]}"
echo

for j in "${wanted[@]}"; do
  d="$BASE_OUT/fold$j"
  echo "=============================== fold $j -> $d"
  if [ "${DRY:-0}" = 1 ]; then
    echo "  python -m spie.data.rotate_holdout --fold $j --out $d/labels.csv"
    echo "  SPIE_LABELS=$d/labels.csv SPIE_OUT=$d run_all.sh image student"
    continue
  fi
  mkdir -p "$d"
  python -m spie.data.rotate_holdout --fold "$j" --out "$d/labels.csv"

  # SPIE_LABELS is the whole mechanism: it moves the split every stage fits and
  # scores on, resolved once in spie/config.py so no module can disagree about
  # it. SPIE_CKPT is deliberately NOT set -- run_all.sh derives it from
  # SPIE_OUT, so each fold's weights stay with that fold's outputs.
  SPIE_LABELS="$d/labels.csv" \
  SPIE_OUT="$d" \
  SPIE_TEACHER="$TEACHER" \
  SPIE_IMAGED="$IMAGED" \
    "$ROOT/scripts/run_all.sh" image student
  echo "=============================== fold $j done"
  echo
done

if [ "${DRY:-0}" = 1 ]; then exit 0; fi

cat <<EOF
All requested folds finished. NOTHING IS REPORTED FROM A SINGLE FOLD -- pool
them into the one held-out estimate on the 139:

  python -m spie.evaluate.pool_rotation --base $BASE_OUT --out $BASE_OUT

Each fold also scored the paper's held-out 76, which is not reported: it is the
diagnostic that says fitting on 192 rather than 220 biopsies did not break the
arms. pool_rotation prints it beside the pooled result.
EOF
