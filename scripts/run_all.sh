#!/usr/bin/env bash
#
# Every experiment behind a reported number, in dependency order, from the
# extracts to the figures.
#
#   scripts/run_all.sh            run every stage
#   scripts/run_all.sh --list     what the stages are and what each one fills
#   scripts/run_all.sh teacher student figures    run only those, in that order
#   scripts/run_all.sh --dry-run  print the exact command every stage would run
#
# ONE EXPERIMENT AT A TIME
#
# A stage name runs that stage and nothing else, so `run_all.sh student` is the
# script for the student experiment. `--dry-run` prints the exact invocation
# behind each one, which is the thing to copy when running a single arm by hand
# with one key changed.
#
# WHY THIS EXISTS
#
# Every number reported so far came from a different tree. Table 1 was produced
# on one checkout, the teacher row on a second, the student rows on a third, and
# reconciling them afterwards is not reproduction -- it is bookkeeping over runs
# that can no longer be repeated. One script, run once, on one commit, is what
# makes a table quotable.
#
# Stages are separate because their costs differ by three orders of magnitude:
# `compile` reads 19.8M encounter rows and is done once per re-extraction,
# `figures` takes seconds and is redrawn constantly. Naming a stage runs that
# stage and nothing else.
#
# EVERY STAGE IS SEEDED AND WRITES ITS PROVENANCE. `$OUT/PROVENANCE.txt`
# records the commit, the host, the environment and the start time, so a
# results file can always be traced back to the tree that produced it.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${SPIE_OUT:-$ROOT/output}"

# The teacher checkpoint and the imaged history build. Both are written by
# earlier stages, and both are named here rather than inside the stage that
# needs them, because the student stage is the one people run on its own.
CKPT="${SPIE_CKPT:-$OUT/checkpoints}"
TEACHER="${SPIE_TEACHER:-$CKPT/teacher_history_365d_seed101.npz}"
IMAGED="${SPIE_IMAGED:-$OUT/history_imaged_365d_v32.npz}"

# ---- the stages -----------------------------------------------------------
#
# name | what it fills | roughly how long
#
# THE TIMES BELOW WERE MEASURED AT THREE FIT SEEDS, with a repeated
# cross-validation inside `naive` and `image` that no longer exists. The fitting
# part of a biopsy-side stage scales with the seed list, so read `naive`,
# `image` and `student` as "per three seeds" and multiply by however many
# `configs/<stage>/config.yaml` carries. `kfre`, `bootstrap` and `figures` do
# not fit anything and do not move.
#
# Arithmetic off one measured anchor, and not itself a measurement. Time the
# next full run and replace this.

STAGES=(
  "compile   | nothing directly -- everything below reads compiled/  | hours, once per re-extraction"
  "cohort    | data/labels.csv and the teacher's per-visit tensors   | ~1 h"
  "kfre      | the published KFRE row, and the reference predictions | ~20 min"
  "teacher   | the teacher row, and the checkpoint the student needs | ~30 min, GPU"
  "naive     | the clinical and morphometry baseline rows            | ~30 min, GPU"
  "image     | the two direct-supervision tissue rows                | ~60 min, GPU"
  "student   | the distilled rows: two tissue, one morphometry       | ~25 min, GPU"
  "bootstrap | intervals on the distilled-minus-direct differences   | ~1 min, CPU"
  "figures   | the disagreement and ROC figures, and calibration     | seconds"
)

# THERE IS NO CROSS-VALIDATION LEFT TO PASS A FLAG TO (2026-08-12). Only
# held-out test numbers are reported (DECIDED 2026-08-11), so the CV paths are
# deleted rather than switched off: `naive` and `image` still ran one at the
# first seed, `tabular` ran one unconditionally, and none of it went on a table.
# This comment used to say "no stage passes cv=true", which was true of the
# script and false of the run -- a behaviour asserted in a comment and enforced
# nowhere. `test_nothing_cross_validates_any_more` is what enforces it now.
#
# EVERY BIOPSY-SIDE STAGE FITS THE SAME SEED LIST and reports its mean
# (2026-08-11). `naive` and `image` used to fit one, at 42, while `student`
# fitted three, and rows from all of them went into one table: the paper's
# central negative result was a single draw of training noise beside positive
# results that were means of three.
#
# THE LIST LIVES IN `configs/<stage>/config.yaml` AND NOT IN THIS COMMENT. It
# said "three seeds -- 101, 202, 303" until 2026-08-12, by which time the three
# biopsy-side configs carried twenty, so the estimate of how long a stage takes
# was off by most of a factor of seven and the sentence read as a specification.
# `test_the_configs_carry_one_seed_set_on_the_biopsy_side` is what enforces that
# the three agree; nothing enforces a number written here.
#
# `cohort.seed: 42` is a DIFFERENT seed and is not in that list. It draws the
# development/validation split, once, into a column of data/labels.csv that
# every stage reads and none redraws. Changing it invalidates every number in
# the paper; changing the fit seeds only re-noises one.

list_stages() {
  echo "stage      | fills                                                 | cost"
  echo "-----------+-------------------------------------------------------+------"
  printf '%s\n' "${STAGES[@]}"
  cat <<'EOF'

Not in this script, and not going to be (DECIDED 2026-08-11):

  B1/B2     history + image, teacher-initialised
  C1/C2     the same, randomly initialised -- the paired control for B1/B2

Those four rows are dropped from the paper rather than pending. A fused
student sees the teacher's own inputs, so its distillation target is a
deterministic function of its input: the history branch drives the loss to
near zero on its own and the image branch gets almost no gradient. They would
therefore be the only outcome-trained image rows in a table organised on the
target, and they would top it while answering a question the paper does not
ask -- it assumes tissue and nothing else at inference. That is one sentence
in Discussion, not four rows.

  S1        morphometry distilled -- WRITTEN 2026-08-11, in the student stage
EOF
}

provenance() {
  mkdir -p "$OUT"
  {
    echo "commit:  $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo 'not a git checkout')"
    echo "branch:  $(git -C "$ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '-')"
    echo "dirty:   $(git -C "$ROOT" status --porcelain 2>/dev/null | wc -l | tr -d ' ') modified files"
    echo "host:    $(hostname)"
    echo "python:  $(command -v python)"
    # WHICH spie, not just which python. An editable install elsewhere on the
    # machine shadows the tree this script is standing in, and then the run is
    # attributable to a checkout nobody named. Resolved the way the stages
    # resolve it, from $ROOT, so this line is the answer for them too.
    echo "spie:    $(cd "$ROOT" && python -c 'import spie, pathlib; print(pathlib.Path(spie.__file__).resolve())' 2>/dev/null || echo 'not importable')"
    echo "started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "SPIE_DATA: ${SPIE_DATA:-unset, falling back to configs/base_config.yaml roots}"
    echo "stages:  $*"
  } | tee "$OUT/PROVENANCE.txt"
  echo
}

# The tests are a gate and not a courtesy: they are the only check that the
# padding mask, the hazard head and the converters still do what every number
# below assumes. `run.py` rather than pytest because the cluster environment
# has no pytest.
#
# Note the exit status is taken from python and NOT from a pipeline ending in
# `tail`, which is how the same gate in the older slurm scripts silently passed
# while four tests failed.
gate() {
  echo "=== gate: unit tests ==="
  python "$ROOT/tests/run.py" > "$OUT/tests.log" 2>&1 || {
    echo "TESTS FAILED -- see $OUT/tests.log. Refusing to run experiments on"
    echo "a tree whose unit tests do not pass; every number below would be"
    echo "unattributable. Override deliberately with SPIE_SKIP_TESTS=1."
    [ "${SPIE_SKIP_TESTS:-0}" = "1" ] || exit 1
  }
  tail -1 "$OUT/tests.log"
  echo
}

# Which stages need a GPU. `preflight` runs only when one of them is wanted, so
# `run_all.sh bootstrap` on a laptop is not asked for a card it does not need.
GPU_STAGES="teacher naive image student"

# THE CARD, BEFORE ANY OF IT. Ten seconds against a stage that is half an hour.
#
# This project has only ever run on the L4. A different card is a different jax
# backend build, and the failure mode of a backend that loads but cannot compile
# is not an import error at second one -- it is a crash inside the first
# training step, after the cohort stage has spent its time and the allocation
# has spent a chunk of its wall clock. On 2026-08-12 a b200 was queued for a
# 20-seed pass and this check did not exist; I described it in a channel message
# as though it did, which is its own lesson.
#
# It asserts three things and prints all of them: that jax sees a device, that
# the device is not the CPU fallback, and that a matmul on it actually returns.
# The last is the one that matters -- `jax.devices()` succeeding proves the
# plugin loaded, not that XLA can compile for the architecture.
preflight() {
  echo "=== preflight: the card ==="
  # NOT through `x`. `--dry-run` prints the experiments a run would perform, and
  # this is a check rather than one -- `tests/test_run_all.py` reads every
  # `python ...` line out of that output and asserts it is a `python -m module`
  # invocation with `key=value` overrides, which a heredoc is not. Printing it
  # there put four convention tests on a line that is not a stage.
  if [ "${DRY:-0}" = 1 ]; then
    echo "  (checks jax sees a GPU and can compile a matmul on it; not a stage)"
    echo
    return 0
  fi
  python - <<'PY'
import sys
import jax
import jax.numpy as jnp

devs = jax.devices()
print(f"jax {jax.__version__}, devices: {devs}")
kinds = {d.platform for d in devs}
if kinds == {"cpu"}:
    print("REFUSING: jax sees only CPU. A GPU stage on the CPU backend is not "
          "slow, it is a different experiment's runtime and will not finish "
          "inside the allocation. Set JAX_PLATFORMS deliberately if that is "
          "really what you want.")
    sys.exit(1)
d = devs[0]
print(f"  device 0: {d.platform} {d.device_kind}")
# a compile and a transfer, not just an enumeration
a = jnp.ones((512, 512), jnp.float32)
out = float((a @ a).sum())
assert out == 512.0 ** 3, out
print(f"  512x512 matmul on {d.device_kind}: ok")
PY
  echo
}

# Every experiment goes through `x`, so that --dry-run prints the exact command
# a stage would run rather than a description of it. That is what makes one
# experiment reproducible on its own: copy the line, change one key, run it.
x() {
  if [ "${DRY:-0}" = 1 ]; then printf '  %s\n' "$*"; else "$@"; fi
}

# Stages run `python -m <module>`, not the console script of the same name.
# The console scripts only exist where the package was installed, and a tree
# staged onto a cluster by copying it is not installed: on 2026-08-11 a full
# rerun died at `build-history: command not found` after the cohort stage,
# because the environment carried three of the sixteen entry points from an
# install several months stale. `python -m` runs the tree it is standing in,
# which is the tree the run is meant to be attributable to.
m() {
  x python -m "$@"
}

run_compile() {
  m spie.data.convert
  m spie.data.convert_pathology
  m spie.data.convert_structured
}

run_cohort() {
  m spie.data.build_cohort
  m spie.data.history
  # --out, and not the module default. `history.main` defaults to
  # `data_root()/compiled/`, which is the shared mount, while line 45 points
  # the student stage at `$OUT`. So the cohort stage wrote the imaged build
  # where nothing read it and the student stage died an hour later with
  # "no imaged history at $OUT/..." -- naming a file the run had already
  # built, forty minutes earlier, somewhere else.
  #
  # Writing it under $OUT also stops a reproduction run from overwriting a
  # shared compiled artefact as a side effect, which it did on 2026-08-11.
  m spie.data.history --imaged --out "$IMAGED"
}

# THE PUBLISHED COEFFICIENTS, AND NOTHING REFITTED. `eval_kfre` can also
# re-estimate KFRE-4 and KFRE-8 at each site (`source=refit`), which is the
# six-arm sweep this script used to run; no row of it is in the paper and it is
# no longer invoked. The module keeps the path -- removing it would be surgery
# inside the module that produces the published KFRE-4 row, which is the one
# thing this stage exists for.
run_kfre() {
  # the pooled imaged fit -- Table 1 and the reference prediction files every
  # figure is drawn against. Stays in $OUT, where everything downstream reads.
  m spie.evaluate.eval_kfre outdir="$OUT"
}

run_teacher() {
  m spie.evaluate.eval_teacher outdir="$OUT" save_to="$CKPT"
}

# The two morphometry widths, as (name, sheets) pairs. A workbook sheet is a
# feature family, so a width is a choice of families and not a hyperparameter:
#
#   42  distance transform + morphological -- shape and size, what a
#       pathologist would recognise
#   72  those plus colour and texture, everything bar the bounding boxes
#
# Both are run because which one is right is the question, not an assumption.
# The names differ because eval_mlp writes its files by `name` and the two runs
# are one comparison -- under one name the second silently replaces the first.
# `<suffix>:<sheets>`, and the empty suffix is the 42 -- so the 42's files keep
# the names `mlp` and `distil` that every downstream reader already uses, and
# only the new width needs a new name.
MORPH_WIDTHS=":dt,morph 72:dt,morph,color,texture"

run_naive() {
  m spie.evaluate.eval_mlp features=clinical outdir="$OUT" save_to="$CKPT"
  for w in $MORPH_WIDTHS; do
    m spie.evaluate.eval_mlp features=pathology_features \
      name="mlp${w%%:*}" morphometry_sheets="${w#*:}" \
      outdir="$OUT" save_to="$CKPT"
  done
  # The forest and the ridge Cox stay at the config's width. They are the
  # tabular BASELINE table, scored against KFRE on their own rows, and not one
  # of the direct/distilled rows the width comparison is about.
  m spie.evaluate.eval_tabular outdir="$OUT" save_to="$CKPT"
}

run_image() {
  m spie.evaluate.eval_image outdir="$OUT" save_to="$CKPT"
}

# Every arm whose TARGET is the teacher, which is the axis the results table is
# organised on. S1 is here rather than in `naive` for that reason and for one
# practical one: it needs the teacher checkpoint, and `naive` is a stage people
# run on its own without having fitted a teacher.
run_student() {
  if [ "${DRY:-0}" != 1 ] && [ ! -f "$TEACHER" ]; then
    echo "no teacher checkpoint at $TEACHER -- run the teacher stage first,"
    echo "or point SPIE_TEACHER at one."
    exit 1
  fi
  for rep in tiles wsi; do
    m spie.evaluate.eval_student representation="$rep" outdir="$OUT" save_to="$CKPT" \
      teacher="$TEACHER" imaged_history="$IMAGED"
  done
  # S1: the same distillation on morphometry, at both widths, so that each
  # distilled row has a direct row of the SAME features to be contrasted
  # against. `name=distil*` keeps them off the direct arms' files -- each pair
  # is one comparison and under one name the second run replaces the first.
  for w in $MORPH_WIDTHS; do
    m spie.evaluate.eval_mlp features=pathology_features \
      name="distil${w%%:*}" morphometry_sheets="${w#*:}" \
      outdir="$OUT" save_to="$CKPT" teacher="$TEACHER" imaged_history="$IMAGED"
  done
}

# THE SIX CI CELLS AT THE FOOT OF TABLE 1. The table reports a point estimate
# per arm with nothing around it, so the distillation claim rests on the reader
# agreeing that 0.142 on 76 biopsies is large. This resamples those 76,
# paired -- one draw of patients scored by both arms, because both arms score
# the same biopsies and an unpaired resample would throw that away and
# understate the finding.
#
# It emits every comparison on THREE populations -- read the `population`
# column, and take `full`. The other two are the held-out biopsies with a
# demonstrated eGFR below 60 and the difference between the two populations;
# no row of either is in the paper. They are the shipped models RESCORED,
# nothing refitted, and are left in place for the same reason the morphometry
# arms are: this is one module and the population it reports is a keyword
# argument, not a stage.
#
# CPU, a minute, and it reads only the prediction files the stages above have
# already written. It comes after `student` for that reason and not for any
# other; run it alone against a finished output directory and it gives the same
# answer.
run_bootstrap() {
  m spie.evaluate.paired_bootstrap outdir="$OUT"
}

# Drawing needs the [figures] extra, and the cluster environment does not have
# it -- `ml` has jax and no matplotlib. So this stage warns and returns rather
# than failing the run: the expensive stages have already written the
# prediction CSVs by the time it is reached, and those are all a figure needs.
# Draw them afterwards from any checkout that has matplotlib.
run_figures() {
  if [ "${DRY:-0}" != 1 ] && ! python -c 'import matplotlib' 2>/dev/null; then
    echo "no matplotlib here -- skipping figures. The prediction CSVs in $OUT"
    echo "are what they are drawn from, so run this stage from a checkout with"
    echo "  pip install -e '.[figures]'"
    return 0
  fi
  # the results figure is the tile student against published KFRE-4
  m spie.evaluate.figures 'arms=[student_distil_tiles]' reference=kfre4
  m spie.evaluate.figures 'arms=[student_distil_wsi]' reference=kfre4
  m spie.evaluate.calibration
  m spie.evaluate.competing_death
}

# ---- driver ---------------------------------------------------------------

main() {
  case "${1:-}" in
    --list|-l) list_stages; return 0 ;;
    --help|-h) sed -n '2,28p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; return 0 ;;
    --dry-run|-n) DRY=1; shift ;;
  esac

  local wanted=("$@")
  if [ ${#wanted[@]} -eq 0 ]; then
    wanted=(compile cohort kfre teacher naive image student bootstrap figures)
  fi

  if [ "${DRY:-0}" = 1 ]; then
    echo "Would run, in this order. Each line is a complete experiment and"
    echo "runs on its own; key=value overrides that arm's config file."
    echo
  else
    provenance "${wanted[@]}"
    gate
  fi

  # BEFORE the stage loop, so a card that cannot compile costs ten seconds
  # rather than the first GPU stage. Only when a GPU stage is actually wanted.
  for stage in "${wanted[@]}"; do
    case " $GPU_STAGES " in
      *" $stage "*) preflight; break ;;
    esac
  done

  for stage in "${wanted[@]}"; do
    if ! declare -F "run_$stage" > /dev/null; then
      echo "no such stage: $stage"; list_stages; exit 1
    fi
    echo "=== $stage ==="
    local t0=$SECONDS
    "run_$stage"
    [ "${DRY:-0}" = 1 ] || echo "=== $stage done in $((SECONDS - t0))s ==="
    echo
  done

  [ "${DRY:-0}" = 1 ] && return 0

  # Named stages are the normal way to run this on a cluster -- the default
  # list contains `compile`, which is hours, and `figures`, which needs a
  # matplotlib the GPU environment does not have. So the summary below is
  # usually printed after a HAND-TYPED subset, and on 2026-08-11 that subset
  # was typed before `bootstrap` existed and silently omitted it. The run
  # finished, exit 0, every table file present, and no interval anywhere.
  #
  # A table without its intervals is exactly the thing a reader cannot tell
  # from a table with them, so this says so rather than listing the file as
  # though it were there.
  if [ ! -f "$OUT/paired_bootstrap.csv" ]; then
    echo "NOTE: $OUT/paired_bootstrap.csv is missing, so no reported"
    echo "difference has an interval behind it. Run:  scripts/run_all.sh bootstrap"
    echo
  elif [ -n "$(find "$OUT" -maxdepth 1 -name 'student_*.csv' -newer "$OUT/paired_bootstrap.csv" -print -quit 2>/dev/null)" ]; then
    echo "NOTE: $OUT/paired_bootstrap.csv is OLDER than the metrics it summarises,"
    echo "so its intervals belong to a previous fit. Run:  scripts/run_all.sh bootstrap"
    echo
  fi

  cat <<EOF
Every stage finished. A table is transcribed by hand from the files in
$OUT -- deliberately, because deciding which arms a table reports is an
editorial judgement and not something a script should make silently.

  $OUT/kfre_metrics.csv         the published KFRE-4 row of Table 1
  $OUT/student_tiles.csv        the tile arms, distilled and direct
  $OUT/student_wsi.csv          the slide-embedding arms, same two
  $OUT/image_metrics.csv        the direct-supervision rows
  $OUT/mlp_metrics_mlp_*.csv    the naive baseline rows
  $OUT/mlp_metrics_distil_*.csv S1, morphometry distilled
  $OUT/mlp_predictions_*.csv    the same arms' per-seed validation risks,
                                unaveraged, for a paired interval
  $OUT/paired_bootstrap.csv     intervals on every distilled-minus-direct
                                difference and on the contrast between them,
                                on three populations -- read the \`population\`
                                column and take \`full\`, which is the six CI
                                cells at the foot of Table 1. Neither of the
                                other two is in the paper.

EVERY ROW OF THE FILES ABOVE IS ONE SEED, AND THE REPORTED NUMBER IS THE MEAN
OF THEM. student_*.csv, image_metrics.csv and mlp_metrics_*.csv all carry a
\`seed\` column with one row per fit; each module prints the mean explicitly at
the end of its own log, and that printed line is the number the table takes.
Transcribing a single row is how a one-seed number ends up on a page.
  $OUT/figures/                 the figures

results/ holds the four files the tests read back, and a stage never writes
there: a run's outdir must not be the committed tree, or a half-finished pass
silently becomes what the gate checks against. So after a run that is meant to
replace a published table, copy them across deliberately:

  $OUT/arm_intervals.csv        -> results/arm_intervals.csv
  $OUT/paired_bootstrap.csv     -> results/paired_bootstrap.csv

The other two are Table 2's and this script does not write them. Neither does
run_rotation.sh on its own: it runs the folds, and the pooling that turns five
folds into the reported estimate is a separate command it only PRINTS -- and
under DRY=1 it exits before printing it. So all three, in order:

  scripts/run_rotation.sh
  python -m spie.evaluate.pool_rotation --base ROT --out ROT
  python scripts/teacher_on_the_rotation.py

and then copy:

  ROT/rotation_pooled.csv       -> results/rotation_pooled.csv
  ROT/teacher_reference.csv     -> results/teacher_reference.csv

ROT IS NOT \$OUT/rotation, AND THOSE THREE COMMANDS DO NOT READ \$OUT.
run_rotation.sh takes SPIE_ROTATION_OUT and falls back to output/rotation;
teacher_on_the_rotation.py hardcodes output/rotation and has no override at
all. At the default every path here agrees and this block is literal. Move
SPIE_OUT and only the two lines above move -- which is not hypothetical,
because run_rotation.sh sets SPIE_OUT per fold and calls this script, so a
real rotation prints this summary once per fold with \$OUT pointing into
that fold. The pooling is over all five folds and belongs to none of them.

Until that copy is made the gate is checking the tables as SHIPPED, which is
what it is for.
EOF
}

main "$@"
