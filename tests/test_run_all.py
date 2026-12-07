"""Every command `run_all.sh` would issue is one its module can actually take.

This file exists because the reproduction run has now died twice on the same
kind of defect, both times after a stage had already succeeded, and both times
on something no test could see:

  - `build-history: command not found`, because three stages invoked console
    scripts that only exist where the package was installed. Fixed by running
    `python -m`; nothing checked that they all did.
  - a merge step invoked as `<module> outdir=$OUT`, which argparse read as one
    positional directory literally named `outdir=/.../output`. It then rejected
    the run with "no metrics at outdir=/.../output/kfre_metrics.csv" -- naming a
    path eval_kfre had written a line earlier, because the path in the message
    was not that path. (That step was the KFRE refit sweep, which is no longer
    run; the calling-convention hole it opened is what this file closes.)

Both are the same bug: the script and the module disagree about the calling
convention, and nothing but a two-hour GPU run says so. `--dry-run` already
prints the exact commands, so the check is cheap -- it just has to be made.

WHAT THIS DOES NOT DO. It does not run the stages, so it cannot tell whether a
key is spelled right or a path exists. It checks the convention only: the thing
that is invisible in review and fatal an hour into a run.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_all.sh"

KEY_VALUE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def stage_names():
    """Every stage the script advertises, read off `--list`.

    Read rather than listed here on purpose. `--dry-run` with no arguments runs
    the DEFAULT stage list, so an opt-in stage advertised by `--list` and absent
    from that list would have its calling convention checked by nothing. There
    is no such stage today -- the G3a+ run was the last one -- and reading the
    advertised names rather than the default ones is what keeps it that way.
    """
    r = subprocess.run(["bash", str(SCRIPT), "--list"],
                       capture_output=True, text=True, check=True)
    names = []
    for line in r.stdout.splitlines():
        if "|" not in line or line.lstrip().startswith(("stage", "-")):
            continue
        name = line.split("|", 1)[0].strip()
        if name.isidentifier():
            names.append(name)
    assert names, "--list advertised no stages at all"
    return names


def every_command():
    """The same, over every advertised stage and not just the default ones."""
    return commands(*stage_names())


def commands(*stages):
    """Every experiment `--dry-run` prints, as an argv list.

    **Run with every SPIE_ override stripped, and that is not hygiene.** Those
    variables exist so an operator can point a stage at an artefact some other
    run produced -- which is exactly what `run_rotation.sh` does when it hands
    every fold the published teacher and imaged history, and it is legitimate.
    But then
    `imaged_history=` names a path no stage in this script writes, and the
    producer/consumer check below fires on a deliberate act.

    That happened on 2026-08-11: the gate failed on the cluster inside a job
    that had exported SPIE_TEACHER and SPIE_IMAGED on purpose. The assertion
    was true and the question was wrong. What this file is for is whether
    `run_all.sh` is internally consistent, so it reads the script's own
    defaults and never the environment it happens to be run in.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPIE_")}
    r = subprocess.run(["bash", str(SCRIPT), "--dry-run", *stages],
                       capture_output=True, text=True, check=True, env=env)
    out = []
    for line in r.stdout.splitlines():
        line = line.strip()
        # stage headers and the preamble are the only other lines it prints
        if line.startswith("python ") or line.startswith("python3 "):
            out.append(shlex.split(line))
    assert out, "--dry-run printed no commands at all"
    return out


def source_of(module):
    spec = importlib.util.find_spec(module)
    assert spec and spec.origin, f"{module} is not importable"
    return Path(spec.origin).read_text()


def test_every_stage_runs_python_m_and_not_a_console_script():
    """A tree staged onto a cluster by copying it is not installed, so the
    entry points are whatever some older `pip install -e` left behind."""
    for argv in every_command():
        assert argv[:2] == ["python", "-m"], (
            f"{' '.join(argv)} is not `python -m`, so it runs whichever "
            f"install happens to be on PATH rather than this tree")


def test_no_stage_is_called_in_the_wrong_convention():
    """The one that killed the 2026-08-11 run.

    An argparse module handed `outdir=/path` does not fail -- it accepts it as
    a positional and goes wrong later, somewhere that reads nothing like a
    calling-convention error. That is why this is asserted rather than left to
    the run to discover.
    """
    for argv in every_command():
        module = argv[2]
        src = source_of(module)
        uses_dotlist = "load_config(" in src
        uses_argparse = "ArgumentParser" in src
        args = argv[3:]
        assert uses_dotlist or uses_argparse, (
            f"{module} parses argv some third way; teach this test about it")

        if uses_argparse and not uses_dotlist:
            bad = [a for a in args if KEY_VALUE.match(a)]
            assert not bad, (
                f"{module} takes argparse arguments, but run_all.sh passes "
                f"{bad} -- argparse will swallow those as positionals")
        if uses_dotlist and not uses_argparse:
            bad = [a for a in args
                   if not KEY_VALUE.match(a) and not a.startswith("--")]
            assert not bad, (
                f"{module} takes `key=value` overrides, but run_all.sh passes "
                f"the bare argument(s) {bad}")


def test_every_file_a_stage_is_handed_is_one_a_stage_writes():
    """The third time, and the same shape as the first two.

    The student stage is handed `imaged_history=$IMAGED`. The cohort stage
    built the imaged history with no `--out`, so it went to `history.main`'s
    default under the shared mount while `$IMAGED` points into `$OUT`. The run
    died at the student stage on 2026-08-11 with "no imaged history at
    $OUT/history_imaged_365d_v32.npz" -- naming a file it had itself built
    forty minutes earlier, somewhere else. Every stage it depended on had
    already succeeded.

    Same defect as the merge step in the module docstring: a consumer and a
    producer that
    disagree about a path, invisible in review, fatal an hour in. The
    directory version of this check exists above; this is the file version.

    The two producer kinds are kept apart deliberately. `--out` names an exact
    path a stage writes; `save_to=` names a DIRECTORY a stage drops
    checkpoints into, so the teacher checkpoint is matched by prefix. Folding
    them together defeats the check: one stage passing a DIRECTORY to `--out`
    would then make every path beneath it look produced, including the imaged
    history this test exists to catch. Verified by reverting the fix -- with
    one set, the defect passes.
    """
    cmds = every_command()
    exact, dirs = set(), set()
    for a in cmds:
        if "--out" in a:
            exact.add(a[a.index("--out") + 1])
        for x in a:
            if x.startswith("save_to="):
                dirs.add(x.split("=", 1)[1].rstrip("/"))

    consumed = {}
    for a in cmds:
        for x in a:
            if not KEY_VALUE.match(x):
                continue
            key, val = x.split("=", 1)
            if key in ("imaged_history", "teacher"):
                consumed[val] = key

    missing = []
    for path, key in consumed.items():
        if path in exact or any(path.startswith(d + "/") for d in dirs):
            continue
        missing.append(f"{key}={path}")
    assert not missing, (
        f"a stage is handed {missing}, which no stage in the same script "
        f"writes to that path -- so the run dies there after every stage it "
        f"depends on has already cost its GPU time")


def test_the_closing_summary_runs_no_commands():
    """`cat <<EOF` is an UNQUOTED heredoc, so a backtick in its body is a
    command substitution rather than punctuation.

    The 2026-08-11 run ended with `run_all.sh: line 327: run_all.sh: command
    not found`, because the last line of that summary said "only written by
    `run_all.sh g3`" with the backticks unescaped. Bash tried to run it, failed,
    and substituted the empty output, so the summary silently lost the name of
    the command it was documenting. `\\`seed\\`` two lines above was escaped and
    this one was not, which is exactly how it survived review.

    The delimiter cannot simply be quoted: the body interpolates $OUT on
    purpose, and that is the more useful half. So the rule is that every
    backtick in the body is escaped, and this asserts it.
    """
    lines = SCRIPT.read_text().splitlines()
    inside, offenders = False, []
    for n, line in enumerate(lines, 1):
        if re.match(r"\s*cat <<EOF\s*$", line):
            inside = True
            continue
        if inside and line.strip() == "EOF":
            inside = False
            continue
        if inside:
            # an escaped backtick is \` ; anything else is a substitution
            if re.search(r"(?<!\\)`", line):
                offenders.append(f"{n}: {line.strip()}")
    assert not offenders, (
        f"unescaped backticks inside an unquoted heredoc, which bash will "
        f"execute: {offenders}")


def dry_run(*stages):
    """`--dry-run` stdout for these stages, SPIE_ overrides stripped as above."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPIE_")}
    return subprocess.run(["bash", str(SCRIPT), "--dry-run", *stages],
                          capture_output=True, text=True, check=True,
                          env=env).stdout


def test_a_gpu_stage_checks_the_card_before_it_runs():
    """The preflight runs BEFORE the stages, and only when one needs a GPU.

    This project has only ever run on the L4, and a backend that loads but
    cannot compile for a different architecture does not fail at import -- it
    fails inside the first training step, after an earlier stage has already
    spent its time. Ten seconds against half an hour.

    Written after the check was DESCRIBED in a channel message as though it
    existed and did not, which is why the test asserts position rather than
    presence: a preflight after the first stage is a preflight that has already
    lost the thing it was protecting.
    """
    out = dry_run("student")
    assert "preflight" in out, "no preflight before a GPU stage"
    assert out.index("preflight") < out.index("=== student ==="), (
        "the preflight runs after the stage it is supposed to protect")


def test_a_cpu_only_run_is_not_asked_for_a_card_it_does_not_need():
    """`run_all.sh bootstrap` reads CSVs. Demanding a GPU for it would make the
    intervals unrunnable anywhere but inside an allocation."""
    assert "preflight" not in dry_run("bootstrap")
    assert "preflight" not in dry_run("figures")


def test_every_gpu_stage_is_named_in_the_preflight_list():
    """`GPU_STAGES` and the stages that actually issue a GPU command must agree.

    The list is a literal, so a stage added later inherits no protection unless
    someone remembers. This derives the truth from the script instead: a stage
    whose commands fit a model is a GPU stage, and `teacher naive image
    student` is what that means today.
    """
    text = SCRIPT.read_text()
    declared = set(re.search(r'GPU_STAGES="([^"]+)"', text).group(1).split())
    fitting = {"teacher", "naive", "image", "student"}
    assert declared == fitting, (
        f"GPU_STAGES says {sorted(declared)} and the stages that fit a model "
        f"are {sorted(fitting)}; a stage that trains without being listed gets "
        f"no card check at all")
