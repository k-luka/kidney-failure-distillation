"""Run the pytest-free test files without pytest, because the cluster has none.

The cluster environment has no pytest and installing one is not mine to do, so
almost every test file is written as plain functions and plain asserts and
needs a loop rather than a framework. The two that do import pytest --
`test_convert_structured.py` and `test_choose_ridge.py` -- are skipped here and
said so out loud, because this runner is the gate `scripts/run_all.sh` uses and
a gate that quietly covers less than the suite is worse than no gate.

    python tests/run.py tests/test_harness.py tests/test_hazard.py

Prints one line per test and exits non-zero on the first failure count above
zero, so a slurm job's exit code means what it looks like it means.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
import traceback
from pathlib import Path

# The gate always reads the COMMITTED cohort, whatever split the run around it
# is fitting. `scripts/run_all.sh` runs this file inside each rotation fold, so
# it inherits that fold's $SPIE_LABELS -- and the tests that read the cohort are
# written about the published split. On 2026-08-15 that cost fold 0 its gate:
# `test_the_subgroup_is_the_g3_stage_s_definition_and_not_a_second_filter`
# asserts every held-out row carries an eGFR, true of the paper's 76 and false
# of a fold's 104, so a correct tree failed on a fact about its input. The
# quieter half is worse -- under a fold's file, tests that derive "the paper's
# held-out set" from `split == validation` would still PASS while checking a
# different set than the one they name.
#
# Popped before any test module is loaded, because `spie.config` resolves LABELS
# at import. Tests that exercise the env var set it themselves on a subprocess,
# which this does not touch.
os.environ.pop("SPIE_LABELS", None)

# Test the tree this file is in, not whatever `spie` an install points at.
# Running a file by path puts `tests/` on sys.path and not the repository root,
# so `import spie` falls through to site-packages -- and on the cluster that is
# an editable install pinned to a checkout from 2026-08-06. On 2026-08-11 the
# gate for a staged tree imported that checkout instead and died on a module
# added since, which is the good outcome; the bad one is a gate that passes
# while testing a different tree than the run it is gating.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# An IMPORT LINE, and not the words anywhere in the file. This used to be a
# substring search, and on 2026-08-11 it dropped test_paired_bootstrap.py twice
# in ten minutes: once for a real `import pytest` inside one function, and then
# again for the SENTENCE in that file explaining the first one. A rule that
# evicts a test file for mentioning pytest in prose is not conservative, it is
# arbitrary.
#
# Anchored to the start of a line but allowing indentation on purpose: an import
# inside a function body is the case that matters, because it still raises
# ImportError on the cluster at the moment the test runs.
IMPORTS_PYTEST = re.compile(r"^[ \t]*(import pytest|from pytest\b)", re.M)


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv):
    found = sorted(Path(__file__).parent.glob("test_*.py"))
    skipped = [p for p in found if IMPORTS_PYTEST.search(p.read_text())]
    paths = [Path(a) for a in argv] or [p for p in found if p not in skipped]

    if not argv and skipped:
        print("skipping (needs pytest): "
              + ", ".join(p.name for p in skipped) + "\n")

    passed = failed = 0
    for path in paths:
        mod = load(path)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            fn = getattr(mod, name)
            if not callable(fn):
                continue
            try:
                fn()
            # SystemExit is caught EXPLICITLY because it is not an Exception.
            # Every refusal in this codebase raises `Abort`, a SystemExit
            # subclass, so a test that triggers one without catching it used to
            # end the whole run where it stood: no FAIL line, no count, no skip
            # list -- output that looks like a short run rather than a broken
            # one. The same failure shape as the pytest skip list above.
            except (Exception, SystemExit):
                failed += 1
                print(f"FAIL {path.name}::{name}")
                traceback.print_exc()
            else:
                passed += 1
                print(f"ok   {path.name}::{name}")

    # The skip list is printed AGAIN, beside the count, and not only at the top.
    # On 2026-08-11 a single `import pytest` inside one function of
    # test_paired_bootstrap.py dropped all 27 of its tests, and the run was read
    # as "163 passed, 0 failed" because the announcement was 160 lines earlier
    # and the reader had tailed the output. The count is what gets quoted in a
    # commit message, so what the count does NOT cover belongs next to it.
    if not argv and skipped:
        print(f"\nNOT RUN (the file imports pytest, and the cluster has "
              f"none):\n  " + "\n  ".join(p.name for p in skipped)
              + "\n  A test file can leave the gate by one import line. If one "
                "of these was\n  meant to be covered, the count below is "
                "smaller than it looks.")
    print(f"\n{passed} passed, {failed} failed, {len(skipped) if not argv else 0}"
          f" file(s) not run")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
