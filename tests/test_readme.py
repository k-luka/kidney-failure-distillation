"""README.md's claims, checked against the files they are claims about.

README.md is the only prose these tests check, so a fact it states about the
repository is otherwise unreviewed. Five of its claims were wrong at
once across 2026-08-18 and not one was catchable by reading it:

  - `structured_missing_patients.csv` was given 20 rows; it has 130;
  - the box enumerating `data/` named three of its five files;
  - `teacher_reference.csv` was assigned to Table 2, and it carries the teacher
    row of BOTH tables -- Table 1's headline 0.876 is in it;
  - `figs/model_diagram.pdf` was a superseded matplotlib draft sitting at the
    path the paper's \\includegraphics names;
  - `calibration` was said to need the `[figures]` extra, which nothing in the
    package has ever required of it.

Each is a statement about a file a few directories away, so each is a few lines
to check and effectively invisible to a careful read. That asymmetry is the
whole argument for this file.

WHAT THESE TESTS ACTUALLY OPEN. Two earlier versions of this file claimed
coverage they did not have, and both times the gap was the same shape: the test
asserted something NEARBY the claim instead of the claim.

  - Three of the first four never opened README.md at all. Reverting the
    mapping sentence to its exact pre-fix wording left the gate at 276 passed.
  - The mapping test was then rewritten to read the README -- and guarded the
    population clause while the defect that prompted it was in the file clause
    beside it. Swapping `arm_intervals.csv` and `rotation_pooled.csv`, the
    original bug, still passed.
  - The extras test scanned for a literal `import matplotlib` in each module.
    One line of `from spie.evaluate.figures import ...` in `calibration.py`
    makes the README false and the scan sees nothing.

So: a test that asserts a claim's PRECONDITIONS is not testing the claim, and a
test that pattern-matches a proxy for a fact is not testing the fact. Where a
claim can be checked by doing the thing -- importing the module, finding the
number -- these do that instead.

ONE SCOPE LIMIT, STATED RATHER THAN IMPLIED. Nothing here guards the README's
WORDING about the extra, only the reach underneath it. Three attempts at a
regex over that sentence each rejected correct rewordings, because the honest
sentence names the commands that do NOT need the extra. `test_only_the_drawing
_command_needs_the_figures_extra` fails when the reach changes; a wording
regression with the reach unchanged would pass it.
"""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
import tomllib

import pandas as pd

from spie.config import ROOT

README = ROOT / "README.md"
RESULTS = ROOT / "results"

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}


def _readme():
    return README.read_text(encoding="utf-8")


def _paragraph_naming(text, needle):
    """The blank-line-delimited block that mentions `needle`, newlines flattened."""
    blocks = [b for b in re.split(r"\n\s*\n", text) if needle in b]
    assert blocks, f"README no longer mentions {needle}"
    return " ".join(" ".join(blocks).split())


def _row_set_column(frame):
    """The column a results file counts its scored patients in."""
    for name in ("n_scored", "n"):
        if name in frame.columns:
            return name
    raise AssertionError(f"no row-set column in {sorted(frame.columns)}")


def test_the_privacy_box_names_every_file_in_data_and_states_its_row_count():
    """Every file in `data/`, named in the box, with the row count it has.

    The box exists to say how much patient-level data the tree carries, so it
    is read as an enumeration whether or not it is one. Three failures live
    here and only one of them is arithmetic: a count 110 rows low
    (`structured_missing_patients.csv`, stated as 20), a file the box simply
    does not mention, and the total it opens with going stale.

    Checking only the stated counts passes a box that names three of five,
    which is what it did -- `pathology_excluded_objects.csv` and
    `scan_aliases.csv` went unnamed, and a slide identifier resolves to a
    patient at the site that issued it.

    Every file is globbed and not every CSV: a stated total of "five files"
    is a claim about the directory, and an unguarded `data/notes.parquet`
    satisfied a `*.csv` sweep. An untracked file fails this deliberately.
    Somebody's scratch file landing in the directory the privacy box
    enumerates is exactly the event worth a failing test.
    """
    text = _readme()
    claimed = dict(re.findall(r"`data/([\w.]+\.\w+)`\s*\((\d+)(?:\s*rows?)?\)", text))
    on_disk = sorted(p.name for p in (ROOT / "data").glob("*") if p.is_file())
    assert on_disk, "data/ is empty; this test is asserting nothing"

    missing = [n for n in on_disk if n not in claimed]
    assert not missing, (
        f"the privacy box does not name {missing}. Every file in data/ carries "
        f"site-assigned identifiers; name it or say plainly that the list is "
        f"partial.")

    stated_total = re.search(r"`data/` is (\w+) files", text)
    assert stated_total, "the privacy box no longer opens with a count of data/"
    word = stated_total.group(1).lower()
    assert word in NUMBER_WORDS, f"unreadable count in the privacy box: {word!r}"
    assert NUMBER_WORDS[word] == len(on_disk), (
        f"the privacy box says data/ is {word} files; it is {len(on_disk)}")

    for name, stated in claimed.items():
        path = ROOT / "data" / name
        assert path.exists(), f"README names a data file that is gone: {name}"
        actual = len(pd.read_csv(path))
        assert actual == int(stated), (
            f"README says data/{name} has {stated} rows; it has {actual}")


def test_every_number_the_readme_reports_is_in_results():
    """"Both tables are reproduced in `results/`" -- checked by finding them.

    `results/` exists so that a shipped number cannot drift without the gate
    noticing, which it can only do for numbers that are actually in it. The
    headline **+0.142 [+0.052, +0.242]** was in no file in this repository:
    `paired_bootstrap.py` writes the differences to `paired_bootstrap.csv` and
    the per-arm intervals to `arm_intervals.csv`, and only the second was
    shipped. The point difference is recoverable by subtracting two arms; the
    interval is not, because a paired resample is a different quantity from
    the per-arm intervals sitting beside it.

    So both forms are checked: every cell of the README's own table, and every
    `[lo, hi]` it prints. An interval printed with nothing behind it is the
    failure this is for -- delete `paired_bootstrap.csv` from `results/` and
    the two headline intervals stop resolving.
    """
    text = _readme()
    frames = {p.name: pd.read_csv(p) for p in sorted(RESULTS.glob("*.csv"))}
    assert frames, "results/ has no CSVs; this test is asserting nothing"

    scores = set()
    for frame in frames.values():
        for column in ("point", "C", "AUROC_2y", "AUROC_5y"):
            if column in frame.columns:
                scores |= {round(float(v), 3) for v in frame[column].dropna()}

    cells = []
    for line in text.splitlines():
        if not line.startswith("| ") or "---" in line:
            continue
        for cell in [c.strip() for c in line.strip("|").split("|")][2:]:
            found = re.fullmatch(r"\*{0,2}(\d\.\d+)\*{0,2}", cell)
            if found:
                cells.append(float(found.group(1)))
    assert len(cells) >= 18, f"the README's results table lost its cells: {cells}"
    absent = sorted({c for c in cells if c not in scores})
    assert not absent, (
        f"the README tabulates {absent}, which no file in results/ scores. "
        f"Either the table is transcribed from something that was never "
        f"copied back, or results/ is stale.")

    intervals = re.findall(
        r"([+-]?\d\.\d+)\s*\*{0,2}\s*\[\s*([+-]?\d\.\d+)\s*,\s*([+-]?\d\.\d+)\s*\]",
        text)
    assert intervals, "the README prints no interval; it printed two"
    for point, lo, hi in intervals:
        holders = []
        for name, frame in frames.items():
            if not {"point", "lo", "hi"} <= set(frame.columns):
                continue
            hit = frame[(frame.point.round(3) == round(float(point), 3))
                        & (frame.lo.round(3) == round(float(lo), 3))
                        & (frame.hi.round(3) == round(float(hi), 3))]
            if len(hit):
                holders.append(name)
        assert holders, (
            f"the README prints {point} [{lo}, {hi}] and no file in results/ "
            f"has that row. A paired interval cannot be recovered from the "
            f"per-arm intervals beside it, so the file that holds it has to be "
            f"copied across too.")


def test_the_readme_assigns_each_results_file_to_the_table_it_holds():
    """The mapping sentence, both halves of it.

    Two ways to get this wrong and the earlier guard caught neither. The file
    clause: `arm_intervals.csv` holds every arm of Table 1 except the teacher,
    so "arm_intervals.csv is Table 1" reads as true and is not -- the teacher
    is scored by a separate script on two populations at once, and a reader
    chasing the abstract's 0.876 to the file the README named would not find
    it. The population clause: which of the teacher's two rows belongs to
    which table.

    Both mappings are derived from the files rather than written down here.
    Table 1's row set is the one `arm_intervals.csv` scores its `full`
    population on, Table 2's is the one `rotation_pooled.csv` reports, and
    every other results file is assigned by which of those two it counts. So
    renaming a population or moving a table's rows into a different file fails
    this instead of drifting past it.

    WHAT IS CHECKED IS ORDER, and this is a real constraint on the prose: each
    file and population must be followed by its own table name before the next
    one is mentioned. The previous version asked only that the table appear
    within 120 characters, and in a one-sentence pairing both table names fall
    inside both windows -- so a `respectively` form with the mapping reversed
    passed. Naming the table before the file it is in ("Table 1's arms are in
    `arm_intervals.csv`") also fails here; write it the other way round.
    """
    frames = {p.name: pd.read_csv(p) for p in sorted(RESULTS.glob("*.csv"))}
    arms, pooled = frames["arm_intervals.csv"], frames["rotation_pooled.csv"]

    table1_n = arms.loc[arms.population == "full", "n_scored"].unique()
    table2_n = pooled.n.unique()
    assert len(table1_n) == 1 and len(table2_n) == 1, "a table lost its one row set"
    table_of = {int(table1_n[0]): "Table 1", int(table2_n[0]): "Table 2"}

    expected, boundaries = {}, []
    for name, frame in frames.items():
        counts = {int(v) for v in frame[_row_set_column(frame)].dropna()}
        held = {table_of[c] for c in counts & set(table_of)}
        assert held, f"results/{name} scores neither table's row set"
        boundaries.append(name)
        if len(held) == 1:
            expected[name] = held.pop()

    teacher = frames["teacher_reference.csv"]
    assert "teacher_reference.csv" not in expected, (
        "teacher_reference.csv no longer carries a row for each table: "
        f"{teacher[['population', 'n']].values.tolist()}")
    for _, row in teacher.iterrows():
        expected[str(row.population)] = table_of[int(row.n)]
        boundaries.append(str(row.population))

    assert not any("teacher" in a for a in arms.arm.unique()), (
        "a teacher arm appeared in arm_intervals.csv, so the README's sentence "
        "sending readers elsewhere for it is now wrong in the other direction")

    para = _paragraph_naming(_readme(), "teacher_reference.csv")
    at = {}
    for token in boundaries:
        assert token in para, (
            f"the README paragraph naming the results files does not mention "
            f"{token!r}. It reads: {para}")
        at[token] = para.index(token)

    order = sorted(boundaries, key=at.get)
    for token, following in zip(order, order[1:] + [None]):
        if token not in expected:
            continue
        end = at[following] if following else len(para)
        span = para[at[token] + len(token):end]
        named = re.findall(r"Table [12]", span)
        assert named, (
            f"the README names {token!r} and then no table before it moves on "
            f"to {following!r}. It holds {expected[token]}; say so after "
            f"naming it. The span reads: {span!r}")
        assert named[0] == expected[token], (
            f"the README ties {token!r} to {named[0]}; it holds "
            f"{expected[token]}. The span reads: {span!r}")


def test_only_the_drawing_command_needs_the_figures_extra():
    """Import every command with the extra's packages blocked and see who dies.

    `pyproject.toml` states this in its own words -- "matplotlib and scipy are
    imported only inside evaluate/figures.py" -- and the README contradicted it
    two files away, telling the reader that `calibration` needs the extra.
    Neither `calibration` nor `competing-death` has ever imported either; both
    print tables.

    The check is the claim and not a proxy for it. Scanning each module for a
    literal `import matplotlib` tests where the package is NAMED, and what the
    README promises is what an install without the extra can RUN: one line of
    `from spie.evaluate.figures import main` in `calibration.py` makes the
    sentence false and leaves the scan with nothing to see. So the packages
    are blocked on `sys.meta_path` and every console script is imported.

    In a subprocess, because a blocked import poisons `sys.modules` for
    whatever runs next, and with `spie.__file__` asserted in-tree, because the
    cluster environment carries an editable install of a different checkout.
    """
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    packages = pyproject["project"]["optional-dependencies"]["figures"]
    assert packages, "the [figures] extra declares no packages"

    scripts = pyproject["project"]["scripts"]
    drawing = scripts["make-figures"].split(":")[0]
    modules = sorted({v.split(":")[0] for v in scripts.values()
                      if v.startswith("spie.evaluate.")})
    assert drawing in modules and len(modules) > 1, f"nothing to compare: {modules}"

    probe = """
import importlib, json, sys
from pathlib import Path
root, blocked, modules = Path(sys.argv[1]), set(sys.argv[2].split(",")), sys.argv[3].split(",")
sys.path.insert(0, str(root))
class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ImportError("blocked by the test: " + name)
sys.meta_path.insert(0, Blocker())
import spie
assert Path(spie.__file__).resolve().is_relative_to(root.resolve()), spie.__file__
need = []
for m in modules:
    try:
        importlib.import_module(m)
    except ImportError:
        need.append(m)
print(json.dumps(need))
"""
    done = subprocess.run(
        [sys.executable, "-c", probe, str(ROOT), ",".join(packages), ",".join(modules)],
        capture_output=True, text=True)
    assert done.returncode == 0, f"the import probe did not run:\n{done.stderr}"
    need = json.loads(done.stdout.strip().splitlines()[-1])

    assert need == [drawing], (
        f"with {packages} unavailable, {need or 'nothing'} fails to import. "
        f"pyproject.toml and the README both say {drawing} is the only command "
        f"that needs the [figures] extra; update them together or drop the "
        f"import. A reach through another module counts -- what is promised is "
        f"what an install without the extra can run, not where the package is "
        f"named.")


def test_the_shipped_figure_is_the_paper_s_and_not_a_regenerated_one():
    """`figs/model_diagram.pdf` is the submitted asset, not something rebuilt.

    A script named model_diagram.py once wrote a matplotlib diagram to this
    path. The script was deleted; its output was not, and sat in the tree long
    enough to be moved into `figs/` by a cleanup and mistaken for the paper's
    figure. The two are not close -- different tool, different aspect ratio,
    and the draft says 220 biopsies where the paper says 296 -- but they share
    a filename, and \\includegraphics resolves on the filename. So a clone that
    compiled the paper got a wrong figure and no error.

    Checked by the producer string rather than by a checksum, because the
    figure is legitimately re-exported when the diagram changes and a checksum
    would fail on every such edit. What must not happen is this path being
    written by plotting code again.

    The whole file is scanned, not its head. A PDF records its producer in the
    info dictionary near the END of the file -- in the draft this guards, at
    byte 41,409 of 44,609 -- so the first version of this test read the first
    few kilobytes and passed against the very figure it exists to reject.

    The PNG is checked too, by its shape, because README.md is what displays
    it and the PDF is only what the paper compiles. An unguarded artifact at a
    referenced path with no generator in the tree is precisely the defect that
    produced this test; leaving the second copy of it unguarded would have
    reproduced it. The draft's aspect was 2.545 against the asset's 4.381,
    so a stale PNG beside a re-exported PDF fails here.
    """
    pdf = ROOT / "figs" / "model_diagram.pdf"
    assert pdf.exists(), "the paper's only figure is missing from figs/"
    raw = pdf.read_bytes()
    stamped = re.findall(rb"/(?:Producer|Creator)\s*\(([^)]*)\)", raw)
    assert stamped, "figs/model_diagram.pdf records no producer to check"
    for tool in stamped:
        assert not re.search(rb"matplotlib|pyplot|seaborn|plotly", tool, re.I), (
            f"figs/model_diagram.pdf was written by "
            f"{tool.decode('utf-8', 'replace')}. The paper's figure is a "
            "hand-made asset with no generator in this repository; re-export it "
            "from the paper rather than rebuilding it.")

    png = ROOT / "figs" / "model_diagram.png"
    assert png.exists(), "README.md displays figs/model_diagram.png, which is gone"
    shown = re.search(r"<img src=\"figs/model_diagram\.png\"", _readme())
    assert shown, "the README no longer displays the PNG; drop it or this check"

    box = re.search(
        rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", raw)
    assert box, "figs/model_diagram.pdf declares no MediaBox to compare against"
    x0, y0, x1, y1 = (float(v) for v in box.groups())
    header = png.read_bytes()[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n", "figs/model_diagram.png is not a PNG"
    width, height = struct.unpack(">II", header[16:24])
    assert abs(width / height - (x1 - x0) / (y1 - y0)) < 0.01, (
        f"figs/model_diagram.png is {width}x{height}, aspect "
        f"{width / height:.3f}, and the PDF beside it is {(x1 - x0) / (y1 - y0):.3f}. "
        f"They are meant to be one drawing; re-render the PNG from the asset.")
