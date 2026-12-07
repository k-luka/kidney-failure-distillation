"""The workbook reader, and the naming contract between it and the loader.

Two failures these exist for, both of which happened. `pd.read_excel(p)` with
no `sheet_name` returns the first sheet and says nothing, so every morphometry
table written before 2026-08-12 was 27 of 42 features with the Morphological
sheet missing. And the uf delivery names all 237 files in `sclerotic_gloms/`
`arteriesarterioles_Features.xlsx` while holding the arteries result, so a
reader that trusts a filename loads arteries twice.

No workbook is built here: openpyxl is not installed everywhere this suite
runs, and the logic worth testing is what happens to the sheets after they are
read, not whether pandas can open a zip. `pd.read_excel` is replaced with a
function returning frames.
"""

import numpy as np
import pandas as pd

from spie.config import BASE
from spie.data import convert_pathology as C
from spie.data import dataloader as D

KEY = C.SHEET_KEY


def book(**overrides):
    """A workbook as pandas hands it over: sheet name -> frame.

    Each sheet is built at its DECLARED width, and opens with the unnamed index
    column the real export carries, because both are things the reader is
    supposed to have an opinion about. A fixture two columns wide would pass a
    reader that had neither.
    """
    ids = overrides.pop("ids", [0, 1, 2])
    out = {}
    for short, name in C.SHEETS.items():
        cols = {"Unnamed: 0": [0, 1, 2], KEY: ids}
        for i in range(C.WIDTHS[short]):
            cols[f"{short.title()} {i}"] = [1.0 + i, 2.0 + i, 3.0 + i]
        out[name] = pd.DataFrame(cols)
    out.update(overrides)
    return out


def patched(monkey_book):
    """Run read_workbook against a fixed workbook, restoring pandas after."""
    real = pd.read_excel
    pd.read_excel = lambda *a, **k: monkey_book
    try:
        return C.read_workbook(C.Path("slide/whatever_Features.xlsx"))
    finally:
        pd.read_excel = real


def test_read_workbook_joins_every_sheet_and_not_only_the_first():
    d = patched(book())
    # the bug this file exists for: one sheet's worth of columns, silently
    assert len(d) == 3
    for short, width in C.WIDTHS.items():
        got = [c for c in d.columns if c.startswith(f"{short}__")]
        assert len(got) == width, (short, got)
    feats = [c for c in d.columns if "__" in c]
    assert len(feats) == sum(C.WIDTHS.values()), len(feats)
    # and that sum is the number the results table is named for
    assert len(feats) == 72, len(feats)
    assert C.WIDTHS["dt"] + C.WIDTHS["morph"] == 42
    # the key survives once, not once per sheet
    assert list(d.columns).count(KEY) == 1


def test_the_exported_row_number_is_not_a_feature():
    """Every sheet on disk opens with an unnamed 0, 1, 2, ... column that the
    extractor exported by accident. Carried through, it would enter the feature
    matrix four times over -- once per family -- as an object's position in a
    file, which is not a measurement of anything.

    A reader that keeps it fails the width check first, so this catches the
    Abort and states the claim instead of letting SystemExit out of the test --
    an escaping Abort ends the whole gate run at whatever test it reached, and
    a gate that stops is not a gate that reports.
    """
    try:
        d = patched(book())
    except SystemExit as e:
        raise AssertionError(f"the exported row number reached the width "
                             f"check instead of being dropped: {e}")
    assert not [c for c in d.columns if "Unnamed" in str(c)], list(d.columns)


def test_a_sheet_of_an_unexpected_width_stops_the_run():
    """The reported arm widths, 42 and 72, are sums of the declared per-sheet
    counts. A workbook from a different extractor vintage would quietly change
    them, and the number in the caption would stop describing the matrix."""
    b = book()
    name = C.SHEETS["texture"]
    b[name] = b[name].assign(**{"Texture Extra": [7.0, 8.0, 9.0]})
    try:
        patched(b)
    except SystemExit as e:
        assert "features" in str(e) and str(C.WIDTHS["texture"]) in str(e), e
    else:
        raise AssertionError("a sheet of the wrong width was pooled anyway")


def test_read_workbook_asks_pandas_for_every_kept_sheet_by_name():
    """The other tests here are handed a whole workbook by the fake, so they
    check what happens AFTER the read. This one checks the read itself, which
    is where the bug was: `sheet_name` absent means sheet 0 and no complaint.
    """
    seen = {}
    real = pd.read_excel

    def spy(*a, **k):
        seen.update(k)
        return book()

    pd.read_excel = spy
    try:
        C.read_workbook(C.Path("slide/whatever_Features.xlsx"))
    finally:
        pd.read_excel = real
    assert "sheet_name" in seen, "read_excel was called with pandas' default"
    assert set(seen["sheet_name"]) == set(C.SHEETS.values()), seen["sheet_name"]


def test_read_workbook_refuses_sheets_that_describe_different_objects():
    b = book()
    name = C.SHEETS["morph"]
    b[name] = b[name].assign(**{KEY: [9, 9, 9]})
    try:
        patched(b)
    except SystemExit as e:
        assert "different objects" in str(e), e
    else:
        raise AssertionError("a misaligned sheet was joined anyway, which "
                             "makes every row a chimera of two objects")


def test_read_workbook_refuses_a_sheet_with_no_key_column():
    b = book()
    name = C.SHEETS["color"]
    b[name] = b[name].drop(columns=[KEY])
    try:
        patched(b)
    except SystemExit as e:
        assert KEY in str(e), e
    else:
        raise AssertionError("a sheet with no key was aligned on row order")


def test_a_missing_sheet_is_an_error_rather_than_a_narrower_table():
    def raiser(*a, **k):
        raise ValueError("Worksheet named 'Morphological Features' not found")
    real = pd.read_excel
    pd.read_excel = raiser
    try:
        C.read_workbook(C.Path("slide/x_Features.xlsx"))
    except SystemExit as e:
        assert "required" in str(e), e
    else:
        raise AssertionError("a workbook missing a sheet was accepted")
    finally:
        pd.read_excel = real


def test_bounding_boxes_are_not_a_feature_family():
    """Where an object sits on the slide is not a measurement of it."""
    assert BASE.data.pathology.excluded_sheet == "Bounding Boxes"
    assert BASE.data.pathology.excluded_sheet not in C.SHEETS.values()
    assert "bbox" not in C.SHEETS and "bounding" not in C.SHEETS


def test_the_uf_sclerotic_tree_is_not_declared():
    """It holds the arteries result under an arteries filename.

    Measured 2026-08-12: all 237 files in `sclerotic_gloms/` are named
    `arteriesarterioles_Features.xlsx` and match `arteries_arterioles/` cell
    for cell on 25 of 25 slides checked. Declaring that tree -- under either
    name -- either loads arteries twice or loads arteries as sclerotic
    glomeruli, and both are invisible once compiled.
    """
    uf = BASE.data.pathology.uf.trees
    assert "sclerotic_gloms" not in uf, (
        "sclerotic_gloms is back in the config. If uf re-exported it, check "
        "that its contents differ from arteries_arterioles before trusting it.")
    assert "globally_sclerotic_glomeruli" not in {
        s for files in uf.values() for s in files.values()}


def test_the_raw_iu_arteries_are_ignored_rather_than_pooled_with_the_qcd_ones():
    """`Arteries_Tubules/` ships 603 raw arteries workbooks beside its tubules,
    and `Arteries_QC'd/` ships 257 of the same structure that a pathologist
    passed. Reading both pools a set with the set it was drawn from: every iu
    patient's arteries counted about twice, and since aggregation is
    count-weighted the patient row moves with nothing looking wrong.
    """
    iu = BASE.data.pathology.iu
    assert "arteries_arterioles_Features.xlsx" not in iu.trees["Arteries_Tubules"]
    assert ("arteries_arterioles_Features.xlsx"
            in iu.ignored["Arteries_Tubules"]), (
        "the raw arteries file must stay DECLARED as skipped. Dropping the "
        "declaration does not stop it being read -- it makes the reader abort "
        "on an undeclared file, and the tempting fix is to declare it read.")
    # and arteries reach the table from exactly one tree
    trees = [t for t, files in iu.trees.items()
             if "arteries_arterioles" in files.values()]
    assert trees == ["Arteries_QC'd"], trees


def test_an_ignored_file_is_skipped_without_excusing_an_undeclared_one():
    """`ignored` must not become a way to make the undeclared-file check quiet.
    It is per tree and per filename, so a new file in the same tree still
    stops the run."""
    iu = BASE.data.pathology.iu
    for tree, names in iu.ignored.items():
        assert tree in iu.trees, (tree, "ignoring a tree nobody reads")
        for n in names:
            assert n.endswith(".xlsx"), n
            assert n not in iu.trees[tree], (tree, n, "read and ignored at once")


def test_every_declared_file_maps_to_one_structure_at_both_sites():
    seen = {}
    for site in ("uf", "iu"):
        for tree, files in BASE.data.pathology[site].trees.items():
            for name, structure in files.items():
                assert name.endswith(".xlsx"), (site, tree, name)
                seen.setdefault(structure, set()).add(site)
    # the structure the paper's arm is built on has to exist at both sites,
    # or "cross-site" is not what the table says it is
    assert seen["non_globally_sclerotic_glomeruli"] == {"uf", "iu"}, seen


# --- the contract between what the converter writes and what the loader reads

def objects(structures=("non_globally_sclerotic_glomeruli",), n=4):
    rows = []
    for s in structures:
        for i in range(n):
            r = {"site": "uf", "slide": f"s{i//2}", "structure": s,
                 "clapp_id": "c", "patient_deiden_id": "p", "scan_id": "x",
                 "ckd_n": "1"}
            for short in C.SHEETS:
                r[f"{short}__One"] = float(i)
                r[f"{short}__Two"] = float(i) * 2
            rows.append(r)
    return pd.DataFrame(rows)


def test_aggregate_names_columns_the_way_the_loader_parses_them():
    o = objects()
    cols = [c for c in o.columns if "__" in c]
    d = C.aggregate(o, ["site", "patient_deiden_id"], cols)

    stat_cols = [c for c in d.columns if c.endswith(tuple(C.STATS))]
    assert stat_cols, d.columns.tolist()
    # every statistic column parses back to the sheet it came from, and the
    # count parses to None. This is the producer and the consumer agreeing
    # about one string format, which is the failure that has cost this project
    # three runs.
    for c in stat_cols:
        assert D.sheet_of(c) in C.SHEETS, c
    assert D.sheet_of("non_globally_sclerotic_glomeruli__n") is None

    per_sheet = 2 * len(C.STATS)
    assert len(stat_cols) == per_sheet * len(C.SHEETS), len(stat_cols)


def test_selecting_sheets_keeps_the_counts_and_drops_the_other_families():
    o = objects()
    cols = [c for c in o.columns if "__" in c]
    d = C.aggregate(o, ["site", "patient_deiden_id"], cols)

    keep = D.parse_sheets("dt,morph")
    feats = [c for c in d.columns
             if c not in ("site", "patient_deiden_id")
             and D.sheet_of(c) in (None, *keep)]
    assert all(D.sheet_of(c) in (None, "dt", "morph") for c in feats), feats
    assert "non_globally_sclerotic_glomeruli__n" in feats, (
        "the object count is not a feature family and belongs to every arm")
    # two columns x five statistics x two sheets, plus the count
    assert len(feats) == 2 * len(C.STATS) * 2 + 1, feats


def test_parse_sheets_rejects_a_name_that_is_not_a_sheet():
    for bad in ("", "  ", "dt,morphology", "bbox", "all"):
        try:
            D.parse_sheets(bad)
        except SystemExit:
            continue
        raise AssertionError(f"morphometry_sheets={bad!r} was accepted, and a "
                             f"typo that narrows the feature matrix produces a "
                             f"run that looks fine and is not comparable")


def test_parse_sheets_is_order_insensitive_and_deduplicates():
    assert D.parse_sheets("morph,dt") == ("dt", "morph")
    assert D.parse_sheets("dt, dt ,morph") == ("dt", "morph")


def test_parse_sheets_takes_what_the_command_line_actually_delivers():
    """The override run_all.sh passes, through the real config machinery.

    Written because I assumed OmegaConf's dotlist splits `a=x,y` into a list
    and wrote the reader to cope. It does not -- the value arrives as the
    string `dt,morph,color,texture`. The test is kept pointing at the real
    path rather than at the guess, and a sequence is still accepted because a
    YAML list is a reasonable way to write this in the config file.
    """
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({"morphometry_sheets": "dt,morph"})
    OmegaConf.set_struct(cfg, True)
    cfg.merge_with_dotlist(["morphometry_sheets=dt,morph,color,texture"])
    assert D.parse_sheets(cfg.morphometry_sheets) == D.MORPH_SHEETS
    assert D.parse_sheets(["morph", "dt"]) == ("dt", "morph")
    assert D.parse_sheets(OmegaConf.create(["dt"])) == ("dt",)


def test_the_two_morphometry_readers_are_configured_the_same():
    """eval_mlp and eval_tabular go into one table.

    The seed lists carry the same rule for the same reason: an arm reading 42
    features beside an arm reading 72 is a comparison of feature sets wearing
    the clothes of a comparison of models.
    """
    from spie.config import load_config
    a = load_config("naive").morphometry_sheets
    b = load_config("tabular").morphometry_sheets
    assert D.parse_sheets(a) == D.parse_sheets(b), (a, b)


def test_the_records_path_is_read_from_the_config_by_both_readers():
    """A stale hardcoded `compiled/pathology` in one reader and a config value
    in the other is how one arm scores last week's table."""
    import inspect

    from spie.evaluate import eval_tabular
    for mod in (D, eval_tabular):
        src = inspect.getsource(mod)
        assert '"compiled" / "pathology"' not in src, mod.__name__
        assert "BASE.data.pathology.records" in src, mod.__name__


def _table_where_one_patient_has_only_the_other_structure():
    """Three patients: one with glomeruli, one with tubules only, one with both.

    The tubules-only row is what `aggregate` really writes for a biopsy whose
    glomerulus workbook does not exist -- `non_globally_sclerotic_glomeruli__n`
    filled to 0 by the count fill, every glomerular statistic left NaN.
    """
    import pandas as pd
    g, t = "non_globally_sclerotic_glomeruli", "tubules"
    return pd.DataFrame([
        {"patient_id": "has_gloms", f"{g}__n": 11, f"{g}__dt__Area__mean": 4.0,
         f"{t}__n": 0, f"{t}__dt__Area__mean": float("nan")},
        {"patient_id": "tubules_only", f"{g}__n": 0,
         f"{g}__dt__Area__mean": float("nan"),
         f"{t}__n": 40, f"{t}__dt__Area__mean": 2.0},
        {"patient_id": "has_both", f"{g}__n": 7, f"{g}__dt__Area__mean": 5.0,
         f"{t}__n": 33, f"{t}__dt__Area__mean": 3.0},
    ])


def test_a_patient_with_no_feature_structure_is_not_counted_as_covered():
    """The bug this is built against, and it is invisible downstream.

    The converter compiles every declared structure, so a biopsy that produced
    tubules and no glomeruli still gets a row in patients.csv. Coverage taken
    as membership of the table -- `patient_id in set(mor.patient_id)`, which is
    what `modality_rows` did -- calls that patient covered. Then `morph_block`
    maps its all-NaN glomerular vector to the development mean, and a
    morphometry arm fits a real outcome to a patient made entirely of zeroes
    while reporting the larger n.

    Revert `morph_covered` to membership and this test fails on the middle row.
    Every other check in the suite passes either way, because a table of the
    right shape full of real numbers is what the bug produces.
    """
    mor = _table_where_one_patient_has_only_the_other_structure()
    covered = D.morph_covered(mor, ("non_globally_sclerotic_glomeruli",))
    assert covered == {"has_gloms", "has_both"}, covered
    assert set(mor.patient_id) - covered == {"tubules_only"}


def test_coverage_needs_every_feature_structure_and_not_just_one():
    """Adding a structure shrinks the denominator -- that is the whole reason
    the choice is project-level and not an arm's to make."""
    mor = _table_where_one_patient_has_only_the_other_structure()
    both = D.morph_covered(
        mor, ("non_globally_sclerotic_glomeruli", "tubules"))
    assert both == {"has_both"}, both


def test_coverage_refuses_a_table_that_cannot_answer_the_question():
    """A missing count column means the table was compiled by a converter that
    was never given this structure. Silently covering everyone is the one
    outcome that must not happen."""
    mor = _table_where_one_patient_has_only_the_other_structure()
    try:
        D.morph_covered(mor, ("arteries_arterioles",))
    except SystemExit:
        return
    raise AssertionError("a structure absent from the table was treated as "
                         "covered rather than as unanswerable")


def test_only_the_feature_structures_reach_the_model():
    """`data.pathology.structures` selects columns as well as coverage.

    Compiling arteries and tubules is deliberately cheap -- it is what makes
    adding them later a rerun of the arms rather than a re-read of 1,700
    workbooks -- so the readers, not the converter, are what keep them out of
    the feature matrix.
    """
    for c in ("tubules__dt__Area__mean", "tubules__n",
              "arteries_arterioles__n"):
        assert D.structure_of(c) not in D.FEATURE_STRUCTURES or \
            c.startswith(D.FEATURE_STRUCTURES[0]), c
    assert D.structure_of("non_globally_sclerotic_glomeruli__n") == \
        "non_globally_sclerotic_glomeruli"
    assert set(D.FEATURE_STRUCTURES) <= set(D.MORPH_STRUCTURES)


def test_both_readers_take_coverage_from_the_same_function():
    """The forest reads patients.csv directly and the MLP goes through the
    dataloader. Two coverage rules is two populations in one table."""
    import inspect

    from spie.evaluate import eval_tabular
    src = inspect.getsource(eval_tabular)
    assert "morph_covered" in src, (
        "eval_tabular joins the whole morphometry table, so it fits the forest "
        "on rows the MLP arm drops")
