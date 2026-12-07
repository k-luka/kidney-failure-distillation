"""Every path and every cohort-wide constant, resolved once.

Nothing else in the package computes a path from `__file__`. A module that
needs the repo root, the labels file, the mounted data, or an arm's config
imports it from here, so there is one place to change when any of them moves.

ROOT is the checkout, found by walking up from this file. That holds because
the package is installed editable (`pip install -e .`), which is how a research
repo whose configs/ and data/ live beside the code has to be installed -- a
built wheel would leave them behind.
"""

import os
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
COHORT_LABELS = ROOT / "data" / "labels.csv"

# $SPIE_LABELS points every stage at a DIFFERENT SPLIT of the same cohort, and
# is resolved here because twelve modules import LABELS from this file. A second
# path resolved anywhere else is exactly the producer/consumer disagreement this
# module exists to prevent -- a stage fitting on one split while another scores
# on a second would look like a result rather than a bug.
#
# Written for the held-out rotation over the biopsies no KFRE-4 can score
# (`spie.data.rotate_holdout`): each fold's file differs from data/labels.csv in
# the `split` column and in nothing else, which `rotate_holdout` asserts when it
# writes one. It is NOT a way to point the pipeline at a different cohort -- the
# rotation is the only thing that should ever set it.
LABELS = Path(os.environ["SPIE_LABELS"]) if os.environ.get("SPIE_LABELS") else COHORT_LABELS

BASE = OmegaConf.load(CONFIGS / "base_config.yaml")
YEAR = BASE.year_days


def data_root() -> Path:
    """Where the UF extract and the slide embeddings are mounted.

    $SPIE_DATA wins; otherwise the first root in base_config.yaml that exists,
    and the last one as the name to put in an error message when none do.
    """
    env = os.environ.get(BASE.data.env_var)
    if env:
        return Path(env)
    roots = [Path(r) for r in BASE.data.roots]
    return next((r for r in roots if r.exists()), roots[-1])


def load_config(arm: str, argv=()):
    """configs/<arm>/config.yaml, then `key=value` overrides.

    Struct-locked before the merge, so a misspelled key raises instead of
    quietly leaving the default in place on a run that then looks fine.
    """
    cfg = OmegaConf.load(CONFIGS / arm / "config.yaml")
    OmegaConf.set_struct(cfg, True)
    cfg.merge_with_dotlist(list(argv))
    return cfg
