"""One tile bag per BIOPSY, both sites, for the step 4.4 imaging arm.

`dataloader.load()` mean-pools slide vectors and defaults to `site="uf"`. Both
of those are wrong for this arm: mean pooling is the thing 4.4 is meant to
improve on, and the imaged cohort is two sites since stage 1 grew it.

**`ckd_n` is unique only within a site.** 132 of the 133 IU box numbers are
also UF box numbers, so a box map that does not carry a site will silently
average an Indiana biopsy into a Florida patient and every count will still
look right. Every lookup here is keyed on (site, box).

**A bag is a biopsy, not a patient.** Decided 2026-08-09: a patient
biopsied twice contributes two rows, each with its own index date and its own
follow-up, and a patient never appears on both sides of the split. So the tiles
of all scans belonging to one biopsy are pooled into one bag, and two biopsies
of the same patient are two bags.

**Bags are subsampled at fit time and NOT at evaluation.** The plan's §4.5
note 1 is the reason: masking and subsampling are regularisation, not data --
they produce more views of 296 biopsies, not more biopsies. Sampling a
different `max_tiles` each epoch is therefore an augmentation, and scoring must
see the whole bag or the reported number is an average over an arbitrary
sample rather than a prediction about a patient.
"""

from __future__ import annotations

import numpy as np

from spie.config import LABELS
from spie.data import dataloader as dl
from spie.models.kfre import load_labels

SITE_OF = {"UF": "uf", "IU": "iu"}


def scan_index():
    """(site, ckd box) -> [scan_id], from the record metadata.

    Built from `records()` rather than from the manifests so the scans a bag
    can hold are exactly the scans the record set actually contains. A manifest
    row with no record is a scan that would silently contribute nothing.
    """
    _, rows = dl.records()
    out = {}
    for r in rows:
        try:
            box = int(r["ckd_n"])
        except (TypeError, ValueError):
            continue
        out.setdefault((r["site"], box), []).append(r["scan_id"])
    return out


def biopsy_scans(lab=None):
    """One row per biopsy with the scan_ids its tiles come from.

    Returns the labels frame with a `scan_ids` column. A biopsy with no scan is
    kept with an empty list rather than dropped here -- whether that is fatal
    depends on which split it is in, and that judgement belongs to the caller.
    """
    lab = load_labels(LABELS) if lab is None else lab
    idx = scan_index()
    lab = lab.copy()
    lab["scan_ids"] = [
        [s for b in dl.boxes(row["all_ckd_n"])
         for s in idx.get((SITE_OF.get(row["cohort"], ""), b), [])]
        for _, row in lab.iterrows()]
    lab["n_scans"] = lab.scan_ids.map(len)
    return lab


class BagReader:
    """Tile bags on demand, with a small cache.

    The tile records are ~2 GB and a bag is read by scan. Caching the assembled
    bags means the repeated-CV loop reads each biopsy once rather than once per
    fold per repeat, which is the difference between a job and an afternoon.
    """

    def __init__(self, dim=1536):
        self.source, self.index = dl.tile_source()
        self.dim = dim
        self._cache = {}

    def bag(self, scan_ids):
        key = tuple(sorted(scan_ids))
        if key in self._cache:
            return self._cache[key]
        parts = []
        for s in key:
            if s not in self.index:
                # excluded_scans.csv records the ones that failed extraction by
                # decision; anything else means the record set is stale, and
                # dl.read_tiles says which in its own error
                continue
            parts.append(np.asarray(
                dl.read_tiles(self.source, self.index, s)["tile_embeddings"],
                dtype=np.float32))
        out = (np.concatenate(parts, axis=0) if parts
               else np.zeros((0, self.dim), np.float32))
        self._cache[key] = out
        return out


class SlideReader:
    """The same `.bag()` interface, but each row is a SLIDE, not a tile.

    Harrison's suggestion, 2026-08-10, and it answers a question the tile arm
    cannot: is distillation's benefit specific to tiles, or does it transfer to
    any image representation?

    It also sidesteps the tile cap entirely. Tile bags run to 10,618 rows and
    have to be truncated for a fixed jitted shape; GigaPath's slide encoder has
    already aggregated every tile of a slide into 768 dims, so a biopsy is 1-3
    rows and nothing is dropped. The failure that corrupted three reported
    result sets cannot occur in this representation.

    Deliberately the same interface as `BagReader`, so the student runs on one
    code path with `representation=wsi` and the tile-vs-WSI comparison is not
    confounded by a second implementation of the training loop.
    """

    def __init__(self, dim=768):
        slides, rows = dl.records()
        self.dim = dim
        if slides.shape[1] != dim:
            raise SystemExit(
                f"REJECTED: slides.npy is {slides.shape[1]}-dimensional, "
                f"config says {dim}.")
        self.by_scan = {r["scan_id"]: slides[i].astype(np.float32)
                        for i, r in enumerate(rows)}
        self._cache = {}

    def bag(self, scan_ids):
        key = tuple(sorted(scan_ids))
        if key in self._cache:
            return self._cache[key]
        parts = [self.by_scan[s] for s in key if s in self.by_scan]
        out = (np.stack(parts) if parts
               else np.zeros((0, self.dim), np.float32))
        self._cache[key] = out
        return out


def pad_batch(bags, max_tiles=None, rng=None):
    """(tiles, mask) padded to a common length, optionally subsampled.

    `max_tiles` with an `rng` subsamples WITHOUT replacement per bag, which is
    the augmentation described in the module docstring. `max_tiles` without an
    rng takes the first N deterministically, which is what an evaluation cap
    should do if one is ever needed -- a random score is not reproducible.
    """
    kept = []
    for b in bags:
        if max_tiles and len(b) > max_tiles:
            if rng is not None:
                pick = rng.choice(len(b), max_tiles, replace=False)
                b = b[np.sort(pick)]
            else:
                b = b[:max_tiles]
        kept.append(b)

    width = max((len(b) for b in kept), default=0)
    width = max(width, 1)
    x = np.zeros((len(kept), width, kept[0].shape[1] if kept else 1), np.float32)
    m = np.zeros((len(kept), width), np.float32)
    for i, b in enumerate(kept):
        x[i, :len(b)] = b
        m[i, :len(b)] = 1.0
    return x, m


def standardiser(reader, scan_lists):
    """(mu, sd) over the tiles of the rows given, for use on every split.

    Fitted on DEVELOPMENT rows only and applied to validation, the same rule
    `dataloader.load` follows. Computed by streaming rather than by stacking
    every tile: the development bags together are several hundred thousand
    tiles, and materialising them to take a mean is a gigabyte for two vectors.
    """
    total = np.zeros(reader.dim, np.float64)
    total_sq = np.zeros(reader.dim, np.float64)
    n = 0
    for scans in scan_lists:
        b = reader.bag(scans)
        if not len(b):
            continue
        total += b.sum(axis=0)
        total_sq += (b.astype(np.float64) ** 2).sum(axis=0)
        n += len(b)
    if not n:
        raise SystemExit("REJECTED: no tiles at all in the development rows.")
    mu = total / n
    var = np.maximum(total_sq / n - mu ** 2, 0.0)
    return mu.astype(np.float32), (np.sqrt(var) + 1e-6).astype(np.float32)
