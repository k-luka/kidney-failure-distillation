# Image-based Kidney Failure Prediction Through Distillation

Official JAX/Flax implementation of **Image-based Kidney Failure Prediction
Through Distillation** (SPIE Medical Imaging 2026, under review). Predicting
two- and five-year treated kidney failure from an archival kidney biopsy alone,
by distilling a model that reads a year of clinical records into one that reads
only tissue.

<font size=3><div align='center'> [**Paper**](#citation) | [**Datasets**](#datasets) | [**Model**](#model) | [**Training**](#training) | [**Inference**](#inference) | [**Results**](#results) </div></font>

<!-- figs/model_diagram.pdf is the asset submitted with the paper, which
     \includegraphics names by this exact path; the .png beside it is rendered
     from it for this README. Neither has a generator in this repository and
     neither should acquire one: a script called model_diagram.py used to
     write a different diagram to this path, and its orphaned output outlived
     it long enough to be mistaken for the real figure. Replace these by
     re-exporting from the paper, not by rebuilding them. -->
<p align="center">
  <img src="figs/model_diagram.png" width="90%" alt="Frozen teacher supervises a tissue-only student through a shared discrete-time hazard head">
</p>

Clinical guidelines attach referral and treatment decisions to a patient's
predicted risk of kidney failure, estimated with the Kidney Failure Risk
Equation (KFRE). KFRE needs four to eight laboratory variables that are
frequently absent from a record — computable for only 30% of 61,546 chronic
kidney disease patients in one health system. Biopsies are read routinely, but
whole-slide images matched to kidney failure outcomes are not plentiful, so
training an image model directly on the outcome produces poor results.

So the outcome is not what supervises the image model. A clinical teacher, fit
on the records of 119,171 patients who were never biopsied, is frozen and used
to supervise a student that reads tissue alone. Both end in the same
discrete-time hazard head, so the two horizons the paper reports are bins 3 and
9 of one output rather than two models.

## Results

Averaged over ten seeds on the same 76 held-out biopsies, distillation raises
Harrell's *C* by **+0.142** over an identical image-only baseline, for both
tissue representations:

| Model | Inputs | *C* | AUROC 2y | AUROC 5y |
|---|---|---|---|---|
| KFRE-4, published | 4 clinical variables | 0.862 | 0.931 | 0.929 |
| Teacher | 1 y of clinical labs | 0.876 | 0.946 | 0.953 |
| Slide embedding, direct | 768-d slides | 0.635 | 0.742 | 0.829 |
| **Slide embedding, distilled** | 768-d slides | **0.778** | **0.839** | **0.886** |
| Tiles, direct | 1,536-d tiles | 0.613 | 0.730 | 0.764 |
| **Tiles, distilled** | 1,536-d tiles | **0.754** | **0.812** | **0.843** |

The two differences carry 95% intervals from 10,000 paired resamples of
patients and of fits: **+0.142 [+0.052, +0.242]** for slide embeddings and
**+0.142 [+0.040, +0.247]** for tiles. **The AUROC gains point the same way and
do not separate from zero at either horizon**, so the claim is ranking across
follow-up rather than accuracy at a fixed horizon.

Held-out biopsies are drawn only from the 156 that KFRE-4 can score, so the 139
that it cannot — the patients an image-only model exists to serve — get their
own out-of-sample estimate, by rotating the hold-out over them in five folds.
The gain holds there: **+0.133** for tiles and **+0.112** for slide embeddings,
against a frozen teacher that reaches 0.800 *C* on the same 139.

Both tables are reproduced in `results/`, which the test suite reads back.
`arm_intervals.csv` holds Table 1's arms scored one at a time, and
`paired_bootstrap.csv` holds Table 1's differences, which is where the two
**+0.142** intervals above are — a paired resample is not recoverable from the
per-arm intervals beside it, so those six cells live in that file and nowhere
else. `rotation_pooled.csv` holds Table 2's arms and its differences together.
`teacher_reference.csv` carries the teacher row of *both* — `paper's held-out
76` is Table 1's, `rotation's 139` is Table 2's — because one script scores
the frozen teacher on both populations in a single pass. The two Table 1 files
also carry rows the paper does not print, so take the `full` population and
ignore the G3a+ subgroup beside it.

## Requirements Installation

```bash
git clone https://github.com/k-luka/SPIE.git
cd SPIE
pip install -e .
```

**Editable is not optional.** `configs/` and `data/labels.csv` sit beside the
package rather than inside it, and `spie/config.py` finds them by walking up
from its own file. Three extras are separated because most runs need none of
them:

```bash
pip install -e ".[slides]"      # torch + array_record, to read the .pt embeddings
pip install -e ".[figures]"     # matplotlib + scipy, to draw the paper figures
pip install -e ".[pathology]"   # openpyxl, to read the morphometry workbooks
```

Python 3.12 or newer. The models are JAX/Flax `nnx`; a GPU is needed to fit them
and not to score them. Versions are unpinned in `pyproject.toml` deliberately —
but every number above was produced under **jax 0.11.0 on one NVIDIA L4**, and
`scripts/run_all.sh` refuses to start a fitting stage until it has confirmed
that jax sees a non-CPU device and can compile a matmul on it. A backend that
loads but cannot compile for the architecture fails inside the first training
step, not at import.

    flax, grain, jax, jaxtyping, numpy, omegaconf, optax, pandas

## Datasets

Two health systems contribute a record extract and archival kidney biopsy
slides each. Whole slides are encoded once by frozen
Prov-GigaPath~[[1]](#references) into 1,536-d tiles and 768-d slide vectors;
nothing downstream reads pixels.

| Dataset | Modality | Volumes | Download Link |
|---|---|---|---|
| UF Shands records | EHR | 44,527 patients | Not released |
| IU records | EHR | 74,865 patients | Not released |
| UF Shands biopsies | WSI, PAS | 192 biopsies | Not released |
| IU biopsies | WSI, PAS and H&E | 104 biopsies | Not released |

Two cohorts are built from those four sources, and the split between them is
what the method rests on:

| Cohort | Rows | Events | Role |
|---|---|---|---|
| **A** — records, CKD G3+, never biopsied | 119,171 patients | 14,933 KRT | fits the teacher |
| **B** — biopsies | 296 biopsies (295 patients) | 97 KRT | trains the student, 220 / **76 held out** |

The 221 patients who appear in both are held out of A, so the teacher never
sees a patient its student will be scored on. Endpoint throughout is treated
kidney failure — dialysis or transplant — with death censoring follow-up.

The cohort extraction (OMOP queries against each site's staging tables) and
the WSI embedding jobs run against institution-internal infrastructure and are
not part of this release.

> ### There is no data release
>
> Patient-level data from both health systems is not public and is not
> included here. No release has been approved. This repository contains the
> method, training and evaluation code, configurations, and the aggregate
> result tables under `results/`. Code that reads `data/labels.csv` and the
> other cohort files expects them to be built from the restricted sources.

With the cohort mounted, `$SPIE_DATA` points at it; without the variable,
`data.roots` in `configs/base_config.yaml` is tried in order. Everything under
`compiled/` is derived and rebuildable, and everything outside it is extraction
output that is never edited in place.

## Model

Two models and one head. The teacher reads a year of clinic days from a patient
who was never biopsied; the student reads one biopsy and nothing else; both emit
the same ten half-year discrete-time hazard logits.

| Model | Reads | Fitted on | Download Link |
|---|---|---|---|
| Teacher, history encoder | 26 labs per visit, 32 visits | cohort A | Not released |
| Student, ABMIL over tiles | 1,536-d tiles, 512 per bag | cohort B | Not released |
| Student, attention over slides | 768-d slide vectors | cohort B | Not released |

Predictions are matched on the complementary log-log scale, which stretches the
near-zero range where most risks lie, and the full objective is
`α·BCE + (1−α)·distil` with `α = 0.3`. Setting `α = 1` reduces training to the
outcome loss alone — the direct baseline every distilled row is compared
against, identical in architecture and in every hyperparameter.

**Every training run writes its weights.** `save_to` is a path in every arm's
config and defaults to `output/checkpoints/`; one file per arm, representation
and seed, in the single format `spie/models/checkpoint.py` defines. The
standardiser travels with the parameters, because a model reloaded against
re-derived centre and scale is silently mis-fed rather than visibly broken.
Weights are not committed and are not released.

## Training

Compile the extracts once per re-extraction. Each writes one directory under
`compiled/` and each refuses to write rather than emit a table it cannot
reconcile:

```bash
convert-embeddings          # compiled/embeddings/   slide + tile records
convert-pathology           # compiled/pathology/    morphometry workbooks
convert-structured          # compiled/structured/   the EHR
build-cohort                # data/labels.csv, and the frozen split
build-history               # the teacher's per-visit tensors
build-history --imaged      # the same, anchored at the biopsy date
```

Then fit. `key=value` overrides that arm's config file, and an unknown key is
an error rather than a silent no-op:

```bash
eval-teacher save_to=ckpt/                       # the cohort A history teacher
eval-student representation=tiles \              # distillation from it
  teacher=ckpt/teacher_history_365d_seed101.npz \
  imaged_history=history_imaged_365d_v32.npz
eval-student representation=wsi ...              # the same loop on slide vectors
eval-image                                       # direct supervision, no teacher
eval-mlp features=clinical                       # the clinical / morphometry MLPs
eval-tabular                                     # random survival forest, ridge Cox
eval-kfre                                        # the published KFRE
```

`scripts/run_all.sh` runs every experiment behind a reported number, in
dependency order, on one commit:

```bash
scripts/run_all.sh          # every stage
scripts/run_all.sh --list   # what the stages are and what each one fills
scripts/run_all.sh student  # one experiment, on its own
scripts/run_all.sh --dry-run    # the exact command behind every stage
```

`scripts/run_rotation.sh` is the second table: five runs of `run_all.sh image
student` against a labels file whose `split` column holds out one fifth of the
139 KFRE-4 cannot score, pooled by `pool-rotation` into one out-of-sample
estimate. No fold's number is read on its own.

**Two seeds, and they do different things.** `cohort.seed` draws the
development/validation split once, into a column of `data/labels.csv` that every
arm filters and none redraws, so every row of every table is scored on the
identical 76 biopsies. The fit seeds in `configs/<stage>/config.yaml` reach only
initialisation, the inner early-stopping fold and minibatch order; each biopsy-
side arm fits all ten and reports their mean.

**Nothing here cross-validates.** Only held-out numbers are reported, and the
repeated-CV paths are deleted rather than switched off, so there is no flag that
turns one back on. Every interval comes from `spie.evaluate.paired_bootstrap`,
which resamples the held-out biopsies paired across arms and resamples the fits.

The unit tests are the gate `run_all.sh` runs before any stage, and they run
without pytest because the cluster has none:

```bash
python tests/run.py
```

## Inference

Scoring a fitted arm does not need a GPU and does not need a refit. Load the
checkpoint, and the standardiser it was fitted under comes back with it:

```python
from spie.evaluate.eval_student import load_student

model, meta = load_student("output/checkpoints/student_distil_tiles_seed101.npz")
risk_2yr, risk_5yr = predict(model, rows, reader, cfg, meta["centre"], meta["scale"])
```

`load_teacher`, `load_image` and `load_mlp` are the same call for the other
arms. A checkpoint whose parameters do not match the architecture asked for
raises rather than loading what fits.

Each eval run also writes `output/predictions_validation_<arm>.csv`, one row
per patient with both horizons, which is what the figures read:

```bash
make-figures                # the tile student against published KFRE-4
make-figures ... format=pdf # vector, for the paper
calibration                 # a Brier table from the same files, and a CSV
competing-death             # Kaplan-Meier against Aalen-Johansen, printed
```

Only `make-figures` draws, and only it needs the `[figures]` extra;
`pyproject.toml` says why, which is that matplotlib and scipy are imported
inside `evaluate/figures.py` and nowhere else. `calibration` and
`competing-death` print tables and need neither. None of the four needs a GPU
or a refit, and only `competing-death` needs the mount, because it reads the
cohort's death dates rather than a prediction file.

## References

The code is original to this work. Three components are other people's and are
used as specified rather than reimplemented:

- [Prov-GigaPath](https://github.com/prov-gigapath/prov-gigapath) — the frozen
  slide and tile encoder, used for inference only.
- [Gated attention pooling](https://proceedings.mlr.press/v80/ilse18a.html) —
  Ilse et al., their Eq. (9), unmodified.
- [The Kidney Failure Risk Equation](https://doi.org/10.1001/jama.2011.451) —
  Tangri et al., published coefficients, as the comparator.

## Citation

The code is only for research purposes. If you have any questions regarding how
to use this code, contact the authors.

Kindly cite the following paper if you use our code.

```bibtex
@inproceedings{luka2026image,
  title={Image-based Kidney Failure Prediction Through Distillation},
  author={Luka, Kirill D. and Chojnowski, Harrison and Afsari, Fatemeh and
          Beharry, Christina D. and Liu, Xingke and Reeves, Nathan and
          Ansari, Ishaq and Singletary, Audrey and Clapp, William L. and
          Ranka, Sanjay and Su, Jing and Eadon, Michael T. and Sarder, Pinaki},
  booktitle={SPIE Medical Imaging},
  year={2026}
}
```
