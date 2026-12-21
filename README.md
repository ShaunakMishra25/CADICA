# CADICA Coronary Artery Disease Severity Classification

A reproducible research pipeline for classifying coronary artery stenosis severity from
coronary angiographic video frames in the CADICA dataset: a patient-level, three-class
benchmark built with PyTorch.

> **Status:** data preparation, sampling, patient-level cross-validation, dataset, model,
> training/evaluation CLI, experiment log, validated binary formulation, repeated-split CV
> (5 partitions: balanced accuracy 0.686 ± 0.035, AUC 0.776 ± 0.065), operating-point
> analysis, brightness-confound analysis, histogram-equalization probe, binary sampler-only
> repeated-CV probe with a pre-registered fresh confirmation (sampler rejected; weighted CE
> remains the default), and a final report are implemented and tested (79 tests). See
> [`docs/final_report.md`](docs/final_report.md) for the consolidated report.

> **Looking for the results?** [`docs/progress.md`](docs/progress.md) is the reviewer-facing
> chronological record: what was tried, what happened, and what is ruled out.
> [`docs/final_report.md`](docs/final_report.md) is the consolidated report, and
> [`docs/brightness_analysis.md`](docs/brightness_analysis.md) documents the acquisition
> confound check.

---

## Highlights

- **Patient-level evaluation.** Folds are stratified by severity and split by patient, so
  frames from one patient never appear in both training and validation.
- **Deterministic sampling.** Up to eight evenly spaced frames are sampled from every
  angiographic video, always including the first and last frame.
- **Portable manifests.** Sampling and split manifests store paths relative to the raw
  dataset root, so they work across machines.
- **Reproducible by default.** A fixed seed (`42`) and a documented pipeline make every
  split easy to regenerate.
- **Packaged and tested.** A `src/` layout, console entry points, and a pytest suite.

---

## Dataset

The pipeline expects the extracted CADICA distribution with this layout:

```text
CADICA/
├── metadata.xlsx
└── selectedVideos/
    ├── p1/
    │   ├── v1/
    │   │   └── input/
    │   │       ├── p1_v1_00001.png
    │   │       └── ...
    │   └── v2/
    └── p2/
```

The severity label comes from the metadata column
`Maximum degree of the coronary artery involvement` and is mapped to three classes:

| Severity | Class index | Patients | Sampled frames |
| -------- | ----------: | -------: | -------------: |
| `<20%`   |           0 |        6 |            384 |
| `20-50%` |           1 |        8 |            448 |
| `>70%`   |           2 |       28 |          2,210 |
| **Total**|             |   **42** |      **3,042** |

The cohort is strongly imbalanced (`>70%` accounts for roughly two thirds of patients),
which is why balanced accuracy, macro F1, and per-class recall should accompany plain
accuracy in any reported result.

The raw dataset is **not** stored in this repository. Point the pipeline at it with the
`CADICA_DATA_ROOT` environment variable.

---

## Repository layout

```text
.
├── data/
│   ├── folds/                    # patient_folds.csv + generated train/val splits
│   └── manifests/                # sampled_frames.csv
├── docs/                         # dataset and pipeline documentation
├── scripts/                      # exploratory and diagnostic scripts
├── src/cadica/
│   ├── cli/                      # build/sample/prepare/verify pipeline commands
│   ├── data/                     # loaders, sampling, PyTorch dataset
│   ├── models/                   # baseline CNN
│   └── config.py                 # paths, labels, experiment defaults
├── tests/                        # pytest suite
├── checkpoints/                  # model artifacts (ignored by Git)
├── results/                      # experiment outputs (ignored by Git)
├── Makefile
├── pyproject.toml
└── requirements.txt
```

---

## Getting started

### Requirements

- Python 3.10+
- PyTorch and torchvision
- The raw CADICA dataset

### Install

```bash
git clone <your-repository-url>
cd ClassificationImplementations

python -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"
```

### Point to the dataset

```bash
export CADICA_DATA_ROOT="/absolute/path/to/CADICA/CADICA"
```

If `CADICA_DATA_ROOT` is unset, `src/cadica/config.py` falls back to the original author's
local path. Set the variable for any portable or shared setup.

---

## Reproduce the data pipeline

Run every stage in order:

```bash
make pipeline
```

Or run the stages individually:

| Command                  | Output                                   | Purpose                                  |
| ------------------------ | ---------------------------------------- | ---------------------------------------- |
| `cadica-build-folds`     | `data/folds/patient_folds.csv`           | Patient-level stratified 5-fold splits   |
| `cadica-sample-frames`   | `data/manifests/sampled_frames.csv`      | Up to 8 evenly spaced frames per video   |
| `cadica-prepare-folds`   | `data/folds/train_fold_*.csv`, `val_*`   | Leave-one-fold-out train/validation CSVs |
| `cadica-verify-folds`    | console report                           | Leakage and coverage checks              |
| `cadica-inspect-folds`   | console report                           | Class balance per fold                   |

The pipeline is idempotent: rerunning it with the same seed and dataset produces the same
splits.

---

## Train a fold

```bash
cadica-train --fold 1 --epochs 10 --batch-size 16
```

The trainer:

- loads `data/folds/train_fold_<k>.csv` and `data/folds/val_fold_<k>.csv`;
- predicts **obstructive disease** (`>70%` vs rest) by default (`--task binary`); pass
  `--task 3class` for the original three-way target;
- standardizes each frame's intensity (per-image z-score) and weights the loss by
  patient-level class frequency instead of oversampling;
- augments only the training split when `--augment` is passed (off by default);
- pools frame probabilities within each video, then takes the maximum across videos, to
  match the patient-level "maximum stenosis" label;
- schedules the learning rate with `ReduceLROnPlateau` on patient-level macro F1;
- supports early stopping with a minimum-epoch guard;
- reports patient-level accuracy, balanced accuracy, macro F1, quadratic weighted kappa,
  ordinal MAE, obstructive-disease AUC, a confusion matrix, and a per-class classification
  report, for both the last and best epoch;
- writes outputs to the ignored `results/` and `checkpoints/` directories.

Why binary is the default: pooled over two seeds, binary balanced accuracy is 0.695 ± 0.134
against 0.524 ± 0.162 for the best three-class recipe (paired +0.171, 95% CI [0.030, 0.292],
9/10 folds won). Obstructive AUC is ~0.85 in both framings, so the ranking was always there;
the three-class decision rule was discarding it. See `docs/experiments.md` §4.6.

`<tag>` is `--run-tag` (default `baseline`). Use a unique tag per condition and seed.

| Output | Description |
| --- | --- |
| `results/<tag>_training_log_fold_<k>.csv` | Per-epoch loss, LR, metrics, best flag |
| `results/<tag>_patient_predictions_fold_<k>.csv` | Last-epoch predictions (fixed-budget headline) |
| `results/<tag>_best_patient_predictions_fold_<k>.csv` | Best-epoch predictions (secondary) |
| `checkpoints/<tag>_fold_<k>_last.pt` | Final model and optimizer state |
| `checkpoints/<tag>_fold_<k>_best.pt` | Best-macro-F1 weights |
| `results/<tag>_<variant>_per_fold.csv` | Aggregated per-fold metrics |
| `results/<tag>_<variant>_summary.csv` | Mean ± std across folds |

Useful options: `--run-tag`, `--seed`, `--lr`, `--num-workers`, `--device`, `--augment`,
`--no-early-stopping`, `--es-patience`, `--es-min-epochs`, `--scheduler`,
`--intensity-norm {none,standardize,equalize}` (`equalize` adds global histogram
equalization before standardization as an acquisition-confound probe),
`--loss {ce,weighted_ce,focal}`,
`--class-weight-power` (1.0 full inverse-frequency weighting, 0.5 softer, 0.0 off),
`--sampler {balanced,none}`, `--eval-aggregation {patient_mean,video_mean,video_max}`,
`--task {3class,binary}`, `--backbone {cnn,resnet18,efficientnet_b0}`,
`--train-csv`, `--val-csv` (for repeated splits), `--amp`,
`--no-cache-images` (deterministic frames are cached in RAM by default; caching is
disabled automatically with `--augment`). When images are cached, DataLoader workers are
set to zero internally because the cache already lives in RAM.

Re-score saved checkpoints under a different pooling rule without retraining:

```bash
cadica-evaluate --run-tag e1_noaug_s42 --variant last --aggregation video_max
cadica-aggregate --run-tag e1_noaug_s42_vmax --variant last
```

For the fixed-budget comparison protocol, disable early stopping so the last epoch is not
selected on the validation fold:

```bash
cadica-train --fold 1 --epochs 60 --run-tag e2_aug_s42 --no-early-stopping
cadica-aggregate --run-tag e2_aug_s42 --variant last
```

Or run all five folds and aggregate with Make:

```bash
make train-all RUN_TAG=e2_aug_s42 EPOCHS=60 EXTRA=--no-early-stopping
make aggregate RUN_TAG=e2_aug_s42 VARIANT=last
```

You can also run the module directly:

```bash
python -m cadica.cli.train --fold 1 --epochs 10
```

Or through Make:

```bash
make train FOLD=1 EPOCHS=10
```

---

## Python API

```python
from cadica.data import CADICADataset
from cadica.models import CADICACNN

dataset = CADICADataset()          # defaults to data/manifests/sampled_frames.csv
sample = dataset[0]

print(sample["image"].shape)       # torch.Size([3, 224, 224])
print(sample["label"])             # tensor(0..2)
print(sample["patient_id"])        # e.g. "p1"

model = CADICACNN(num_classes=3)
logits = model(sample["image"].unsqueeze(0))
```

To use a specific split:

```python
train_dataset = CADICADataset("data/folds/train_fold_1.csv")
val_dataset = CADICADataset("data/folds/val_fold_1.csv")
```

---

## Analysis scripts

```bash
python scripts/check_dataset.py      # raw dataset and metadata coverage
python scripts/inspect_videos.py     # videos per patient
python scripts/inspect_frames.py     # frames per video
python scripts/inspect_images.py     # image sizes and formats
python scripts/inspect_model.py      # architecture and parameter count
python scripts/view_sequence.py --patient p1 --video v1
```

`view_sequence.py` writes a frame-difference plot to `results/` and is headless-safe.

---

## Tests

```bash
pytest
```

Tests that require the raw dataset or generated manifests skip automatically when those
files are unavailable, so the suite also runs on a clean checkout.

---

## Reproducibility notes

- **Seed:** `42` for fold generation and training runs.
- **Split unit:** patient. `cadica-verify-folds` asserts that train and validation patient
  sets are disjoint for every fold.
- **Sampling:** `round(i * (n - 1) / (k - 1))` for `i = 0..k-1`, where `k = min(8, n)`.
  The first and last frames are always included.
- **Manifest paths:** relative to `CADICA_DATA_ROOT/selectedVideos`, never absolute.

See [`docs/dataset.md`](docs/dataset.md) and [`docs/pipeline.md`](docs/pipeline.md) for
details. Design rationale, the change log, and the experiment registry live in
[`docs/experiments.md`](docs/experiments.md); the chronological, reviewer-facing progress
record lives in [`docs/progress.md`](docs/progress.md).

---

## Additional analysis scripts

| Script | Purpose |
| --- | --- |
| `scripts/make_repeated_splits.py` | Build alternative stratified patient-level 5-fold partitions |
| `scripts/repeated_cv_analysis.py` | Fold- and partition-level summary across repeated CV tags; same-patient bootstrap across partitions |
| `scripts/operating_points.py` | Unbiased ROC operating table (no validation threshold tuning) |
| `scripts/brightness_analysis.py` | Raw vs scale-invariant image statistics and brightness-overlap control |
| `scripts/preprocessing_probe.py` | Feature-level probe of histogram equalization as a confound control |
| `scripts/compare_runs.py` | Paired per-fold comparison with bootstrap CI |
| `scripts/compare_repeated.py` | Paired repeated-partition comparison with same-patient bootstrap CI |
| `scripts/overlap_analysis.py` | Brightness-overlap subset AUC and score-feature correlations across repeated runs |
| `scripts/predict_patient.py` | Patient-level inference demo from a saved checkpoint |
| `scripts/make_report_figures.py` | Rebuild `docs/figures/` from saved results |

```bash
python scripts/make_repeated_splits.py --seeds 7 13 99 2024
python scripts/repeated_cv_analysis.py --tags e15_bin_cnn_s42 r7_bin_s42 r13_bin_s42
python scripts/operating_points.py --run-tag e15_bin_cnn_s42
python scripts/brightness_analysis.py --permutations 2000
python scripts/preprocessing_probe.py --permutations 2000
python scripts/compare_repeated.py \
  --baseline-tags e15_bin_cnn_s42 r7_bin_s42 r13_bin_s42 r99_bin_s42 r2024_bin_s42 \
  --candidate-tags e22_bin_eq_s42 r7_bin_eq_s42 r13_bin_eq_s42 r99_bin_eq_s42 r2024_bin_eq_s42 \
  --label standardize_vs_equalize
python scripts/overlap_analysis.py
python scripts/predict_patient.py \
  --checkpoint checkpoints/e18_bin_cnn_s137_fold_1_last.pt --patient p16
python scripts/make_report_figures.py
```

## Roadmap

- [x] Three-class training and evaluation CLI with per-class metrics, confusion matrix,
      and checkpointing.
- [x] Binary obstructive-disease task adopted as default after two-seed replication.
- [x] Optional augmentation and additional imbalance-handling strategies (class-weight
      exponent, focal loss, sampling) evaluated; augmentation and focal loss were negative.
- [x] Unbiased operating-point table (no validation threshold tuning).
- [x] Repeated patient-level splits, brightness-confound analysis, and report figures.
- [ ] Video-level models (temporal pooling or 3D CNN) instead of independent frames.
- [ ] Probability calibration and a pre-specified operating threshold chosen on training
      folds only.
- [ ] Acquisition-confound control (histogram matching / CLAHE / external matched cohort).

---

## Citation

If you use the CADICA dataset, cite the original dataset publication and follow its
license terms. This repository only provides the preprocessing and modelling code.

---

## License

No license has been added yet. Add a `LICENSE` file before distributing or publishing this
repository.
