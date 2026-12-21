# Experiments, decisions, and change log

This file records **why** an approach was chosen over its alternatives, **what** changed in
the code, and **what** was measured. It is the project's memory. For the readable,
chronological, reviewer-facing version — what was tried, what the result was, what is now
ruled out — see [`progress.md`](progress.md).

## Rules

1. Record a decision **before** implementing it, with the alternatives that were rejected.
2. Change **one factor at a time**. If two things change, add two entries.
3. Freeze the evaluation protocol before comparing experiments. If the protocol changes,
   previously reported numbers are no longer comparable — say so explicitly.
4. Never augment or resample the validation split.
5. Report patient-level metrics as **mean ± std across folds**, and across seeds when
   augmentation is on.
6. Append corrections; do not silently rewrite history.

---

## 1. Current protocol

Status: **accepted** — protocol decided 2026-11-24.

| Item | Setting | Status |
|---|---|---|
| Split | Patient-level stratified 5-fold, seed 42 | frozen |
| Unit of analysis | Patient (mean of frame probabilities) | frozen |
| Input | 512×512 grayscale → RGB, resize 224×224 | frozen |
| Eval transform | resize + tensor + per-image standardize, deterministic | frozen |
| Train transform | none by default (`--augment` opt-in): affine ±7°, translate 5%, scale 0.95–1.05, brightness/contrast 0.15, Gaussian noise std 0.02 p=0.5 | accepted |
| Intensity normalization | per-image z-score (`--intensity-norm standardize`) | adopted (D-013) |
| Horizontal flip | disabled (p=0.0) | provisional |
| Epochs | 60 maximum; `min_epochs=20` before early stopping may fire | accepted |
| Optimizer | Adam, lr 1e-3, batch 16 | accepted |
| Imbalance handling | class-weighted CE on patient-level counts, **no sampler** (`--loss weighted_ce --sampler none`) | adopted (D-013) |
| LR schedule | `ReduceLROnPlateau`, `mode=max`, factor 0.3, patience 3, min_lr 1e-6 | accepted |
| Early stopping | patience 10, `min_delta=0.02`, `min_epochs=20`, enabled by default | accepted |
| Monitored metric | patient-level macro F1 | accepted |
| Patient pooling | `--eval-aggregation video_max`: mean within each video, elementwise max across videos | adopted (D-014) |
| Headline metric | patient-level macro F1 and balanced accuracy, mean ± std | frozen |
| Reporting | **last epoch (fixed budget)** is the headline; **best epoch** is reported as secondary and restores best weights | accepted |

**Important:** the CLI enables early stopping by default, which makes the last epoch
selected on the validation fold. For the fixed-budget headline, run with
`--no-early-stopping`. Separately, `--early-stopping` runs produce the secondary
best-epoch table.

---

## 2. Decision log

### D-001 — Split and evaluate by patient, not by frame

**Status:** accepted
**Context:** Frames from one patient and video are highly correlated.
**Decision:** Patient-level stratified 5-fold CV; patient-level metrics.
**Alternatives rejected:** random frame split; video-level split.
**Why rejected:** frame splits leak patient identity and inflate results; video-level splits
still put the same patient on both sides.
**Consequences:** validation folds contain 8–9 patients and only 1–2 patients from each
minority class, so single-fold metrics are high variance.

### D-002 — On-the-fly augmentation instead of offline upsampling

**Status:** accepted
**Context:** The cohort is imbalanced (6 / 8 / 28 patients; 384 / 448 / 2210 frames).
**Decision:** Augment inside `CADICADataset.__getitem__` on the training split only.
**Alternatives rejected:** pre-generating augmented PNGs until each class reaches N;
hybrid offline + online.
**Why rejected:** offline copies add little new information, inflate disk use, risk
train/validation leakage through augmented duplicates, and go stale whenever the
augmentation policy changes. On-the-fly also gives a different variant each epoch.
**Consequences:** augmentation cannot change the class prior or create new patients. It
reduces overfitting; the sampler remains responsible for the prior. Convergence is slower,
so the epoch budget must be larger.

### D-003 — Horizontal flip disabled by default

**Status:** provisional
**Context:** Angiography encodes coronary laterality (LCA vs RCA).
**Decision:** Ship the flag, default `horizontal_flip_p=0.0`.
**Alternatives rejected:** flip with p=0.5 as a generic augmentation.
**Why rejected:** generic CNN practice does not automatically transfer to anatomy where
left/right is meaningful. The label may depend on it.
**Consequences:** enable only if an ablation improves mean macro F1 across folds and seeds.

### D-004 — Augment training only; keep the evaluation transform fixed

**Status:** accepted
**Context:** Any change at validation time invalidates comparisons.
**Decision:** `build_train_transform()` for train, `build_eval_transform()` everywhere else.
**Alternatives rejected:** augmenting validation as a form of TTA inline.
**Why rejected:** contaminates model selection; TTA belongs in a separate, explicit step.
**Consequences:** monitored validation metrics stay deterministic and comparable.

### D-005 — Keep augmentation mild

**Status:** accepted
**Context:** 42 patients, low data.
**Decision:** rotation ≤10°, translation ≤7%, zoom 0.95–1.05, jitter ≤0.2, noise std
≤0.03.
**Alternatives rejected:** large rotations (>15°), elastic warps, cutout.
**Why rejected:** they distort the vessel geometry the label depends on, and with this
sample size they cost more than they add.
**Consequences:** augmentation is a regularizer here, not a source of new information.

### D-006 — Monitor patient-level macro F1; never train loss

**Status:** accepted
**Context:** Early stopping and LR scheduling need one signal.
**Decision:** Monitor patient-level macro F1 (`mode="max"`).
**Alternatives rejected:** train loss; frame-level validation loss; accuracy.
**Why rejected:** train loss is not comparable across epochs under on-the-fly
augmentation; accuracy is dominated by `>70%` (28/42 patients); frame-level loss ignores
the patient-level evaluation unit.
**Consequences:** the signal is noisy. In fold 1, `20-50%` has a single patient, so one
misclassified patient moves macro F1 by roughly 0.33. Patience and `min_delta` must absorb
that.

### D-007 — Correct imbalance one mechanism at a time

**Status:** accepted
**Context:** Sampler, class-weighted loss, focal loss, and augmentation all push toward the
minority classes.
**Decision:** Keep `WeightedRandomSampler` as the baseline; add class-weighted or focal
loss as a separate experiment, not on top by default.
**Alternatives rejected:** sampler + class weights + augmentation stacked immediately.
**Why rejected:** over-correction can hurt `>70%` recall and is impossible to attribute.
**Consequences:** the ablation matrix in §5 tests each mechanism separately.

### D-008 — Fixed budget for the headline, early stopping as secondary

**Status:** accepted (2026-11-24)
**Context:** Early stopping selects the best epoch on the same validation fold later used
for reporting. Best-of-N selection favors the condition with more variance (augmentation
increases variance), which biases the comparison.
**Decision:** the headline comparison uses a fixed 60-epoch budget with early stopping
**off** and reports the last epoch. Early stopping and best-checkpoint are a second,
clearly labelled analysis; the best-epoch weights are restored before scoring and both
last and best results are written.
**Alternatives rejected:** headline numbers from the best early-stopped epoch.
**Why rejected:** optimistic selection bias, larger here because validation folds have
8–9 patients.
**Consequences:** two result tables. `--no-early-stopping` produces the fixed-budget table;
`--early-stopping` produces the secondary best-epoch table. Aggregation supports both via
`--variant last` and `--variant best`.

### D-009 — Report across folds and seeds

**Status:** accepted
**Context:** One validation fold has 1–2 minority patients; one run is not evidence.
**Decision:** Aggregate all 5 folds, and use 2–3 seeds per condition when augmentation is
on.
**Alternatives rejected:** single-fold development runs as final results.
**Why rejected:** the effect size of augmentation is likely smaller than fold-to-fold and
seed-to-seed noise.
**Consequences:** more compute; a fold-aggregation script is required, not optional.

### D-010 — Normalize intensity per image before training

**Status:** accepted (2026-11-25), to be validated in E7/E8
**Context:** §4.2c shows class-correlated global intensity and contrast: a brightness
threshold beats the model on `>70%` vs rest. Photometric augmentation destroys that
shortcut and the augmented run then fails to fit.
**Decision:** add `--intensity-norm {none,standardize}`. `standardize` applies a per-image
z-score after `ToTensor`, so every frame has zero mean and unit variance.
**Alternatives rejected:** dataset-level mean/std normalization (does not remove per-image
exposure differences); CLAHE or histogram equalization (better for vessel contrast, but
adds an OpenCV/scikit-image dependency and is a larger change).
**Why rejected:** they do not isolate the exposure confound as cleanly, or cost a new
dependency.
**Consequences:** input range changes, so Gaussian-noise strength must be re-tuned;
normalization may also remove clinically meaningful contrast information. This is a
diagnostic ablation, not automatically the final preprocessing.

### D-011 — Test loss-based imbalance handling without the sampler

**Status:** accepted (2026-11-25), to be tested in E9/E10
**Context:** §4.2e shows the balanced sampler over-predicts the rarest class at
convergence; D-007 forbids stacking mechanisms without attribution.
**Decision:** add `--loss {ce,weighted_ce,focal}` and `--sampler {balanced,none}`. Test
weighted CE and focal loss with the sampler **off** against the sampler-only baseline.
Class weights are derived from patient-level counts (6 / 8 / 28), normalized to mean 1.
**Alternatives rejected:** sampler plus class weights (double correction, unidentifiable);
prior correction at inference (complementary, but later).
**Why rejected:** they confound the comparison or require calibrated probabilities first.
**Consequences:** focal loss adds a `gamma` hyperparameter; results must be compared on
macro F1 and per-class recall, not accuracy.

### D-012 — Add ordinal metrics

**Status:** accepted (2026-11-25)
**Context:** severity is ordered, and §4.2b shows the errors are mostly between adjacent
classes. Macro F1 treats `<20%`→`20-50%` like `<20%`→`>70%`.
**Decision:** add quadratic weighted kappa (QWK) and ordinal MAE to fold aggregation.
**Alternatives rejected:** keep macro F1 only.
**Why rejected:** it hides whether a model is improving the clinically meaningful
boundaries.
**Consequences:** aggregation emits QWK and MAE alongside macro F1; macro F1 stays the
primary metric for comparability with E1/E2.

### D-013 — Adopt per-image standardization + class-weighted CE as the default recipe

**Status:** accepted (2026-11-25); **effect not replicated**, see §4.4 and the note below
**Note (2026-11-25, after §4.4):** on seed 137 E9 scored 0.354 macro F1 against E1's 0.465,
and the paired two-seed difference is −0.004 ± 0.189. The defaults are kept because no
configuration is reliably better and weighting avoids the sampler's over-prediction of the
rarest class, **not** because E9 is proven superior. Do not cite D-013 as evidence that
normalization or weighting improves accuracy.
**Context:** E7–E10 (D-010, D-011) were compared under the frozen fixed-budget protocol.
E9 — per-image standardization, class-weighted CE, no sampler, no augmentation — won the
headline comparison: macro F1 0.514 ± 0.119 vs 0.411 ± 0.187 (E1), accuracy 0.714 vs 0.544,
balanced accuracy 0.553 vs 0.424, ordinal MAE 0.381 vs 0.575.
**Decision:** make E9 the CLI defaults: `--intensity-norm standardize`,
`--loss weighted_ce`, `--sampler none`, `--augment` off. Baselines remain reproducible by
passing `--intensity-norm none --loss ce --sampler balanced --no-augment` (E1) or `--augment`
(E2).
**Alternatives rejected:** E10 focal loss (headline macro F1 0.381, below E9; its strong
best-epoch table 0.720 ± 0.160 is selection-biased and not a fixed-budget result);
E1 sampler-only baseline (loses on macro F1, balanced accuracy, accuracy and ordinal MAE);
E8 normalization + augmentation (degenerate: train loss stalled near 0.85, accuracy 0.119).
**Why rejected:** none of them beat E9 on the pre-registered headline metric.
**Consequences:** `--augment` is now opt-in, so previously documented commands that relied on
augmentation being on must pass it explicitly. Augmentation remains available and documented
as a negative result on this cohort rather than removed. E9 nearly never predicts `<20%`
(recall 0.10), so the rarest class is still unsolved; that is the next target (E11+).

### D-014 — Pool each video separately before combining, and match pooling to the label

**Status:** accepted (2026-11-25), supersedes the implicit "mean all frames" rule
**Context:** The label is the patient's maximum stenosis across vessels, but every reported
run pooled all validation frames from all videos into one patient vector. A `>70%` patient
also has videos of healthy vessels, so severe-video evidence was diluted. A re-scoring of
existing checkpoints (no retraining) measured `video_max` — mean within each video, then
elementwise maximum across videos — against the historical `patient_mean`.
**Decision:** add `--eval-aggregation {patient_mean,video_mean,video_max}`, default
`video_max`, and a `cadica-evaluate` CLI that rewrites patient predictions from saved
checkpoints under a chosen pooling rule.
**Alternatives rejected:** `patient_mean` (dilutes the diseased vessel, higher fold
variance); `video_top` (use only the most confident video) — it scored lower and discards
evidence from the other videos.
**Why rejected:** they are less faithful to a maximum-involvement label.
**Consequences:** pooling changes the reported numbers, so runs before D-014 are
`patient_mean` and must say so. Empirically the gain is small and seed-dependent
(§4.4): pooled macro F1 0.425 → 0.460 for E9 but 0.438 → 0.425 for E1, and the paired
difference stays inside noise. The reliable effect is **lower fold variance** (E1 std
0.186 → 0.078). Adopt it for correctness and stability, not as a performance claim.

### D-015 — Add a binary obstructive-disease task

**Status:** accepted (2026-11-25), first run E15/E16
**Context:** §4.4 shows a stable ROC AUC of 0.80–0.84 for `>70%` vs rest in every run,
while the three-class macro F1 stays near 0.44. The `<20%` class has six patients and is
predicted almost never; macro F1 is dominated by that boundary and discards the ranking
the model already has.
**Decision:** add `--task {3class,binary}`. Binary predicts `<=70%` vs `>70%` from the same
frames, with patient-level class weights (14 vs 28 patients). Keep three-class available for
comparability. Report AUC (`auc_obstructive`) in every aggregation, including three-class
runs, so ranking quality is visible regardless of task.
**Alternatives rejected:** ordinal regression (CORAL) — the more principled use of the
ordering, but a larger change; threshold search on the validation fold — leaks selection
into the headline; merging `20-50%` into `>70%` — clinically wrong.
**Why rejected:** ordinal regression is the natural follow-up once the binary baseline is
measured; the other two bias or misrepresent the label.
**Consequences:** binary and three-class scores are not directly comparable, so the registry
records the task explicitly. Binary AUC is the primary number for this task; accuracy at 0.5
is secondary because probabilities are not calibrated.
**Outcome (2026-12-13, §4.6): confirmed on two seeds.** Pooled over seeds 42 and 137 (n=10
fold-runs), binary balanced accuracy is 0.695 ± 0.134 against 0.524 ± 0.162 for the best
three-class recipe, a paired difference of **+0.171 [+0.030, +0.292] winning 9/10 folds** —
the first comparison in this project whose interval excludes zero. Against the original
baseline it is +0.219 [+0.092, +0.341]. `--task` therefore defaults to `binary`; three-class
remains available via `--task 3class`.

### D-016 — Pretrained ImageNet backbone, last block fine-tuned

**Status:** accepted (2026-11-25), first run E16/E17
**Context:** The from-scratch four-block CNN sees 42 patients and 382 near-duplicate videos.
Every experiment so far topped out at the same macro F1, consistent with capacity and
sample size, not optimization.
**Decision:** add `--backbone {cnn,resnet18,efficientnet_b0}` with ImageNet weights. By
default freeze everything except the classifier head and the final block (`layer4` for
ResNet-18, `features.8` for EfficientNet-B0), because full fine-tuning on 42 patients
overfits within a few epochs. `--unfreeze-backbone` and `--no-pretrained` expose the
ablations.
**Alternatives rejected:** full fine-tuning by default (overfits, and the last block already
adapts the features); training from scratch at higher resolution (more capacity without the
prior that makes 42 patients workable).
**Why rejected:** both increase variance without addressing the sample-size problem.
**Consequences:** a 45 MB download per backbone on first use. Pretrained and scratch numbers
are separate protocols and must not be pooled.
**Outcome (2026-12-13, §4.5): negative.** The interactive interpretation this decision
assumed — that a from-scratch CNN on 42 patients was capacity-limited — was tested and did
not hold. On the binary task ResNet-18 is indistinguishable from the scratch CNN
(balanced accuracy −0.003, 1/5 folds); on three-class it is significantly worse (−0.089,
0/5 folds). Obstructive-disease AUC is 0.80–0.88 for every backbone, so extra capacity
redistributes errors rather than adding information. The flag is kept for completeness and
reproducibility, but **do not pursue bigger or pretrained backbones as a performance fix on
this cohort.**

### D-017 — Oversampling and class-weighted loss are the same mechanism; keep weighting

**Status:** analysis accepted (2026-12-13); binary + sampler corner tested 2026-12-21 (E25, E30–E54); confirmatory fresh evaluation rejected the sampler
**Context:** Question raised whether oversampling the minority class during training until it
matches the majority would improve results, i.e. whether the current weighted-CE recipe is
leaving performance on the table.
**Analysis:** For a sample drawn from class *c* with probability *p_c*, the expected gradient
of unweighted cross-entropy equals the gradient of a loss weighted by *p_c*. Oversampling the
minority to parity therefore *is* inverse-frequency weighting. The binary recipe already uses
inverse-frequency patient weights (1.33 : 0.67, from 14 non-obstructive vs 28 obstructive
patients), so the proposed rebalancing is already in effect, in the lower-variance form.
Supporting three-class evidence: the original `WeightedRandomSampler` baseline lifted `<20%`
recall from 0.10 to 0.30 but collapsed `20-50%` recall from 0.70 to 0.30, and macro F1 fell
from 0.514 to 0.411 (E1 vs E9). No data is created by duplication; attention is only moved
between classes.
**Decision:** continue with class-weighted loss as the imbalance mechanism. Do not add
image-level oversampling.
**Alternatives considered:** random oversampling (equivalent to the sampler, already tested in
the three-class setting); SMOTE-style synthesis (not meaningful for angiographic frames and
would fabricate anatomy); minority-only augmentation (augmentation is already a negative
result, E2/E8).
**Consequences / open corner:** the *binary* task has never been run with the sampler, and
there the minority (`<=70%`, 14 patients) is the under-called side (recall 0.67 vs 0.75), so a
single `--sampler balanced` run is a fair confirmation rather than a repetition. Expected
effect is small. A duplication-specific risk is that re-seeing frames from only 14 patients
encourages patient memorisation; patient-level folds hide this from the validation score, so
any gain would need external validation before being believed.

**Update 2026-12-21 (E25, E30–E38; §4.9):** the binary + `--sampler balanced` corner
was tested across five patient-level partitions at both seeds. Averaged over the 10
partition-seed pairs the sampler shifts the operating point toward the non-obstructive
class (recall `<=70%` +0.121 [+0.027, +0.232], 9/10; recall `>70%` −0.021 [−0.053,
+0.004], 2/10), raises partition mean balanced accuracy +0.050 [−0.000, +0.107] (9/10;
fold-level +0.055 [+0.025, +0.087], 23/50) and rank AUC +0.039 [+0.006, +0.075] (6/10),
with no confirmed cost in obstructive recall. The analytic expected-gradient equivalence
still holds, but finite-sample/batch-normalised training is not equivalent: the sampler's
draw-to-draw class ratio produces a genuine operating-point shift. The evidence rule is
not met on the primary metric at partition level (balanced-accuracy CI lower bound 0.000;
23/50 fold-runs), so the sampler was not adopted at that stage and weighted CE remained
the default pending the pre-specified confirmatory evaluation reported below.

**Confirmatory update 2026-12-21 (E43–E54; §4.11):** the pre-registered fresh evaluation
did not confirm the candidate. On 3 fresh partitions × 2 fresh training seeds the paired
partition-level balanced-accuracy difference was −0.021 [−0.082, +0.048] (4/6 pairs;
9/30 fold-runs) and recall `>70%` fell by −0.113 [−0.179, −0.056] (0/6 pairs; 1/30
fold-runs). All three adoption criteria in §4.10 failed. Weighted CE remains the default,
and the sampler is no longer an open candidate.

### D-018 — Cache deterministic transformed frames in RAM

**Status:** accepted (2026-12-19)
**Context:** On this machine the raw frames live on an NTFS mount and re-decoding
2,400 PNGs every epoch dominated training time (~20 s/epoch without cache vs
~5 s/epoch with deterministic tensors cached). Caching changes nothing
mathematically for the adopted no-augmentation recipe.
**Decision:** add `--cache-images` (default on; disabled automatically when
`--augment` is on) to `CADICADataset`. When the cache is on, DataLoader workers
are set to 0 internally because the dataset is already in RAM and worker
processes can fail to start with a large in-memory cache under Python 3.14's
forkserver.
**Alternatives rejected:** pre-resizing raw files on disk (new derived dataset);
increasing workers/keeping disk reads (still I/O-bound).
**Consequences:** ~4× faster folds; reproducibility of deterministic transforms
is preserved; runs with augmentation keep the on-the-fly path.

### D-019 — Report operating points without tuning thresholds on validation

**Status:** accepted (2026-12-19)
**Context:** The binary task under-calls the non-obstructive class; choosing a
threshold on the validation fold would leak selection into the headline.
**Decision:** `scripts/operating_points.py` reports the stored-decision
sensitivity/specificity, threshold-free ROC AUC, and sensitivity at fixed
specificity/specificity at fixed sensitivity *without* selecting a threshold.
Any operating point is for the reader to choose.
**Alternatives rejected:** oracle threshold on validation; picking the threshold
that maximises validation balanced accuracy and reporting it as a result.
**Consequences:** no threshold tuning is claimed; per-fold specificity is coarse
because each fold has only ~3 negatives, so the pooled table and per-fold AUCs
are reported with that caveat.

### D-020 — Repeated patient-level partitions for split-variance estimation

**Status:** accepted (2026-12-19)
**Context:** Two seeds on the same partition measure training-seed variance, not
split variance, and fold variance dominates at 42 patients.
**Decision:** generate alternative stratified patient-level 5-fold partitions
with `scripts/make_repeated_splits.py` and support manifest overrides
(`--train-csv`, `--val-csv`) in `cadica-train`. Runs on alternative partitions
use the same fixed-budget protocol.
**Alternatives rejected:** averaging more seeds on the same partition (does not
sample split variance); bootstrap of patients only (ignores fold assignment).
**Consequences:** each additional partition costs 5 fold-runs; two additional
partitions (seeds 7 and 13) were run alongside the original seed-42 partition
(E15). Equal-budget across splits is maintained.

### D-021 — Class-weight exponent for the non-obstructive error mode

**Status:** accepted (2026-12-19)
**Context:** `<=70%` recall is 0.53–0.67 vs 0.75–0.83 for `>70%`. The
inverse-frequency binary weights are 1.33 (`<=70%`) : 0.67 (`>70%`), yet the
minority side is still under-called.
**Decision:** add `--class-weight-power` to scale class weights as
`(1 / patient_count) ** power`, mean-normalised (1.0 = existing recipe, 0.0 =
uniform, >1 = stronger minority emphasis). Tested power 2.0 (E19) as the
direction that increases minority recall; keep the result exploratory until a
second seed confirms it.
**Alternatives rejected:** stacking the balanced sampler with weighted loss
(two mechanisms at once, D-007); tuning the decision threshold on validation
(rejected in D-019).
**Consequences:** default remains power 1.0 so existing results are unchanged;
power is recorded in checkpoint provenance.

### D-022 — Histogram equalization as a pre-specified confound-control probe

**Status:** accepted (2026-12-20)
**Context:** Per-image z-scoring removes affine brightness/contrast, but the
feature analysis in §4.7 shows class-correlated marginal distribution shape
(skewness AUC 0.811) and relative edge energy (AUC 0.788). Global histogram
equalization is a deterministic, parameter-free monotonic mapping to an
approximately uniform intensity distribution, so it removes marginal-shape
differences without fitting anything on data.
**Decision:** add `--intensity-norm equalize` (global histogram equalization on
each grayscale frame, followed by per-image z-scoring) as an opt-in mode; keep
`standardize` as the adopted default. Measure its effect first at feature level
(`scripts/preprocessing_probe.py`), then as E22 and E26–E29 with the frozen
binary recipe on five patient-level partitions. Do not adopt without
multi-partition evidence.
**Alternatives rejected:** CLAHE (tile/clip parameters and not installed);
histogram matching to a dataset reference (requires fitting a reference and can
leak split information); adopting equalization from one feature table alone.
**Consequences:** opt-in only; existing runs and defaults are unchanged.
Equalization does not remove residual class differences in relative edge
energy (see §4.7), and the five-partition replication (§4.7.2) shows that
equalized input *lowers* rank-pooled AUC on 4/5 partitions (0.776 → 0.712;
fold-level paired Δ −0.071, 95% CI [−0.137, −0.011], 7/25 folds; partition-level
same-patient bootstrap Δ −0.064 [−0.154, +0.014], 1/5) and non-obstructive
recall, while raising obstructive recall. Equalization is therefore not
adopted: removing marginal-distribution cues also removes useful contrast
information, and a preserved or changed AUC would not by itself prove
anatomical signal.

---

## 3. Change log

| Date | Change | Files | Reason | Verification |
|---|---|---|---|---|
| 2026-11-24 | On-the-fly augmentation pipeline with train/eval transforms; Gaussian-noise transform; CLI flags for rotation, translation, jitter, noise, flip | `src/cadica/data/transforms.py` (new), `src/cadica/data/dataset.py`, `src/cadica/data/__init__.py`, `src/cadica/cli/train.py`, `tests/test_transforms.py` (new) | D-002, D-004, D-005 | `pytest`: 44 passed after environment setup; transform tests cover shape, range, randomness, noise, and flip opt-in |
| 2026-11-24 | Added this decision and change log | `docs/experiments.md` (new) | Requested project memory | n/a |
| 2026-11-24 | Validation per-fold class support measured: every fold has all three classes; minority support is 1–2 patients | n/a (analysis) | Justify D-006 and D-009 | Recomputed from `data/folds/val_fold_*.csv` |
| 2026-11-24 | `ReduceLROnPlateau` on patient-level macro F1, early stopping with `min_epochs`, best-state tracking, dual last/best evaluation, per-run tags, seed and protocol provenance | `src/cadica/cli/train.py` | D-006, D-008, D-009 | `pytest`: 44 passed; 5-fold smoke run wrote last/best predictions and checkpoints |
| 2026-11-24 | Fold/seed aggregation CLI with mean ± std and per-class recall; `cadica-aggregate` entry point and Make targets | `src/cadica/cli/aggregate.py` (new), `pyproject.toml`, `Makefile`, `tests/test_aggregate.py` (new), `tests/test_train.py` | D-009 | `pytest`: 44 passed; `cadica-aggregate` produced per-fold and mean ± std tables for `--variant last` and `--variant best` |
| 2026-11-24 | Reproducible environment at `~/.venvs/cadica` (Python 3.12 via `uv`) because the old project `.venv` on NTFS is corrupted and the system Python 3.14 has no pip | outside the repo | Unblock running experiments | see §9 |
| 2026-11-24 | Dataset root fallback corrected to the path that exists on this machine (`/run/media/shaunak/...`); `CADICA_DATA_ROOT` still overrides | `src/cadica/config.py` | `learnings.md` known issue 1; otherwise training cannot find metadata or frames | path verified to contain `metadata.xlsx` and `selectedVideos/` |
| 2026-11-24 | Environment verified: CUDA available, full test suite green, 5-fold smoke run end-to-end, aggregation for both variants | outside the repo | Close environment setup | torch 2.15.0+cu132, torchvision 0.29.2+cu132, RTX 4050 detected; `pytest` 44 passed; ruff clean on `src` and `tests` |
| 2026-11-25 | Ran E1 (no augmentation) and E2 (augmentation): 5 folds, 60 epochs, seed 42, `num_workers=4`, early stopping off; aggregated `last` and `best` variants | outputs ignored under `results/` and `checkpoints/` | D-008, D-009 | 10 fold runs completed; 5/5 folds aggregated per condition; numbers in §4.1 |
| 2026-11-25 | Logged diagnosis of the low scores and added decisions D-010 (per-image intensity normalization), D-011 (loss-based imbalance handling), D-012 (ordinal metrics) | `docs/experiments.md` | Explain E1/E2 before changing code | n/a (analysis of existing runs) |
| 2026-11-25 | Implemented D-010/D-011/D-012: `PerImageStandardize`, `--intensity-norm`, `--loss {ce,weighted_ce,focal}`, `--sampler {balanced,none}`, patient-level class weights, `FocalLoss`, QWK and ordinal MAE in aggregation | `src/cadica/data/transforms.py`, `src/cadica/data/__init__.py`, `src/cadica/models/losses.py` (new), `src/cadica/models/__init__.py`, `src/cadica/cli/train.py`, `src/cadica/cli/aggregate.py`, `tests/test_transforms.py`, `tests/test_losses.py` (new), `tests/test_train.py`, `tests/test_aggregate.py` | D-010, D-011, D-012 | `pytest`: 52 passed; ruff clean; one-epoch smoke runs for all three modes |
| 2026-11-25 | Ran E7–E10 (normalization, normalization + augmentation, weighted CE, focal loss): 5 folds, 60 epochs, seed 42, early stopping off | outputs ignored under `results/` and `checkpoints/` | D-010, D-011 | 20 fold runs completed; 4/4 conditions aggregated for `last` and `best`; numbers in §4.3 |
| 2026-11-25 | Adopted E9 as the CLI default recipe: `--intensity-norm standardize`, `--loss weighted_ce`, `--sampler none`, `--augment` off | `src/cadica/cli/train.py`, `docs/experiments.md`, `README.md` | D-013 | defaults asserted by `tests/test_train.py`; baseline recipes remain reproducible via explicit flags |
| 2026-11-25 | Ran the second seed for E1 and E9 (`--seed 137`) | outputs ignored under `results/` and `checkpoints/` | D-009 | 10 fold runs; E9 did not replicate (§4.4) |
| 2026-11-25 | Added patient pooling modes, `video_id` on dataset batches, `--eval-aggregation`, and a `cadica-evaluate` CLI that re-scores saved checkpoints without retraining | `src/cadica/evaluation.py` (new), `src/cadica/data/dataset.py`, `src/cadica/cli/train.py`, `src/cadica/cli/evaluate.py` (new), `pyproject.toml`, `tests/test_evaluation.py` (new), `tests/test_dataset.py` | D-014 | `pytest`: 59 passed; re-scored 4 run tags × 5 folds from existing checkpoints |
| 2026-11-25 | Re-scored all two-seed checkpoints with `video_max` and logged the result: variance down, ordering unchanged | `results/*_vmax_*` (ignored) | D-014 | §4.4; `cadica-aggregate --run-tag <tag>_vmax` |
| 2026-12-13 | Added `--task {3class,binary}` with binary labels, task-aware class weights and metrics | `src/cadica/config.py`, `src/cadica/data/dataset.py`, `src/cadica/cli/train.py` | D-015 | `pytest`: 66 passed |
| 2026-12-13 | Added `--backbone {cnn,resnet18,efficientnet_b0}`, `--no-pretrained`, `--unfreeze-backbone` | `src/cadica/models/backbones.py` (new), `src/cadica/models/__init__.py`, `src/cadica/cli/train.py`, `src/cadica/cli/evaluate.py`, `tests/test_backbones.py` (new) | D-016 | ImageNet weights load; one-epoch smoke runs for all three modes |
| 2026-12-13 | Aggregation reads class names from the prediction table and reports `auc_obstructive`, so binary and three-class runs share one reporter | `src/cadica/cli/aggregate.py` | D-015 | `pytest`: 66 passed; re-aggregated existing runs |
| 2026-12-13 | Ran E15–E17: binary scratch, binary ResNet-18, three-class ResNet-18, five folds each | outputs ignored under `results/` and `checkpoints/` | D-015, D-016 | §4.5 |
| 2026-12-13 | Recorded §4.5: binary task +0.08 balanced accuracy (4/5 folds); pretrained backbone adds nothing and hurts three-class; D-016 marked a negative result | `docs/experiments.md` | D-015, D-016 | `results/*_last_per_fold.csv` |
| 2026-12-13 | Ran E18 (binary, `--seed 137`) and recorded §4.6: replication succeeded, pooled 0.695 ± 0.134, paired +0.171 [0.030, 0.292], 9/10 folds | outputs ignored under `results/` and `checkpoints/` | D-015 | first CI excluding zero in the project |
| 2026-12-13 | Changed the `--task` default to `binary` on the two-seed evidence; three-class stays available via `--task 3class` | `src/cadica/cli/train.py`, `tests/test_train.py`, `README.md` | D-015 | `pytest` asserts the default; pre-2026-12-13 runs remain three-class |
| 2026-12-13 | Added `docs/progress.md`, a chronological reviewer-facing record with the evidence standard, timeline, ruled-out table, limitations, and reproduction commands | `docs/progress.md` (new), `README.md` | — | every experiment E1–E18 and the oversampling analysis are summarised there; future changes get an entry on the day they happen |
| 2026-12-13 | Recorded D-017: oversampling and class-weighted loss are the same mechanism in expectation; kept weighting, noted the untested binary+sampler corner | `docs/experiments.md`, `docs/progress.md` | D-017 | analytic, no new run |
| 2026-12-14 | Corrected the brightness-shortcut note: per-image standardization removes absolute brightness, so the 78.6% threshold shortcut applies only to un-normalized (E1/E2) frames and cannot reach E15–E18 | `docs/experiments.md` §4.2c, `docs/progress.md` Limitations | D-010 | code check: `PerImageStandardize` subtracts the per-channel mean; E18 logs `Intensity normalization: standardize` |
| 2026-12-19 | Added deterministic in-RAM image caching (`--cache-images`, default on; auto-off with augmentation; workers forced to 0 when cached), `--amp`, `--train-csv`/`--val-csv`, `--class-weight-power`; fixed argparse `%` escaping in `--help` | `src/cadica/data/dataset.py`, `src/cadica/cli/train.py`, `tests/test_train.py` | D-018, D-020, D-021 | `pytest`: 73 passed with `CADICA_DATA_ROOT`; ~4× faster no-aug fold runs with unchanged results |
| 2026-12-19 | Quantified brightness/contrast confound: raw vs scale-invariant per-patient statistics, permutation p-values, brightness-overlap subset model AUC, and score correlations | `scripts/brightness_analysis.py` (new), `docs/brightness_analysis.md` (new), `results/brightness_*` (ignored) | D-010 follow-up | 3,042 frames / 42 patients; 2,000 permutations; results in §4.7 |
| 2026-12-19 | Added unbiased operating-point report (stored-decision sens/spec, threshold-free ROC, sensitivity at fixed specificity and vice versa; no validation threshold tuning) | `src/cadica/operating.py` (new), `scripts/operating_points.py` (new), `tests/test_operating.py` (new) | D-019 | `pytest`: 73 passed; tables in §4.9 |
| 2026-12-19 | Generated repeated patient-level splits (seeds 7, 13, 99, 2024); trained splits 7 and 13 (E20/E21) alongside original split 42 (E15); aggregated fold- and partition-level summaries | `scripts/make_repeated_splits.py` (new), `scripts/repeated_cv_analysis.py` (new), `data/folds/repeated/`, `results/*` (ignored) | D-020 | 15 fold-runs; results in §4.8; split files for 99/2024 generated but not trained |
| 2026-12-19 | Added paired comparison, patient inference demo, and report figure scripts; wrote consolidated final report | `scripts/compare_runs.py`, `scripts/predict_patient.py`, `scripts/make_report_figures.py`, `docs/final_report.md`, `docs/figures/` (all new) | Reporting | demo ran on `p16` with E18 checkpoint; 4 figures regenerated from saved results |
| 2026-12-19 | Ran E19 (binary, class-weight power 2.0, seed 42, five folds) as exploratory attempt to raise non-obstructive recall | `results/*` (ignored) | D-021 | balanced accuracy 0.693 ± 0.053 vs 0.680 (Δ +0.013, CI [−0.140, +0.187], 2/5 folds); AUC 0.864 vs 0.854 (Δ +0.010, CI [−0.103, +0.100]); `<=70%` recall 0.533 → 0.667, `>70%` 0.827 → 0.720; not adopted (single-seed, inside noise) |
| 2026-12-20 | Added opt-in `--intensity-norm equalize` (global histogram equalization + z-score), `scripts/preprocessing_probe.py`, and patient-bootstrap CIs for partition-level repeated-CV means | `src/cadica/data/transforms.py`, `src/cadica/data/__init__.py`, `src/cadica/cli/train.py`, `tests/test_transforms.py`, `scripts/preprocessing_probe.py` (new), `scripts/repeated_cv_analysis.py`, `scripts/make_report_figures.py` | D-022 | `pytest`: 74 passed; probe shows equalization removes skew/entropy signals (p > 0.28) but not gradient/Laplacian energy (p ≤ 0.002) |
| 2026-12-20 | Trained remaining repeated partitions split 99 and 2024 (E23, E24) and E22 equalized-input probe; updated repeated-CV analysis to five partitions | `results/*` (ignored), `data/folds/repeated/` (ignored) | D-020, D-022 | results in §4.7–§4.8; 25 fold-runs total for adopted recipe |
| 2026-12-21 | Replicated the equalization probe on splits 7, 13, 99, 2024 (E26–E29); added paired repeated-CV comparison and brightness-overlap analysis scripts; rejected equalization | `scripts/compare_repeated.py` (new), `scripts/overlap_analysis.py` (new), `scripts/make_report_figures.py`, `results/*` (ignored) | D-022 | five-partition AUC 0.776 → 0.712 (fold-level Δ −0.071 [−0.137, −0.011]; partition-level −0.064 [−0.154, +0.014]); overlap AUC 0.678 → 0.613; `pytest`: 74 passed |
| 2026-12-21 | Ran E25 (binary, `--loss ce --sampler balanced`, seed 42) to close the D-017 binary-sampler corner; launched E30 (seed 137) | `results/*` (ignored) | D-017 | fold balanced accuracy 0.760 ± 0.117 vs 0.680; AUC 0.856 vs 0.854; paired bal +0.080 [−0.080, +0.233], 3/5; exploratory |
| 2026-12-21 | Completed E30 (sampler-only, seed 137) and seed-noise reference; launched five-partition sampler replication | `results/*` (ignored), `docs/experiments.md` | D-017 | E30 bal 0.713 vs 0.710 (+0.003 [−0.083, +0.077]); pooled sampler Δ bal +0.045 [−0.034, +0.122], AUC −0.017; E25 gain did not replicate at seed 137 on split 42 |
| 2026-12-21 | Completed five-partition sampler replication at seed 42 (E25, E31–E34); launched seed-137 replication | `results/*` (ignored), `docs/experiments.md` | D-017 | paired OOF balanced acc +0.057 (5/5 partitions), recall `<=70%` +0.157 (5/5), rank AUC +0.028 (2/5); operating-point shift |
| 2026-12-21 | Fixed shared-patient bootstrap in `scripts/compare_repeated.py` and `scripts/repeated_cv_analysis.py`: one patient resample per replicate is scored in every partition/condition (aligned by `patient_id`); added `tests/test_bootstrap_scripts.py` | `scripts/compare_repeated.py`, `scripts/repeated_cv_analysis.py`, `tests/test_bootstrap_scripts.py` (new), `README.md`, `scripts/README.md` | — | `pytest`: 79 passed; widens partition-level CIs (equalization AUC −0.064 [−0.154, +0.014]; sampler seed-42 balanced acc +0.057 [−0.004, +0.128]) |
| 2026-12-21 | Completed seed-137 sampler replication (E35–E38) and matched seed-137 weighted-CE baselines (E39–E42); ran paired five-partition comparisons at both seeds and pooled 10 partition-seed pairs | `results/*` (ignored), `docs/experiments.md`, `docs/final_report.md`, `docs/progress.md` | D-017 | pooled sampler vs weighted CE: balanced acc +0.050 [−0.000, +0.107] (9/10; fold-level +0.055 [+0.025, +0.087], 23/50), rank AUC +0.039 [+0.006, +0.075] (6/10), recall `<=70%` +0.121 [+0.027, +0.232] (9/10); sampler not yet adopted |
| 2026-12-21 | Registered §4.10 pre-specified confirmatory sampler evaluation before training: fresh partition seeds 314, 159, 2718 × fresh training seeds 2025, 2026; both conditions; primary fresh-only paired partition balanced-accuracy CI > 0, ≥4/6 pairs and ≥16/30 fold-runs won, no obstructive-recall CI entirely < 0 | `docs/experiments.md` | D-017 | pre-registration committed before generating splits or training |
| 2026-12-21 | Completed the pre-registered confirmatory sampler evaluation (E43–E54) and analysed fresh 6 pairs plus pooled 16 pairs | `results/*` (ignored), `docs/experiments.md` | D-017 | fresh balanced acc −0.021 [−0.082, +0.048] (4/6; fold 9/30), recall `>70%` −0.113 [−0.179, −0.056] (0/6; fold 1/30) → all adoption criteria failed; pooled 16 balanced acc +0.023 [−0.023, +0.072], recall `>70%` −0.056 [−0.094, −0.024]; sampler rejected, weighted CE remains |

### Pending changes (not implemented yet)

| Planned change | Reason | Status / Depends on |
|---|---|---|
| Ordinal / binary `>70%` task | AUC means the ranking is there; 3-class argmax discards it | **done** (D-015, §4.5–§4.6); threshold tuning on validation rejected (D-019) |
| Pretrained backbone at 224² | from-scratch CNN may be capacity-limited | **done, negative** (D-016, §4.5) |
| Rare-class strategy (`<20%` recall ≤ 0.30 everywhere) | the one class no configuration learned | still open; superseded in priority by binary task |
| Perimeter of the negative result on augmentation | E8 shows scheduler interaction, not augmentation alone | needs `--scheduler none` control |
| Acquisition-confound control (histogram matching / CLAHE / external matched cohort) | scale-invariant structure remains class-correlated (§4.7) | partly done: equalization probe replicated across five partitions and not adopted (§4.7.1–§4.7.2); needs external matched cohort and separate overlap reporting |
| Repeated splits 99 and 2024 | tighten AUC split-variance estimate | **done** (E23, E24; §4.8): five partitions give AUC 0.776 ± 0.065 |
| Binary + sampler balanced | close the D-017 oversampling-vs-weighting corner | **done, then rejected by pre-registered confirmation (E25, E30–E54; §4.9, §4.11)**: original 10 pairs balanced acc +0.050 [−0.000, +0.107] (9/10; fold +0.055 [+0.025, +0.087], 23/50), rank AUC +0.039 [+0.006, +0.075], recall `<=70%` +0.121 [+0.027, +0.232], `>70%` −0.021 [−0.053, +0.004]; fresh 6 pairs balanced acc **−0.021 [−0.082, +0.048]** (4/6; 9/30 folds) and recall `>70%` **−0.113 [−0.179, −0.056]** (0/6; 1/30) → all adoption criteria failed; pooled 16 pairs balanced acc +0.023 [−0.023, +0.072], recall `>70%` −0.056 [−0.094, −0.024]; weighted CE remains |

---

## 4. Experiment registry

Add one row per condition actually run. Never overwrite a row; add a new one.

| ID | Date | Condition | Folds | Seeds | Protocol | Aug | Other | Mean macro F1 | Mean bal. acc. | Notes |
|---|---|---|---:|---:|---|---|---|---|---|---|
| E0 | legacy | baseline CNN | 1 | 1 | 25 epochs, last | off | sampler | — | — | not comparable after protocol change |
| E1 | 2026-11-25 | no augmentation | 5 | 1 (s42) | 60 epochs, last | off | sampler | 0.411 ± 0.187 | 0.424 ± 0.236 | best-epoch variant 0.650 ± 0.241 |
| E2 | 2026-11-25 | augmentation | 5 | 1 (s42) | 60 epochs, last | on | sampler | 0.360 ± 0.066 | 0.456 ± 0.135 | best-epoch variant 0.538 ± 0.060 |
| E3 | | augmentation + ES | 5 | 2 | ES, best ckpt | on | sampler | | | secondary, selection-biased |
| E4 | | class-weighted loss | 5 | 2 | 60 epochs, last | on | no sampler | | | D-007 |
| E5 | | sampler + class weights | 5 | 2 | 60 epochs, last | on | both | | | over-correction check |
| E6 | | horizontal flip | 5 | 2 | 60 epochs, last | on | flip p=0.5 | | | only if D-003 revisited |
| E7 | 2026-11-25 | intensity norm, no aug | 5 | 1 (s42) | 60 epochs, last | off | standardize, sampler | 0.363 ± 0.099 | 0.411 ± 0.157 | best 0.511 ± 0.099; D-010 |
| E8 | 2026-11-25 | intensity norm + aug | 5 | 1 (s42) | 60 epochs, last | on | standardize, sampler | 0.079 ± 0.080 | 0.178 ± 0.180 | degenerate: never fit; D-010 |
| E9 | 2026-11-25 | weighted CE, no sampler | 5 | 1 (s42) | 60 epochs, last | off | standardize, weighted_ce | **0.514 ± 0.119** | **0.553 ± 0.144** | best 0.608 ± 0.196; **adopted, D-013** |
| E10 | 2026-11-25 | focal, no sampler | 5 | 1 (s42) | 60 epochs, last | off | standardize, focal gamma=2 | 0.381 ± 0.092 | 0.456 ± 0.144 | best 0.720 ± 0.160; D-011 |
| E11 | 2026-11-25 | E1 baseline, second seed | 5 | s137 | 60 epochs, last | off | none, CE, sampler | 0.465 ± 0.203 | 0.471 ± 0.261 | D-009 confirmation |
| E12 | 2026-11-25 | E9 recipe, second seed | 5 | s137 | 60 epochs, last | off | standardize, weighted_ce | 0.354 ± 0.100 | 0.387 ± 0.144 | D-009 confirmation; E9 did not replicate |
| E13 | 2026-11-25 | E1 + `video_max` pooling | 5 | s42, s137 | re-score, last | off | D-014 | 0.425 ± 0.078 | 0.476 ± 0.139 | no retraining; variance down |
| E14 | 2026-11-25 | E9 + `video_max` pooling | 5 | s42, s137 | re-score, last | off | D-014 | 0.460 ± 0.138 | 0.524 ± 0.135 | no retraining |
| E15 | 2026-12-13 | binary task, scratch CNN | 5 | 1 (s42) | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.652 ± 0.195 | **0.680 ± 0.183** | AUC 0.854; D-015 |
| E16 | 2026-12-13 | binary task, ResNet-18 (head + layer4 trainable) | 5 | 1 (s42) | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.650 ± 0.086 | 0.677 ± 0.093 | AUC 0.858; backbone ≈ no effect, D-016 |
| E17 | 2026-12-13 | 3-class, ResNet-18 (head + layer4 trainable) | 5 | 1 (s42) | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.407 ± 0.077 | 0.509 ± 0.118 | AUC 0.800; **worse than CNN, D-016 negative** |
| E18 | 2026-12-13 | binary task, scratch CNN, second seed | 5 | s137 | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.683 ± 0.086 | **0.710 ± 0.081** | replicated; pooled n=10 **0.695 ± 0.134**; D-015 adopted |
| E19 | 2026-12-19 | binary task, class-weight power 2.0 | 5 | 1 (s42) | 60 epochs, last | off | standardize, weighted_ce^2, video_max | 0.657 ± 0.104 | 0.693 ± 0.053 | AUC 0.864; Δ bal +0.013 [−0.140, +0.187] 2/5 folds; recall `<=70%` 0.667, `>70%` 0.720; exploratory, not adopted (D-021) |
| E20 | 2026-12-19 | binary task, scratch CNN, repeated split seed 7 | 5 | 1 (s42) | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.647 ± 0.211 | 0.670 ± 0.218 | partition-level bal acc 0.696, AUC 0.776; D-020 |
| E21 | 2026-12-19 | binary task, scratch CNN, repeated split seed 13 | 5 | 1 (s42) | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.595 ± 0.166 | 0.623 ± 0.185 | partition-level bal acc 0.643, AUC 0.670; D-020 |
| E22 | 2026-12-20 | binary task, scratch CNN, equalized input, original split | 5 | 1 (s42) | 60 epochs, last | off | equalize + z-score, weighted_ce, video_max | 0.637 ± 0.196 | 0.663 ± 0.183 | confound-control probe (D-022); partition OOF bal acc 0.643, AUC 0.727; five-partition replication E26–E29 |
| E23 | 2026-12-20 | binary task, scratch CNN, repeated split seed 99 | 5 | 1 (s42) | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.689 ± 0.180 | 0.693 ± 0.179 | partition-level bal acc 0.696, AUC 0.804; D-020 |
| E24 | 2026-12-20 | binary task, scratch CNN, repeated split seed 2024 | 5 | 1 (s42) | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.737 ± 0.075 | 0.730 ± 0.069 | partition-level bal acc 0.732, AUC 0.784; D-020 |
| E25 | 2026-12-21 | binary task, sampler-only imbalance handling | 5 | 1 (s42) | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.730 ± 0.100 | 0.760 ± 0.117 | AUC 0.856 ± 0.162; OOF bal acc 0.750 vs 0.661, OOF AUC 0.844 vs 0.844; paired bal +0.080 [−0.080, +0.233], 3/5; single-partition gain did not replicate on split 42 at seed 137; selection evidence in the five-partition, two-seed sampler test (§4.9), later rejected by confirmatory §4.11; D-017 |
| E26 | 2026-12-21 | binary task, scratch CNN, equalized input, split seed 7 | 5 | 1 (s42) | 60 epochs, last | off | equalize + z-score, weighted_ce, video_max | 0.619 ± 0.119 | 0.637 ± 0.090 | partition OOF bal acc 0.661, AUC 0.778; D-022 |
| E27 | 2026-12-21 | binary task, scratch CNN, equalized input, split seed 13 | 5 | 1 (s42) | 60 epochs, last | off | equalize + z-score, weighted_ce, video_max | 0.558 ± 0.186 | 0.577 ± 0.163 | partition OOF bal acc 0.589, AUC 0.657; D-022 |
| E28 | 2026-12-21 | binary task, scratch CNN, equalized input, split seed 99 | 5 | 1 (s42) | 60 epochs, last | off | equalize + z-score, weighted_ce, video_max | 0.663 ± 0.236 | 0.680 ± 0.213 | partition OOF bal acc 0.679, AUC 0.680; D-022 |
| E29 | 2026-12-21 | binary task, scratch CNN, equalized input, split seed 2024 | 5 | 1 (s42) | 60 epochs, last | off | equalize + z-score, weighted_ce, video_max | 0.744 ± 0.155 | 0.733 ± 0.137 | partition OOF bal acc 0.732, AUC 0.718; D-022 |
| E30 | 2026-12-21 | binary task, sampler-only imbalance handling, second seed | 5 | s137 | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.694 ± 0.069 | 0.713 ± 0.094 | AUC 0.809 ± 0.216; OOF bal acc 0.696 vs 0.696; paired vs E18 bal +0.003 [−0.083, +0.077], 2/5; single-partition E25 gain not seen here; part of five-partition, two-seed sampler test (§4.9, later rejected by §4.11; D-017) |
| E31 | 2026-12-21 | binary task, sampler-only, repeated split seed 7 | 5 | 1 (s42) | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.678 ± 0.265 | 0.687 ± 0.278 | partition OOF bal acc 0.714, AUC 0.816; D-017 |
| E32 | 2026-12-21 | binary task, sampler-only, repeated split seed 13 | 5 | 1 (s42) | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.684 ± 0.144 | 0.717 ± 0.155 | partition OOF bal acc 0.732, AUC 0.806; D-017 |
| E33 | 2026-12-21 | binary task, sampler-only, repeated split seed 99 | 5 | 1 (s42) | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.760 ± 0.172 | 0.777 ± 0.179 | partition OOF bal acc 0.768, AUC 0.765; D-017 |
| E34 | 2026-12-21 | binary task, sampler-only, repeated split seed 2024 | 5 | 1 (s42) | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.739 ± 0.135 | 0.747 ± 0.127 | partition OOF bal acc 0.750, AUC 0.784; D-017 |
| E35 | 2026-12-21 | binary task, sampler-only, second seed, split seed 7 | 5 | s137 | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.771 ± 0.171 | 0.777 ± 0.175 | partition OOF bal acc 0.786, AUC 0.883; D-017 |
| E36 | 2026-12-21 | binary task, sampler-only, second seed, split seed 13 | 5 | s137 | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.692 ± 0.189 | 0.707 ± 0.190 | partition OOF bal acc 0.714, AUC 0.791; D-017 |
| E37 | 2026-12-21 | binary task, sampler-only, second seed, split seed 99 | 5 | s137 | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.713 ± 0.172 | 0.740 ± 0.175 | partition OOF bal acc 0.732, AUC 0.832; D-017 |
| E38 | 2026-12-21 | binary task, sampler-only, second seed, split seed 2024 | 5 | s137 | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.772 ± 0.092 | 0.797 ± 0.090 | partition OOF bal acc 0.786, AUC 0.776; D-017 |
| E39 | 2026-12-21 | binary task, weighted CE, second seed, split seed 7 | 5 | s137 | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.643 ± 0.205 | 0.653 ± 0.196 | AUC 0.714 ± 0.295; partition OOF bal acc 0.679, AUC 0.740; matched seed-137 baseline for E35; D-017 |
| E40 | 2026-12-21 | binary task, weighted CE, second seed, split seed 13 | 5 | s137 | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.593 ± 0.249 | 0.637 ± 0.228 | AUC 0.764 ± 0.349; partition OOF bal acc 0.661, AUC 0.744; matched seed-137 baseline for E36; D-017 |
| E41 | 2026-12-21 | binary task, weighted CE, second seed, split seed 99 | 5 | s137 | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.707 ± 0.218 | 0.723 ± 0.228 | AUC 0.771 ± 0.230; partition OOF bal acc 0.714, AUC 0.765; matched seed-137 baseline for E37; D-017 |
| E42 | 2026-12-21 | binary task, weighted CE, second seed, split seed 2024 | 5 | s137 | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.746 ± 0.123 | 0.747 ± 0.127 | AUC 0.767 ± 0.207; partition OOF bal acc 0.750, AUC 0.742; matched seed-137 baseline for E38; D-017 |
| E43 | 2026-12-21 | confirmatory binary weighted CE, fresh partition 314, training seed 2025 | 5 | s2025 | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.718 ± 0.049 | 0.730 ± 0.069 | OOF bal acc 0.732, AUC 0.857; pre-registered §4.10 |
| E44 | 2026-12-21 | confirmatory binary sampler, fresh partition 314, training seed 2025 | 5 | s2025 | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.748 ± 0.068 | 0.777 ± 0.079 | OOF bal acc 0.768, AUC 0.819; pre-registered §4.10 |
| E45 | 2026-12-21 | confirmatory binary weighted CE, fresh partition 314, training seed 2026 | 5 | s2026 | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.629 ± 0.121 | 0.643 ± 0.091 | OOF bal acc 0.661, AUC 0.791; pre-registered §4.10 |
| E46 | 2026-12-21 | confirmatory binary sampler, fresh partition 314, training seed 2026 | 5 | s2026 | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.698 ± 0.085 | 0.710 ± 0.100 | OOF bal acc 0.714, AUC 0.782; pre-registered §4.10 |
| E47 | 2026-12-21 | confirmatory binary weighted CE, fresh partition 159, training seed 2025 | 5 | s2025 | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.665 ± 0.067 | 0.693 ± 0.084 | OOF bal acc 0.696, AUC 0.791; pre-registered §4.10 |
| E48 | 2026-12-21 | confirmatory binary sampler, fresh partition 159, training seed 2025 | 5 | s2025 | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.737 ± 0.075 | 0.777 ± 0.070 | OOF bal acc 0.768, AUC 0.908; pre-registered §4.10 |
| E49 | 2026-12-21 | confirmatory binary weighted CE, fresh partition 159, training seed 2026 | 5 | s2026 | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.669 ± 0.042 | 0.707 ± 0.072 | OOF bal acc 0.696, AUC 0.797; pre-registered §4.10 |
| E50 | 2026-12-21 | confirmatory binary sampler, fresh partition 159, training seed 2026 | 5 | s2026 | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.673 ± 0.041 | 0.723 ± 0.070 | OOF bal acc 0.714, AUC 0.895; pre-registered §4.10 |
| E51 | 2026-12-21 | confirmatory binary weighted CE, fresh partition 2718, training seed 2025 | 5 | s2025 | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.818 ± 0.210 | 0.830 ± 0.214 | OOF bal acc 0.821, AUC 0.832; pre-registered §4.10 |
| E52 | 2026-12-21 | confirmatory binary sampler, fresh partition 2718, training seed 2025 | 5 | s2025 | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.555 ± 0.158 | 0.613 ± 0.122 | OOF bal acc 0.589, AUC 0.746; sampler regression; pre-registered §4.10 |
| E53 | 2026-12-21 | confirmatory binary weighted CE, fresh partition 2718, training seed 2026 | 5 | s2026 | 60 epochs, last | off | standardize, weighted_ce, video_max | 0.730 ± 0.206 | 0.730 ± 0.199 | OOF bal acc 0.732, AUC 0.768; pre-registered §4.10 |
| E54 | 2026-12-21 | confirmatory binary sampler, fresh partition 2718, training seed 2026 | 5 | s2026 | 60 epochs, last | off | standardize, ce, balanced sampler, video_max | 0.654 ± 0.162 | 0.677 ± 0.172 | OOF bal acc 0.661, AUC 0.742; pre-registered §4.10; §4.11 rejects sampler |

Results must be produced by the aggregation script so the numbers are reproducible.

### E1 vs E2 — seed 42 (2026-11-25)

Five folds, 60 epochs, `WeightedRandomSampler`, `--no-early-stopping`. Command:
`make train-all RUN_TAG=<tag> EPOCHS=60 EXTRA="--no-early-stopping [--no-augment]"`,
then `cadica-aggregate`.

**Headline — last epoch, fixed budget (unbiased):**

| Metric | E1 no aug | E2 aug | Difference |
|---|---:|---:|---:|
| Accuracy | 0.544 ± 0.133 | 0.525 ± 0.068 | −0.019 |
| Balanced accuracy | 0.424 ± 0.236 | 0.456 ± 0.135 | +0.032 |
| Macro F1 | 0.411 ± 0.187 | 0.360 ± 0.066 | −0.051 |

**Secondary — best epoch (selection-biased, do not headline):**

| Metric | E1 no aug | E2 aug |
|---|---:|---:|
| Accuracy | 0.758 ± 0.146 | 0.642 ± 0.091 |
| Balanced accuracy | 0.696 ± 0.223 | 0.644 ± 0.080 |
| Macro F1 | 0.650 ± 0.241 | 0.538 ± 0.060 |

**Per-class recall, last epoch:**

| Class | E1 no aug | E2 aug |
|---|---:|---:|
| `<20%` | 0.30 ± 0.45 | **0.00 ± 0.00** |
| `20-50%` | 0.30 ± 0.45 | 0.80 ± 0.45 |
| `>70%` | 0.67 ± 0.10 | 0.57 ± 0.12 |

Observations:

- **No evidence that augmentation helps.** The headline macro F1 is lower with
  augmentation, while balanced accuracy is slightly higher. With five folds and one seed,
  both differences are inside fold noise.
- **The differences are not trustworthy yet.** Fold-level macro F1 ranges 0.27–0.72 and
  per-class recall std reaches 0.45 because each fold has 1–2 minority patients. D-009
  asks for a second seed before drawing conclusions.
- **Augmentation did not rescue the rarest class.** `<20%` recall fell to 0 in every fold
  at the last epoch, despite balanced sampling.
- **The validation metric is noise-dominated.** Best epochs are scattered between 2 and 20,
  so 60 epochs trains well past the point where the fold metric looked good. A single
  patient flipping changes macro F1 by ~0.33 in folds with one minority patient.
- **Absolute performance is low.** Macro F1 ≈ 0.4 from scratch on 42 patients suggests
  model capacity/pretraining matters more than augmentation strength.

Next actions: run seed 137 for E1 and E2 before accepting or rejecting augmentation; then
compare against a class-weighted or focal loss, and a pretrained backbone.

### 4.2 Diagnosis — why E1/E2 scores are low (2026-11-25)

Evidence gathered from the completed runs, the manifests, and the raw frames. These are
competing explanations, not one proven cause.

**a. Frame labels are weak.** The metadata label is the patient's maximum stenosis across
all vessels, but the training unit is a frame from one video. A `>70%` patient also has
videos of less-diseased vessels, so many of their frames contain no evidence for the
label.

| Quantity | Value |
|---|---:|
| Frames | 3,042 |
| Videos | 382 |
| Patients | 42 |
| Videos per patient (median, range) | 8 (3–16) |
| Frames per patient (median, range) | 64 (17–128) |

Eight evenly spaced frames per video are near-duplicates, so the effective sample is closer
to 382 correlated images from 42 people than to 3,042 independent samples.

**b. The two minority classes are not separable from each other.** Pooled confusion over
all five folds (rows = actual, columns = predicted):

| | E1 no aug | E2 aug |
|---|---|---|
| `<20%` → correct | 2 / 6 | 0 / 6 |
| `20-50%` → correct | 2 / 8 | 6 / 8 |
| `>70%` → correct | 19 / 28 | 16 / 28 |
| `20-50%` predicted as `<20%` | 6 / 8 | 2 / 8 |
| `<20%` predicted as `20-50%` | 3 / 6 | 6 / 6 |

The model behaves as a "severe vs not" detector. The `<20%` vs `20-50%` boundary is where
single-frame visual estimation is also unreliable, and macro F1 penalises that adjacent
error as harshly as a far error.

**c. Global intensity is a shortcut, and augmentation removes it.** Patient-level mean
intensity of the sampled frames:

| Class | Mean intensity | Std |
|---|---:|---:|
| `>70%` | 124.8 | 12.7 |
| `<20%` | 138.5 | 3.8 |
| `20-50%` | 141.8 | 6.4 |

A single brightness threshold reaches **78.6%** on `>70%` vs rest, above the model's 54%
accuracy. Training behaviour differs sharply:

| | E1 no aug | E2 aug |
|---|---:|---:|
| Train loss, epoch 1 → 60 | 1.08 → **0.25** | 1.08 → **0.87** |
| Mean prediction confidence | 0.78 | 0.45–0.50 |

E1 fits the training data and leans on the exposure difference. E2 never fits
(0.87 ≈ barely below `ln 3 = 1.10`), becomes uncertain, and collapses toward `20-50%`.
So E1 vs E2 currently measures "the model uses an exposure shortcut and photometric
augmentation destroys it", not "augmentation helps or hurts".

> **Correction (2026-12-14).** The numbers above describe the **un-normalized** frames used by
> E1/E2 (`--intensity-norm none`). The adopted recipe applies per-image standardization,
> which subtracts each frame's own mean, so absolute brightness is removed before the network
> sees it and the documented threshold shortcut cannot be used by E15–E18. What remains open
> is whether contrast/structure differences that survive standardization still carry class
> information. AUC being unchanged between normalized and un-normalized runs (≈0.85 both) is
> suggestive, not proof, since a shortcut and real signal can both produce a high score.

**d. The epoch budget overshoots the useful range.** Best epochs were 2, 3, 4, 11, 12 (E1)
and 2, 2, 3, 10, 20 (E2). Sixty epochs is far past the point where the fold metric peaked.
E1 fold 1 reached macro F1 1.0 on 9 patients at epoch 11 and fell to 0.72 by epoch 60; that
one fold drives most of the best-epoch mean and its standard deviation.

**e. The balanced sampler over-corrects at convergence.** E1 predicted 12 `<20%` patients
when 6 exist and missed 9 of 28 `>70%` patients. Training makes each class equally likely,
so the implicit prior is 1/3–1/3–1/3 while validation is 6/8/28. This costs accuracy and
majority recall.

**f. The metric is noise-dominated at this sample size.** With 1–2 minority patients per
fold, one patient flipping changes a fold's macro F1 by ~0.11–0.33. A 0.05 difference
between conditions cannot be resolved with five folds and one seed.

Implications: remove the exposure shortcut before judging augmentation; stop relying on
sampling alone for imbalance; shorten the budget or rely on checkpoint selection; add
ordinal metrics; and expect a pretrained backbone to matter more than augmentation tuning.

---

## 4.3 E7–E10 — preprocessing and loss comparison, seed 42 (2026-11-25)

All four conditions: five folds, 60 epochs, `--no-early-stopping`, seed 42, last epoch.
Only one factor differs from the E1/E2 pair in each row.

**Headline — last epoch, fixed budget:**

| Run | Intensity norm | Loss | Sampler | Aug | Accuracy | Bal. acc | Macro F1 | QWK | Ord. MAE |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| E1 | none | CE | balanced | off | 0.544 ± 0.133 | 0.424 ± 0.236 | 0.411 ± 0.187 | 0.418 | 0.575 |
| E2 | none | CE | balanced | on | 0.525 ± 0.068 | 0.456 ± 0.135 | 0.360 ± 0.066 | 0.357 | 0.542 |
| E7 | standardize | CE | balanced | off | 0.619 ± 0.058 | 0.411 ± 0.157 | 0.363 ± 0.099 | 0.406 | 0.428 |
| E8 | standardize | CE | balanced | on | 0.119 ± 0.106 | 0.178 ± 0.180 | 0.079 ± 0.080 | −0.003 | 1.164 |
| **E9** | **standardize** | **weighted CE** | **none** | **off** | **0.714 ± 0.065** | **0.553 ± 0.144** | **0.514 ± 0.119** | 0.377 | **0.381** |
| E10 | standardize | focal γ=2 | none | off | 0.644 ± 0.071 | 0.456 ± 0.144 | 0.381 ± 0.092 | 0.408 | 0.425 |

**Per-class recall, last epoch:**

| Run | `<20%` | `20-50%` | `>70%` |
|---|---:|---:|---:|
| E1 | 0.30 | 0.30 | 0.67 |
| E7 | 0.00 | 0.40 | 0.83 |
| E9 | 0.10 | 0.70 | 0.86 |
| E10 | 0.00 | 0.50 | 0.87 |

Observations:

- **E9 wins the pre-registered headline** on macro F1, balanced accuracy, accuracy, and
  ordinal MAE. Adopted as the default recipe (D-013).
- **Normalization alone (E7) does not help macro F1** (0.363 vs 0.411) but improves accuracy,
  ordinal MAE, and `>70%` recall. It mostly removes the shortcut and re-balances errors.
- **Normalization plus augmentation (E8) is degenerate, not merely worse.** Train loss stalls
  near 0.85 while `ReduceLROnPlateau` cuts the LR to 1e-6 by epoch 40, so the model never
  fits and then cannot recover. The interaction is: augmentation prevents early progress →
  plateau scheduler starves the LR. E8 is evidence about a bad combination, not about
  augmentation in isolation.
- **Weighting beats sampling.** E9 swaps the sampler for class-weighted CE at the same
  augmentation and normalization setting, and gains +0.15 macro F1 and +0.14 balanced
  accuracy over E7. The sampler was over-correcting at convergence (§4.2e).
- **Focal loss (E10) is not better than weighted CE on the fixed budget**, though its
  best-epoch table is the strongest of all runs (0.720 ± 0.160). That table is
  selection-biased (best epochs 6–16 out of 60) and must not be headlined.
- **The rarest class is still unsolved in every configuration** (`<20%` recall ≤ 0.30).
  Six patients is simply too few for this model at this budget.

---

## 4.4 Two-seed confirmation and pooling study (2026-11-25)

The seed-42 win for E9 did **not** replicate. Command pattern:
`cadica-train --fold <k> --epochs 60 --batch-size 16 --num-workers 4 --seed <s>
--run-tag <tag> --no-early-stopping`, then `cadica-aggregate`.

**Last epoch, fixed budget, `patient_mean` (the historical rule):**

| Condition | seed 42 | seed 137 | Pooled (10 fold-runs) | Paired E9 − E1 |
|---|---:|---:|---:|---:|
| E1 no aug | 0.411 ± 0.187 | 0.465 ± 0.203 | **0.438 ± 0.186** | |
| E9 norm + weighted CE | 0.514 ± 0.119 | 0.354 ± 0.100 | **0.434 ± 0.134** | −0.004 ± 0.189 (E9 wins 6/10 folds) |

**Last epoch, fixed budget, `video_max` (D-014):**

| Condition | seed 42 | seed 137 | Pooled (10 fold-runs) | Paired E9 − E1 |
|---|---:|---:|---:|---:|
| E1 no aug | 0.415 ± 0.094 | 0.435 ± 0.068 | **0.425 ± 0.078** | |
| E9 norm + weighted CE | 0.531 ± 0.113 | 0.389 ± 0.132 | **0.460 ± 0.138** | +0.035 ± 0.150 (E9 wins 5/10 folds) |

Conclusions, stated conservatively:

- **No configuration beats the baseline reliably.** The paired difference is ±0.15–0.19
  per fold, larger than any effect measured so far. The seed-42 E9 "win" (+0.10) became
  −0.11 on seed 137.
- **The one stable, large signal is ranking, not classification.** ROC AUC for `>70%` vs
  rest is 0.80–0.84 in **every** run, seed, and pooling rule (E1 and E9 alike, five folds
  each). At threshold 0.5 that already gives 0.78 accuracy and 0.79 balanced accuracy for
  the binary question.
- **The 3-class argmax is throwing that away.** In a patient vector with
  `p(<20%) = 0.40, p(20-50%) = 0.35, p(>70%) = 0.25`, the patient is ranked as clearly
  non-obstructive but is labelled `<20%`, so macro F1 scores the decision boundary rather
  than the ranking quality.
- **Pooling matters more for variance than for the mean.** `video_max` cuts E1's fold
  standard deviation from 0.186 to 0.078 and lifts E9's mean by +0.026, but it does not
  change the ordering of the two conditions.
- **The ceiling is data and label design, not augmentation or loss.** 42 patients, 6 in the
  rarest class, and a patient-level maximum label on frame-level inputs.

Implications: stop tuning augmentation/loss on this cohort. Either change the task to one
the data supports (ordinal or binary `>70%` with threshold selection on the training folds),
or change the model (pretrained backbone), or both. Report AUC and QWK alongside macro F1 so
partial credit for ordinal ranking is visible.

---

## 4.5 Task reframing vs. backbone, seed 42 (2026-12-13)

First experiment after §4.4. Command pattern:
`cadica-train --fold <k> --epochs 60 --batch-size 16 --num-workers 4 --seed 42
--run-tag <tag> --no-early-stopping --task <task> --backbone <backbone>`, then
`cadica-aggregate`. All runs use the adopted recipe (per-image standardization,
`weighted_ce`, no sampler, no augmentation) and `video_max` pooling.

**Last epoch, fixed budget, seed 42, five folds:**

| Run | Task | Backbone | Balanced acc | Macro F1 | AUC `>70%` | QWK |
|---|---|---|---:|---:|---:|---:|
| E15 | binary | scratch CNN | **0.680** [0.53, 0.82] | 0.652 ± 0.195 | 0.854 | 0.331 |
| E16 | binary | ResNet-18 (head+layer4) | **0.677** [0.61, 0.75] | 0.650 ± 0.086 | 0.858 | 0.325 |
| E17 | 3-class | ResNet-18 (head+layer4) | 0.509 [0.41, 0.59] | 0.407 ± 0.077 | 0.800 | 0.303 |
| E9 (reference) | 3-class | scratch CNN | 0.598 [0.52, 0.69] | 0.531 ± 0.113 | 0.849 | 0.449 |
| E1 (reference) | 3-class | scratch CNN | 0.469 [0.33, 0.60] | 0.415 ± 0.094 | 0.877 | 0.351 |

Binary and three-class macro F1 are **not comparable** — two-class macro F1 has a much
higher floor — so the cross-task comparisons below use balanced accuracy (chance 0.5 in both
tasks) and AUC.

**Paired per-fold, same folds and seed:**

| Comparison | Δ balanced acc | 95% CI | Folds won |
|---|---:|---|---:|
| binary CNN − 3-class CNN (E15 − E9) | **+0.082** | [−0.153, +0.238] | 4/5 |
| binary ResNet − 3-class CNN (E16 − E9) | **+0.079** | [−0.063, +0.190] | 4/5 |
| binary CNN − 3-class CNN (E15 − E1) | +0.211 | [−0.020, +0.442] | 4/5 |
| ResNet-18 − scratch CNN, binary (E16 − E15) | −0.003 | [−0.077, +0.083] | 1/5 |
| ResNet-18 − scratch CNN, 3-class (E17 − E9) | **−0.089** | [−0.144, −0.033] | 0/5 |

Findings:

- **The task reframing is the first change that moves the headline metric, and it moves it
  consistently.** Binary balanced accuracy is +0.08 over the best three-class run (E9) and
  +0.21 over the baseline (E1), winning 4 of 5 folds in both comparisons. The direction is
  consistent even though the interval still touches zero at five folds.
- **The pretrained backbone does not help, and hurts three-class.** E16 and E15 are
  identical (−0.003, 1/5 folds), and E17 is significantly *worse* than the scratch CNN
  (−0.089, 0/5 folds). The hypothesis in §4.4 that capacity was the bottleneck is
  **falsified** on this cohort.
- **AUC is flat across every backbone and task.** 0.80–0.88 everywhere: scratch CNN, frozen
  ResNet-18, two-class and three-class heads. The ranking signal is a property of the data
  and the input frames, not of the architecture. Adding capacity reallocates errors; it does
  not add information.
- **The remaining weakness is the non-obstructive group.** Binary recall is 0.53 (`<=70%`)
  vs 0.83 (`>70%`) for E15, and 0.60 vs 0.75 for E16. The model still under-calls the
  combined non-obstructive class; that, not architecture, is the next target.
- **Fold 1 remains the outlier.** E15 scores 0.42 there against 0.75–0.83 elsewhere, so fold
  variance still dominates single-fold reading.

Implications: adopt the binary task as the primary formulation (D-015 stands), drop the
pretrained-backbone direction (D-016 is a negative result), and spend the next runs on the
non-obstructive class rather than on models. A second seed is running as E18 to test whether
the binary gain replicates, because §4.4 is a cautionary example of a +0.10 single-seed win
that reversed.

---

## 4.6 Binary task confirmed on a second seed (2026-12-13)

E18 reran the E15 condition (binary, scratch CNN, five folds, 60 epochs, last epoch,
`video_max`) with `--seed 137`. Same command pattern as §4.5.

| Balanced accuracy | seed 42 | seed 137 | Pooled (n=10) |
|---|---:|---:|---:|
| **Binary, scratch CNN** | 0.680 ± 0.183 | 0.710 ± 0.080 | **0.695 ± 0.134** [0.61, 0.77] |
| 3-class, best recipe (E9) | 0.598 ± 0.114 | 0.451 ± 0.181 | 0.524 ± 0.162 [0.43, 0.62] |
| 3-class, baseline (E1) | 0.469 ± 0.170 | 0.482 ± 0.120 | 0.476 ± 0.139 [0.39, 0.55] |

**Paired by fold and seed (n=10):**

| Comparison | Δ balanced acc | 95% CI | Folds won |
|---|---:|---|---:|
| binary − 3-class E9 | **+0.171** | **[+0.030, +0.292]** | **9/10** |
| binary − 3-class E1 | **+0.219** | **[+0.092, +0.341]** | **9/10** |

This is the first comparison in the project whose confidence interval excludes zero, and the
first effect that survived a second seed. The contrast with §4.4 is the point:

- The binary condition scores 0.680 and 0.710 on the two seeds — **the seeds agree**. E9 went
  0.598 → 0.451 between the same two seeds.
- Binary never drops below 0.42 on any fold and reaches 0.57–0.83 on nine of ten. Three-class
  scores as low as 0.20.
- Obstructive AUC is unchanged (0.844 / 0.854), confirming the framing did not create new
  information — it stopped discarding the information already present.

Residual weakness, unchanged: binary recall is 0.67 (`<=70%`) vs 0.75 (`>70%`) on seed 137 and
0.53 vs 0.83 on seed 42. The non-obstructive side is still under-called and is now the only
substantive error mode.

**Consequently `--task` defaults to `binary`.** Three-class remains available with
`--task 3class` for comparability, and all pre-2026-12-13 results are three-class.

---

## 4.7 Brightness and contrast confound (2026-12-19)

Full analysis: [`brightness_analysis.md`](brightness_analysis.md). Script:
`scripts/brightness_analysis.py` (2,000 permutations, 3,042 frames, patient means).

Per-patient statistics and `>70%` vs `<=70%` AUC:

| Feature | `<=70%` mean | `>70%` mean | AUC | p_perm |
|---|---:|---:|---:|---:|
| Raw mean intensity | 0.5495 | 0.4890 | 0.184 (inverted 0.816) | 0.0010 |
| Raw intensity std | 0.1359 | 0.1066 | 0.217 | 0.0055 |
| Standardized gradient energy | 0.1372 | 0.1131 | 0.212 (inverted 0.788) | 0.0050 |
| Standardized Laplacian energy | 0.1545 | 0.1168 | 0.189 (inverted 0.811) | 0.0010 |
| Standardized skewness | −0.2156 | 0.0355 | 0.811 | 0.0010 |
| Standardized entropy | 3.8854 | 3.8922 | 0.472 | 0.7856 |

Brightness-overlap control (raw mean intensity ≥ 0.5238; 22 patients = 14
non-obstructive + 8 obstructive; model scores are within-fold percentile ranks):

| Run | Rank AUC, all 42 | Rank AUC, overlap subset |
|---|---:|---:|
| E15 (seed 42) | 0.844 | 0.728 |
| E18 (seed 137) | 0.832 | 0.661 |

Model score Spearman correlation with raw mean intensity is −0.617 (E15) and
−0.569 (E18) overall, and −0.47 within obstructive patients for both.

Findings:

- Per-image z-scoring removes affine brightness/contrast exactly, but
  scale-invariant structure (relative edge energy, skewness) remains strongly
  class-correlated.
- The classes barely overlap in raw brightness (all 14 non-obstructive
  patients are above 0.5238; only 8/28 obstructive are in that range), so
  simple reweighting to match intensity means is outside the negative group's
  support.
- Discrimination drops inside the overlap subset (0.844 → 0.728; 0.832 →
  0.661), though with only 8 positives this is a warning rather than a precise
  estimate. Do not claim anatomical generalisation without intensity-matched
  external validation or pre-specified histogram matching.

### 4.7.1 Histogram equalization probe (D-022)

Global histogram equalization is a deterministic monotonic mapping to an
approximately uniform intensity distribution, so it removes marginal-shape
differences (skewness, entropy) on top of the affine differences already
removed by z-scoring. `scripts/preprocessing_probe.py` applies it to every
frame before z-scoring and repeats the per-patient feature analysis
(`results/preprocessing_probe.json`, 2,000 permutations):

| Feature | Baseline z-score AUC (p) | Equalize + z-score AUC (p) |
|---|---:|---:|
| Raw mean intensity | 0.184 (0.0010) | 0.671 (0.0755) |
| Raw intensity std | 0.217 (0.0010) | 0.602 (0.2919) |
| Standardized gradient energy | 0.212 (0.0025) | **0.202 (0.0010)** |
| Standardized Laplacian energy | 0.189 (0.0015) | **0.184 (0.0015)** |
| Standardized skewness | 0.811 (0.0010) | 0.395 (0.2859) |
| Standardized entropy | 0.472 (0.7856) | 0.395 (0.2889) |

- **Equalization removes the marginal-distribution shortcut.** Skewness and
  entropy become class-uninformative (p > 0.28); raw mean/std lose
  significance (p = 0.076 / 0.292), with small residual differences from the
  discrete histogram and background fraction.
- **It does not remove the local edge-energy shortcut.** Relative gradient and
  Laplacian energy stay strongly class-correlated after equalization
  (inverted AUC ≈ 0.80, p ≤ 0.002). Equalization is therefore a stronger
  control than affine standardization but still does not isolate vessel
  anatomy from acquisition sharpness/contrast.
- The model-level probe (E22) is reported in §4.7.2.

### 4.7.2 Equalized-input model probe: five partitions (E22, E26–E29)

E22 (`e22_bin_eq_s42`) reruns the frozen binary recipe on the original split 42
with `--intensity-norm equalize` (global histogram equalization before resize
and z-score); everything else is identical to E15. E26–E29 repeat the same
condition on split seeds 7, 13, 99, and 2024, giving a five-partition paired
comparison with the adopted `standardize` recipe.

Partition-level out-of-fold metrics:

| Partition | Balanced acc (z / eq) | Macro F1 (z / eq) | Rank AUC (z / eq) | Recall `<=70%` (z / eq) | Recall `>70%` (z / eq) |
|---|---:|---:|---:|---:|---:|
| Split 42 (E15 / E22) | 0.661 / 0.643 | 0.666 / 0.650 | 0.844 / 0.727 | 0.500 / 0.429 | 0.821 / 0.857 |
| Split 7 | 0.696 / 0.661 | 0.689 / 0.666 | 0.776 / 0.778 | 0.643 / 0.500 | 0.750 / 0.821 |
| Split 13 | 0.643 / 0.589 | 0.637 / 0.592 | 0.670 / 0.657 | 0.571 / 0.357 | 0.714 / 0.821 |
| Split 99 | 0.696 / 0.679 | 0.700 / 0.687 | 0.804 / 0.680 | 0.571 / 0.500 | 0.821 / 0.857 |
| Split 2024 | 0.732 / 0.732 | 0.744 / 0.744 | 0.784 / 0.718 | 0.571 / 0.571 | 0.893 / 0.893 |
| **Mean ± std** | **0.686 ± 0.035 / 0.661 ± 0.052** | **0.687 ± 0.040 / 0.668 ± 0.055** | **0.776 ± 0.065 / 0.712 ± 0.047** | **0.571 ± 0.051 / 0.471 ± 0.081** | **0.800 ± 0.070 / 0.850 ± 0.030** |

Paired `equalize − standardize` deltas (4,000 same-patient bootstrap replicates:
the same patient resample is scored in every partition and both conditions):

| Metric | Partition-level Δ (95% CI), partitions won | Fold-level Δ (95% CI), folds won |
|---|---:|---:|
| Balanced accuracy | −0.025 [−0.108, +0.053], 0/5 | −0.021 [−0.062, +0.019], 6/25 |
| Macro F1 | −0.020 [−0.101, +0.058], 0/5 | −0.020 [−0.063, +0.024], 6/25 |
| Rank-pooled AUC | −0.064 [−0.154, +0.014], 1/5 | **−0.071 [−0.137, −0.011]**, 7/25 |
| Recall `<=70%` | −0.100 [−0.259, +0.055], 0/5 | −0.093 [−0.187, −0.013], 2/25 |
| Recall `>70%` | **+0.050 [+0.011, +0.104]**, 4/5 | **+0.051 [+0.009, +0.092]**, 9/25 |

Score/feature checks (patient-level out-of-fold rank scores, averaged across
the five partitions):

- Equalized scores no longer track the equalized marginal statistics:
  Spearman +0.05 with equalized raw mean intensity (baseline vs raw mean:
  −0.53) and −0.03 with equalized skewness (baseline vs standardized skewness:
  +0.40).
- They still correlate with the original-image statistics (base raw mean
  −0.43, base skewness +0.32) and with equalized relative edge energy (−0.20;
  baseline vs standardized edge energy −0.36), so equalization removes the
  marginal cue from the input but not all class-correlated structure.
- In the brightness-overlap stratum (22 patients: 14 `<=70%`, 8 `>70%`), AUC
  falls from 0.678 ± 0.060 to 0.613 ± 0.081, approximately the same magnitude as
  the all-patient drop (0.776 → 0.712). Equalization therefore does not
  selectively remove the overlap-specific gap; it lowers ranking broadly.
- Equalized-input discrimination remains above chance (OOF AUC 0.712), so the
  model is not relying only on the removed marginal distribution.

Interpretation: across five paired partitions, equalization lowers rank-pooled
AUC on 4/5 partitions (fold-level paired Δ −0.071, 95% CI [−0.137, −0.011],
7/25 folds; partition-level same-patient bootstrap Δ −0.064 [−0.154, +0.014],
1/5 partitions), lowers non-obstructive recall, and raises obstructive recall
(+0.050 [+0.011, +0.104], 4/5), with balanced accuracy inside noise. The
direction is consistent with the baseline using marginal-distribution/
acquisition cues, but the equalized model also loses useful contrast
information, and the overlap-stratum drop is not selective. Equalization is
**not adopted**; `standardize` remains the default. A preserved or improved AUC
under equalization would have been necessary (but still not sufficient)
evidence for anatomical signal.

---

## 4.8 Repeated patient-level cross-validation (2026-12-21)

Alternative stratified patient-level 5-fold partitions were generated for
split seeds 7, 13, 99, 2024 (`scripts/make_repeated_splits.py`) and all four
were trained (E20–E24) with training seed 42 and the same fixed-budget binary
recipe as E15 (original split 42). That is 25 fold-runs in total.

Partition-level out-of-fold metrics (all 42 patients scored once):

| Partition | Tag | Accuracy | Balanced acc | Macro F1 | Rank AUC | Recall `<=70%` | Recall `>70%` |
|---|---|---:|---:|---:|---:|---:|---:|
| Original split 42 | `e15_bin_cnn_s42` | 0.714 | 0.661 | 0.666 | 0.844 | 0.500 | 0.821 |
| Split 7 | `r7_bin_s42` | 0.714 | 0.696 | 0.689 | 0.776 | 0.643 | 0.750 |
| Split 13 | `r13_bin_s42` | 0.667 | 0.643 | 0.637 | 0.670 | 0.571 | 0.714 |
| Split 99 | `r99_bin_s42` | 0.738 | 0.696 | 0.700 | 0.804 | 0.571 | 0.821 |
| Split 2024 | `r2024_bin_s42` | 0.786 | 0.732 | 0.744 | 0.784 | 0.571 | 0.893 |
| **Mean ± std** | | 0.724 ± 0.043 | **0.686 ± 0.035** | 0.687 ± 0.040 | **0.776 ± 0.065** | 0.571 ± 0.051 | 0.800 ± 0.070 |

Fold-level across 25 fold-runs (mean ± std; bootstrap 95% CI):
accuracy 0.722 ± 0.118 [0.677, 0.768]; balanced accuracy 0.679 ± 0.163
[0.617, 0.740]; macro F1 0.664 ± 0.165 [0.601, 0.726]; AUC 0.779 ± 0.211
[0.694, 0.856]; recall `<=70%` 0.560 ± 0.326; recall `>70%` 0.799 ± 0.123.
A same-patient bootstrap of the partition means (the same resampled patients
are scored in every partition) gives 95% CIs: balanced accuracy [0.550, 0.819],
macro F1 [0.545, 0.809], AUC [0.617, 0.908].

| Tag | Fold balanced acc | Fold macro F1 | Fold AUC |
|---|---:|---:|---:|
| E15 (`e15_bin_cnn_s42`) | 0.680 ± 0.183 | 0.652 ± 0.195 | 0.854 ± 0.186 |
| E20 (`r7_bin_s42`) | 0.670 ± 0.218 | 0.647 ± 0.211 | 0.751 ± 0.279 |
| E21 (`r13_bin_s42`) | 0.623 ± 0.185 | 0.595 ± 0.166 | 0.682 ± 0.282 |
| E23 (`r99_bin_s42`) | 0.693 ± 0.179 | 0.689 ± 0.180 | 0.809 ± 0.197 |
| E24 (`r2024_bin_s42`) | 0.730 ± 0.069 | 0.737 ± 0.075 | 0.797 ± 0.120 |

Findings:

- Partition-level balanced accuracy is stable across splits
  (0.643–0.732), supporting a real above-chance signal. The five-partition
  estimate (0.686 ± 0.035) is slightly higher and more precise than the
  earlier three-partition estimate (0.667 ± 0.027).
- AUC is moderately split-sensitive (0.670–0.844, std 0.065); the original
  partition remains on the optimistic end. Report 0.776 ± 0.065 as the
  repeated-partition AUC, not ~0.85 as a fixed dataset property.
- The non-obstructive recall weakness persists across all partitions
  (0.50–0.64) and is essentially unchanged by adding partitions.

---

## 4.9 Operating points and class weighting (2026-12-19)

`scripts/operating_points.py` reports unbiased operating points without
tuning thresholds on validation (D-019):

| Run | Sens @ stored | Spec @ stored | Bal acc @ stored | Mean per-fold AUC | Pooled rank AUC | Sens at mean per-fold spec ≥ 0.80 |
|---|---:|---:|---:|---:|---:|---:|
| E15 (seed 42) | 0.821 | 0.500 | 0.661 | 0.854 | 0.765 | 0.713 |
| E18 (seed 137) | 0.750 | 0.643 | 0.696 | 0.844 | 0.765 | 0.640 |
| E19 (w², seed 42) | 0.714 | 0.643 | 0.679 | 0.864 | 0.816 | 0.667 |

All numbers are for the stored model decisions; no threshold was selected on
validation folds. Per-fold specificity is coarse (each fold has ~3 negatives),
so summary ROC metrics are reported alongside the pooled table (pooled values
shown for the stored operating point of E19; its per-fold mean balanced
accuracy is 0.693).

**Seed-noise reference (E15 vs E18, same recipe).** Changing only the training
seed moves the partition-level out-of-fold metrics by: balanced accuracy
+0.036 [−0.065, +0.146], macro F1 +0.023 [−0.083, +0.134], rank AUC −0.013
[−0.126, +0.089], `<=70%` recall +0.143 [+0.000, +0.357], `>70%` recall −0.071
[−0.179, +0.000] (patient bootstrap; `scripts/compare_repeated.py`). Every
single-seed difference smaller than this is not evidence of a mechanism — in
particular a single-seed balanced-accuracy or non-obstructive-recall gain.

**E19 — class-weight power 2.0 (exploratory, seed 42):** weights become
`(1/count)^2` (normalised), roughly 2.0 : 0.5 instead of 1.33 : 0.67.

| Metric | E15 (power 1.0) | E19 (power 2.0) | Paired Δ (95% CI) |
|---|---:|---:|---:|
| Balanced accuracy | 0.680 ± 0.183 | 0.693 ± 0.053 | +0.013 [−0.140, +0.187], 2/5 folds |
| Macro F1 | 0.652 ± 0.195 | 0.657 ± 0.104 | — |
| Per-fold AUC | 0.854 ± 0.186 | 0.864 ± 0.128 | +0.010 [−0.103, +0.100], 2/5 folds |
| Recall `<=70%` | 0.533 ± 0.380 | 0.667 ± 0.236 | — |
| Recall `>70%` | 0.827 ± 0.119 | 0.720 ± 0.259 | — |

The weighting moved recall in the intended direction but traded off
obstructive recall (folds 3 and 5 dropped; fold 1 rose 0.42 → 0.75). The
headline metric did not improve significantly and the run is single-seed, so
power 2.0 is **not adopted**; the default remains power 1.0. A second seed and
repeated partitions would be required before any claim.

**E25 — sampler-only binary confirmation (exploratory, seed 42; full five-partition,
two-seed result in §4.9).** D-017 left the binary + `--sampler balanced` corner untested. E25 uses
`--loss ce --sampler balanced` (sampler instead of weighted CE, avoiding double
correction) with the otherwise frozen binary recipe:

| Metric | E15 (weighted CE) | E25 (sampler) | Paired Δ (95% CI), folds won |
|---|---:|---:|---:|
| Balanced accuracy (fold) | 0.680 ± 0.183 | 0.760 ± 0.117 | +0.080 [−0.080, +0.233], 3/5 |
| Macro F1 (fold) | 0.652 ± 0.195 | 0.730 ± 0.100 | +0.079 [−0.100, +0.256], 3/5 |
| AUC (fold) | 0.854 ± 0.186 | 0.856 ± 0.162 | +0.001 [−0.103, +0.071], 3/5 |
| Recall `<=70%` | 0.533 ± 0.380 | 0.733 ± 0.279 | — |
| Recall `>70%` | 0.827 ± 0.119 | 0.787 ± 0.157 | — |
| Partition OOF balanced accuracy | 0.661 | 0.750 | — |
| Partition OOF rank-pooled AUC | 0.844 | 0.844 | — |

The sampler shifts the operating point toward the non-obstructive class and
raises balanced accuracy in this single seed, but the ranking AUC is unchanged
and every paired interval includes zero. This is consistent with D-017's
analytic equivalence: the mechanism changes the prior/operating point, not the
ranking.

**E30 — sampler-only, second seed (seed 137).** Repeating the exact E25
condition with training seed 137 does **not** replicate the balanced-accuracy
gain:

| Metric | E18 (weighted CE, s137) | E30 (sampler, s137) | Paired Δ (95% CI), folds won |
|---|---:|---:|---:|
| Balanced accuracy (fold) | 0.710 ± 0.081 | 0.713 ± 0.094 | +0.003 [−0.083, +0.077], 2/5 |
| Macro F1 (fold) | 0.683 ± 0.086 | 0.694 ± 0.069 | +0.010 [−0.079, +0.089], 2/5 |
| AUC (fold) | 0.844 ± 0.140 | 0.809 ± 0.216 | −0.036 [−0.182, +0.102], 2/5 |
| Recall `<=70%` | 0.667 ± 0.236 | 0.600 ± 0.279 | — |
| Recall `>70%` | 0.753 ± 0.143 | 0.827 ± 0.119 | — |
| Partition OOF balanced accuracy | 0.696 | 0.696 | — |
| Partition OOF rank-pooled AUC | 0.832 | 0.797 | — |

Pooled across both seeds (E15+E18 vs E25+E30; each seed is a separate run on
the same 42 patients, paired patient bootstrap within each seed):

| Metric (mean of 2 seeds) | weighted CE | sampler | Paired Δ (95% CI) |
|---|---:|---:|---:|
| Partition OOF balanced accuracy | 0.679 ± 0.025 | 0.723 ± 0.038 | +0.045 [−0.034, +0.122] |
| Partition OOF macro F1 | 0.677 ± 0.016 | 0.720 ± 0.029 | +0.043 [−0.039, +0.123] |
| Partition OOF rank-pooled AUC | 0.838 ± 0.009 | 0.821 ± 0.033 | −0.017 [−0.115, +0.071] |
| Partition OOF recall `<=70%` | 0.571 ± 0.101 | 0.643 ± 0.101 | +0.071 [−0.053, +0.206] |
| Partition OOF recall `>70%` | 0.786 ± 0.051 | 0.804 ± 0.025 | +0.018 [−0.074, +0.107] |

The seed-42 gain (+0.080 balanced accuracy, +0.20 `<=70%` recall) did not
replicate at seed 137 on the same partition (+0.003 balanced accuracy, OOF
balanced accuracy unchanged at 0.696, AUC lower), and it is the same size as
the seed-noise reference above (E15 vs E18). A single-partition second-seed
check cannot distinguish a real operating-point effect from seed noise, so
the sampler was replicated across the other four patient-level partitions at
seed 42 (below).

**Sampler vs weighted CE across five patient-level partitions at seed 42
(E15/E25 + E20/E31, E21/E32, E23/E33, E24/E34).** Partition-level
out-of-fold metrics (weighted CE / sampler):

| Partition | Balanced acc | Macro F1 | Rank AUC | Recall `<=70%` | Recall `>70%` |
|---|---:|---:|---:|---:|---:|
| Split 42 (E15 / E25) | 0.661 / 0.750 | 0.666 / 0.741 | 0.844 / 0.844 | 0.500 / 0.714 | 0.821 / 0.786 |
| Split 7 (E20 / E31) | 0.696 / 0.714 | 0.689 / 0.697 | 0.776 / 0.816 | 0.643 / 0.714 | 0.750 / 0.714 |
| Split 13 (E21 / E32) | 0.643 / 0.732 | 0.637 / 0.704 | 0.670 / 0.806 | 0.571 / 0.786 | 0.714 / 0.679 |
| Split 99 (E23 / E33) | 0.696 / 0.768 | 0.700 / 0.763 | 0.804 / 0.765 | 0.571 / 0.714 | 0.821 / 0.821 |
| Split 2024 (E24 / E34) | 0.732 / 0.750 | 0.744 / 0.741 | 0.784 / 0.784 | 0.571 / 0.714 | 0.893 / 0.786 |
| **Mean ± std** | **0.686 ± 0.035 / 0.743 ± 0.020** | **0.687 ± 0.040 / 0.729 ± 0.028** | **0.776 ± 0.065 / 0.803 ± 0.030** | **0.571 ± 0.051 / 0.729 ± 0.032** | **0.800 ± 0.070 / 0.757 ± 0.059** |

Paired `sampler − weighted CE` deltas (4,000 same-patient bootstrap replicates;
the same resampled patients are scored in every partition and both conditions):

| Metric | Partition-level Δ (95% CI), partitions won | Fold-level Δ (95% CI), folds won |
|---|---:|---:|
| Accuracy | +0.024 [−0.033, +0.086], 3/5 | +0.023 [−0.027, +0.067], 11/25 |
| Balanced accuracy | +0.057 [−0.004, +0.128], **5/5** | **+0.058 [+0.007, +0.109]**, 11/25 |
| Macro F1 | +0.042 [−0.021, +0.114], 4/5 | **+0.055 [+0.002, +0.109]**, 11/25 |
| Rank-pooled AUC | +0.028 [−0.019, +0.073], 2/5 | +0.032 [−0.005, +0.069], 13/25 |
| Recall `<=70%` | **+0.157 [+0.043, +0.292]**, 5/5 | **+0.160 [+0.073, +0.260]**, 9/25 |
| Recall `>70%` | −0.043 [−0.093, +0.007], 0/5 | −0.044 [−0.111, +0.013], 3/25 |

**Second-seed five-partition replication (E18/E30 + E35–E38).** The same
comparison at training seed 137 (weighted CE / sampler):

| Partition | Balanced acc | Macro F1 | Rank AUC | Recall `<=70%` | Recall `>70%` |
|---|---:|---:|---:|---:|---:|
| Split 42 (E18 / E30) | 0.696 / 0.696 | 0.689 / 0.700 | 0.832 / 0.797 | 0.643 / 0.571 | 0.750 / 0.821 |
| Split 7 (s137 / E35) | 0.679 / 0.786 | 0.679 / 0.786 | 0.740 / 0.883 | 0.571 / 0.714 | 0.786 / 0.857 |
| Split 13 (s137 / E36) | 0.661 / 0.714 | 0.666 / 0.710 | 0.744 / 0.791 | 0.500 / 0.643 | 0.821 / 0.786 |
| Split 99 (s137 / E37) | 0.714 / 0.732 | 0.710 / 0.719 | 0.765 / 0.832 | 0.643 / 0.714 | 0.786 / 0.750 |
| Split 2024 (s137 / E38) | 0.750 / 0.786 | 0.754 / 0.770 | 0.742 / 0.776 | 0.643 / 0.786 | 0.857 / 0.786 |
| **Mean ± std** | **0.700 ± 0.034 / 0.743 ± 0.041** | **0.700 ± 0.035 / 0.737 ± 0.038** | **0.765 ± 0.039 / 0.816 ± 0.043** | **0.600 ± 0.064 / 0.686 ± 0.081** | **0.800 ± 0.041 / 0.800 ± 0.041** |

| Metric (seed 137) | Partition-level Δ (95% CI), partitions won | Fold-level Δ (95% CI), folds won |
|---|---:|---:|
| Accuracy | +0.029 [−0.014, +0.076], 3/5 | **+0.030 [+0.001, +0.058]**, 8/25 |
| Balanced accuracy | +0.043 [−0.002, +0.100], 4/5 | **+0.053 [+0.017, +0.088]**, 12/25 |
| Macro F1 | +0.037 [−0.008, +0.092], 5/5 | **+0.054 [+0.016, +0.092]**, 12/25 |
| Rank-pooled AUC | **+0.051 [+0.007, +0.098]**, 4/5 | +0.048 [−0.006, +0.106], 13/25 |
| Recall `<=70%` | **+0.086 [+0.014, +0.200]**, 4/5 | **+0.100 [+0.020, +0.180]**, 7/25 |
| Recall `>70%` | +0.000 [−0.046, +0.049], 2/5 | +0.005 [−0.039, +0.049], 5/25 |

**Pooled across both seeds (10 partition-seed pairs, 50 fold-runs per
condition):**

| Metric | Weighted CE | Sampler | Partition-level Δ (95% CI), won | Fold-level Δ (95% CI), won |
|---|---:|---:|---:|---:|
| Balanced accuracy | 0.693 ± 0.034 | 0.743 ± 0.031 | **+0.050 [−0.000, +0.107], 9/10** | **+0.055 [+0.025, +0.087]**, 23/50 |
| Macro F1 | 0.693 ± 0.036 | 0.733 ± 0.032 | +0.040 [−0.009, +0.097], 9/10 | **+0.054 [+0.023, +0.088]**, 23/50 |
| Rank-pooled AUC | 0.770 ± 0.051 | 0.809 ± 0.036 | **+0.039 [+0.006, +0.075]**, 6/10 | **+0.040 [+0.008, +0.074]**, 26/50 |
| Recall `<=70%` | 0.586 ± 0.056 | 0.707 ± 0.063 | **+0.121 [+0.027, +0.232]**, 9/10 | **+0.130 [+0.070, +0.193]**, 16/50 |
| Recall `>70%` | 0.800 ± 0.054 | 0.779 ± 0.053 | −0.021 [−0.053, +0.004], 2/10 | −0.019 [−0.060, +0.019], 8/50 |
| Accuracy | 0.729 ± 0.036 | 0.755 ± 0.032 | +0.026 [−0.014, +0.071], 6/10 | +0.027 [−0.003, +0.054], 19/50 |

Diagnostics (seed 42, five partitions): patient-level score ranks correlate
0.83 between weighted CE and sampler (mean Spearman); the median predicted
`>70%` probability is similar (0.985 vs 0.992); in-sample oracle-threshold
balanced accuracy is 0.771 (weighted) vs 0.811 (sampler), diagnostic only and
selection-biased. The gain is therefore concentrated in the **stored operating
point**: non-obstructive recall rises on 9/10 partition-seed pairs with a
small, non-significant obstructive recall drop. Across both seeds rank AUC
also improves modestly (partition-level +0.039, CI excludes zero; 6/10 pairs
and 26/50 folds won), whereas balanced accuracy's partition-level same-patient
bootstrap CI has a lower bound of 0.000 (Δ +0.050 [−0.000, +0.107]; fold-level
CI excludes zero) and only 23/50 fold-runs favor the sampler. Under the
project's evidence rule (paired CI excludes zero and the effect wins on most
folds, replicated at a second seed) the sampler is a replicated, consistent
positive signal but does not clear the bar for an unqualified balanced-accuracy
improvement, so it was **not adopted at this stage**. It was the strongest
candidate produced on the binary task: the under-called non-obstructive class
was recalled better on 9/10 pairs without a detectable obstructive-recall cost,
and ranking AUC was modestly higher. D-017's analytic equivalence holds in
expected gradient but not in finite-sample, batch-normalised training: the
sampler shifts the operating point toward the minority class. A pre-specified
confirmatory evaluation on fresh partitions and training seeds followed
(§4.10), and its fresh result (§4.11) rejected the sampler; weighted CE remains
the default.

### 4.10 Pre-specified confirmatory sampler evaluation (registered 2026-12-21, before training)

**Question.** Does the binary sampler-only recipe (`--loss ce --sampler balanced`)
improve partition-level out-of-fold balanced accuracy over the adopted weighted-CE
recipe on data not used to select it?

**Design (registered before any run).** Use three previously unused patient-level
partition seeds (**314, 159, 2718**) and two previously unused training seeds
(**2025, 2026**), giving 6 fresh partition-seed pairs. Train both conditions on all
five folds at the frozen protocol: binary task, per-image z-score, no augmentation,
60 epochs fixed budget, last epoch, no early stopping, `video_max` aggregation,
batch size 16, Adam lr 1e-3, plateau scheduler, images cached in RAM.

- Baseline: `--task binary --loss weighted_ce --sampler none --seed <2025|2026>`
- Candidate: `--task binary --loss ce --sampler balanced --seed <2025|2026>`

This is 12 five-fold runs (60 fold-runs per condition total across all runs; IDs
E43–E54). Run tags are `r{314,159,2718}_bin_s{2025,2026}` for weighted CE and
`r{314,159,2718}_bin_sampler_s{2025,2026}` for the sampler.

**Primary endpoint.** Mean over the 6 fresh partition-seed pairs of the paired
partition-level (out-of-fold patient) balanced-accuracy difference, sampler minus
weighted CE. The 95% CI uses the corrected same-patient bootstrap: 4,000 replicates
resampling the 42 patients once per replicate and scoring the same resampled
patients in every partition and both conditions (`scripts/compare_repeated.py`).

**Secondary endpoints.** Macro F1, rank-pooled AUC, recall `<=70%`, recall `>70%`,
accuracy, fold-level paired differences, and pair/fold win counts. The original
10 partition-seed pairs and the combined 16-pair pooled estimate will also be
reported for precision, but they are not used to override the fresh-only decision.

**Pre-specified decision rule.** Adopt the balanced sampler as the default binary
recipe only if **all** hold:
1. the fresh-only primary 95% CI has a lower bound strictly greater than 0;
2. sampler wins on more than half of the 6 fresh partition-seed pairs (≥4/6) and on
   more than half of the 30 fresh fold-runs (≥16/30; ties count as non-wins);
3. no safety failure: the fresh paired recall-`>70%` 95% CI does not lie entirely
   below 0.

Otherwise weighted CE remains the default and the confirmatory result is reported
without adoption. This rule is fixed before training; no optional stopping or
threshold tuning.

### 4.11 Confirmatory sampler evaluation result (E43–E54)

The pre-registered design in §4.10 completed on all 60 fold-runs. Fresh partition-level
out-of-fold results:

| Fresh pair (partition / training seed) | Weighted CE bal. acc | Sampler bal. acc | Δ bal. acc | Weighted recall `>70%` | Sampler recall `>70%` |
|---|---:|---:|---:|---:|---:|
| 314 / 2025 | 0.732 | 0.768 | +0.036 | 0.821 | 0.750 |
| 314 / 2026 | 0.661 | 0.714 | +0.054 | 0.893 | 0.786 |
| 159 / 2025 | 0.696 | 0.768 | +0.071 | 0.750 | 0.750 |
| 159 / 2026 | 0.696 | 0.714 | +0.018 | 0.750 | 0.714 |
| 2718 / 2025 | 0.821 | 0.589 | −0.232 | 0.857 | 0.536 |
| 2718 / 2026 | 0.732 | 0.661 | −0.071 | 0.821 | 0.679 |
| **Mean ± std** | **0.723 ± 0.055** | **0.702 ± 0.068** | **−0.021** | **0.816 ± 0.057** | **0.702 ± 0.089** |

Paired fresh-only deltas (same-patient bootstrap, 4,000 replicates):

| Metric | Partition-level Δ (95% CI), pairs won | Fold-level Δ (95% CI), folds won |
|---|---:|---:|
| Accuracy | −0.052 [−0.111, +0.012], 1/6 | **−0.049 [−0.106, −0.001]**, 5/30 |
| Balanced accuracy | −0.021 [−0.082, +0.048], 4/6 | −0.009 [−0.068, +0.046], 9/30 |
| Macro F1 | −0.036 [−0.100, +0.033], 4/6 | −0.028 [−0.088, +0.029], 9/30 |
| Rank-pooled AUC | +0.010 [−0.036, +0.064], 2/6 | +0.016 [−0.038, +0.073], 13/30 |
| Recall `<=70%` | +0.071 [−0.030, +0.200], 4/6 | +0.089 [−0.011, +0.189], 9/30 |
| Recall `>70%` | **−0.113 [−0.179, −0.056]**, 0/6 | **−0.108 [−0.172, −0.050]**, 1/30 |

**Decision: the sampler is not adopted.** All three pre-registered criteria fail:
(1) the primary balanced-accuracy CI lower bound is −0.082, not > 0; (2) although 4/6
pairs favour the sampler, only 9/30 fold-runs do; (3) the obstructive-recall CI
[−0.179, −0.056] lies entirely below zero. The pair-level win count masks a large
regression on partition 2718 (balanced accuracy −0.232, obstructive recall 0.536 vs
0.857 at seed 2025). A post-hoc exclusion of 2718 would leave a small positive
balanced-accuracy difference (+0.045) but the obstructive-recall drop persists
(−0.054; all four remaining pairs non-positive), so the safety failure is not
explained by that partition alone. The exclusion is not used for the decision.

The pre-registered pooled update over the original 10 + fresh 6 = 16 partition-seed
pairs is reported for precision:

| Metric | Pooled 16-pair Δ (95% CI), pairs won | Fold-level Δ (95% CI), folds won |
|---|---:|---:|
| Accuracy | −0.003 [−0.045, +0.040], 7/16 | −0.002 [−0.030, +0.025], 24/80 |
| Balanced accuracy | +0.023 [−0.023, +0.072], 13/16 | **+0.031 [+0.001, +0.060]**, 32/80 |
| Macro F1 | +0.011 [−0.034, +0.062], 13/16 | +0.024 [−0.007, +0.054], 32/80 |
| Rank-pooled AUC | **+0.028 [+0.002, +0.059]**, 8/16 | **+0.031 [+0.002, +0.062]**, 39/80 |
| Recall `<=70%` | **+0.103 [+0.019, +0.194]**, 13/16 | **+0.115 [+0.060, +0.169]**, 25/80 |
| Recall `>70%` | **−0.056 [−0.094, −0.024]**, 2/16 | **−0.053 [−0.090, −0.018]**, 9/80 |

Pooling attenuates the original 10-pair balanced-accuracy estimate from +0.050 to
+0.023 and makes the obstructive-recall cost explicit. The original 10 pairs remain
selection evidence; the fresh 6 are the confirmation test, and they reject the
candidate. Weighted CE remains the adopted recipe.

---

## 5. Planned experiment matrix and run order

Status as of 2026-12-21: §4.5–§4.9 done; binary task adopted, repeated-split
variance estimated from five partitions, brightness confound quantified,
operating points reported, E19 class-weight test run and rejected, the
histogram equalization probe completed at feature level and replicated across
five partitions (§4.7.1–§4.7.2, not adopted), and the binary sampler-only
condition evaluated across five partitions at both seeds (E25, E30–E42;
10 partition-seed pairs: balanced accuracy +0.050 [−0.000, +0.107], rank AUC
+0.039 [+0.006, +0.075], recall `<=70%` +0.121 [+0.027, +0.232]; an
operating-point shift), and the pre-registered confirmatory evaluation on three
fresh partitions × two fresh training seeds (E43–E54) **rejected the sampler**:
fresh balanced accuracy −0.021 [−0.082, +0.048] (4/6 pairs; 9/30 folds) and
recall `>70%` −0.113 [−0.179, −0.056] (0/6 pairs; 1/30 folds). Weighted CE
remains the default; pooled 16 pairs are balanced accuracy +0.023 [−0.023,
+0.072] and recall `>70%` −0.056 [−0.094, −0.024].

1. ~~**Smoke test (fold 1, 1 seed).**~~ done — see §3.
2. ~~**E1 vs E2, all folds, fixed budget** (D-008).~~ done (§4.1): augmentation does not
   help; both differences sit inside fold noise.
3. **E3 secondary.** Same runs with ES enabled, reported separately. Still open; lower
   priority now that the fixed-budget ordering is stable.
4. ~~**One imbalance mechanism at a time** (E4/E5 equivalent).~~ superseded by E7–E10
   (§4.3). Result: weighting beats sampling; normalization + augmentation is degenerate.
5. ~~**Confirm the adopted recipe on a second seed** (D-009): E1 and E9 with `--seed 137`.~~
   done (§4.4): **no replication**; the two conditions are indistinguishable.
6. ~~**Reframe the target.**~~ done (§4.5): binary task lifts balanced accuracy +0.08 over
   the best three-class run and +0.21 over baseline, winning 4/5 folds. Adopted.
7. ~~**Then** move to modeling changes (pretrained backbone).~~ done (§4.5): **negative
   result.** ResNet-18 is identical to the scratch CNN on the binary task and significantly
   worse on three-class. AUC stays 0.80–0.88 regardless of backbone. Stop pursuing capacity.
8. ~~**Confirm the binary task on a second seed.**~~ done (§4.6): replicated, 0.695 ± 0.134
   pooled, paired +0.171 over three-class [0.030, 0.292], 9/10 folds. `--task` now defaults
   to `binary`.
9. ~~**Attack the non-obstructive class.**~~ partly done (§4.9): unbiased operating
   points reported (D-019) and stronger class weighting tested as E19 (D-021). E19 traded
   obstructive recall for non-obstructive recall with no significant balanced-accuracy gain
   and is not adopted. Still open: a training-fold-only decision rule if desired.
10. ~~**Tighten split variance with repeated patient-level partitions.**~~ done (§4.8):
    five partitions give partition-level balanced accuracy 0.686 ± 0.035 and AUC
    0.776 ± 0.065.
11. ~~**Close the brightness question quantitatively.**~~ done (§4.7): scale-invariant
    statistics remain class-correlated; overlap-subset AUC is lower (warning, n=22).
12. ~~**Pre-specify an acquisition-confound control.**~~ done (§4.7.1–§4.7.2):
    global histogram equalization removes marginal-shape signals but not relative edge
    energy; five-partition replication (E22, E26–E29) shows equalized input lowers
    rank-pooled AUC (0.776 → 0.712; fold-level Δ −0.071 [−0.137, −0.011]; partition-level
    −0.064 [−0.154, +0.014], 1/5 partitions) and non-obstructive recall, so it is not
    adopted. Remaining: intensity-matched external validation and reporting the overlap
    stratum separately. Highest value remaining direction.

Cost note: 5 folds × 2 conditions × 60 epochs is 10 runs at roughly 6 min/fold, about
1 hour per seed pair on the RTX 4050.

---

## 6. Guardrails and known biases

- **Selection bias.** Best-epoch or early-stopped numbers are optimistic because the
  validation fold is used for selection. Disclose it; keep a fixed-budget table.
- **Tiny validation sets.** 8–9 patients, 1–2 per minority class. A single patient changes
  macro F1 by ~0.11–0.33 depending on the fold.
- **No held-out test set.** CV validation doubles as model selection. Repeated patient-level
  splits (D-020, §4.8) now quantify split variance; nested CV is still not implemented.
- **Acquisition confound.** Scale-invariant image structure is class-correlated after
  standardization (§4.7); overlap-subset AUC is lower.
- **Split variance.** AUC ranges 0.670–0.844 across five partitions (mean 0.776 ± 0.065);
  quote the repeated-partition estimate, not the best partition.
- **Augmentation variance.** Seeds matter more with augmentation on; do not compare
  single runs.
- **Worker count.** `num_workers` changes the RNG stream. Fix it across compared runs.
- **Metric drift.** If the eval transform, fold manifests, or label map changes, previous
  numbers are void. Record it in §3.

---

## 7. Open decisions

| # | Decision | Options | Recommended | Status |
|---|---|---|---|---|
| 1 | Reporting protocol | fixed budget / early stopping / both | both, fixed budget as headline | **resolved:** both, fixed budget headline (D-008) |
| 2 | Restore best weights before final evaluation | yes / no | yes, and report best and last epoch | **resolved:** yes, report both |
| 3 | Horizontal flip | off / p=0.5 | off until ablated | open |
| 4 | Seeds per condition | 1 / 2 / 3 | 2 first, 3 if differences are borderline | open |

---

## 8. Entry templates

New decision:

```text
### D-0NN — <title>
**Status:** proposed | accepted | rejected | superseded by D-0NN
**Context:** <what forced the decision>
**Decision:** <what we do>
**Alternatives rejected:** <what else we considered>
**Why rejected:** <the actual reason>
**Consequences:** <costs, limitations, follow-up work>
```

New change:

```text
| YYYY-MM-DD | <change> | <files> | <decision IDs> | <how it was verified> |
```

New experiment:

```text
| E<ID> | YYYY-MM-DD | <condition> | <folds> | <seeds> | <protocol> | on/off | <other> | x.xx ± x.xx | x.xx ± x.xx | <notes> |
```

---

## 9. Environment

The raw dataset lives on an NTFS mount. A virtual environment created there is unreliable
(the previous `.venv` ended up with a non-executable `bin/python`). The environment is
therefore kept on the btrfs home partition.

| Item | Value |
|---|---|
| Interpreter | CPython 3.12.16, installed by `uv` |
| Environment | `~/.venvs/cadica` |
| Why not system Python | system Python is 3.14 and has no `pip` |
| Why not the old `.venv` | NTFS mount corrupted `bin/python` |
| Install command | `uv pip install --python ~/.venvs/cadica/bin/python -e ".[dev]"` |
| Verified stack | torch 2.15.0+cu132, torchvision 0.29.2+cu132, CUDA available on RTX 4050 Laptop |
| Verification | `pytest`: 44 passed; `ruff check src tests`: clean; 5-fold smoke run completed |

**Current machine note (2026-12-21):** `~/.venvs/cadica` is not present on this machine;
the working interpreter is the workspace venv `../.venv/bin/python` (CPython 3.14,
torch 2.11.0+cu128, CUDA available on the RTX 4050 Laptop). `CADICA_DATA_ROOT` is still
required. With that environment set, `pytest` reports 79 passed.

Activate and point at the dataset:

```bash
export CADICA_DATA_ROOT="/run/media/shaunakmishra25/DATA/Coronary Research/CADICA a new dataset for coronary artery disease/CADICA/CADICA"
# From ClassificationImplementations/, use ../.venv/bin/python (or activate ../.venv)
```

Run the fixed-budget headline protocol (early stopping off):

```bash
cadica-train --fold 1 --epochs 60 --run-tag e2_aug_s42 --no-early-stopping
```

Run the secondary early-stopping protocol:

```bash
cadica-train --fold 1 --epochs 60 --run-tag e3_aug_es_s42
```

Aggregate a run tag after training all five folds:

```bash
cadica-aggregate --run-tag e2_aug_s42 --variant last
cadica-aggregate --run-tag e3_aug_es_s42 --variant best
```

Collect output provenance. Checkpoints store seed, augmentation settings, scheduler
settings, early-stopping settings, completed epochs, and the best epoch.
