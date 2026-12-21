# CADICA Coronary Artery Disease Severity Classification — Final Report

**Author:** Shaunak Mishra
**Date:** 2026-12-19
**Repository:** `ClassificationImplementations/`
**Companion documents:**
[`progress.md`](progress.md) (chronological narrative),
[`experiments.md`](experiments.md) (decisions, registry, full tables),
[`brightness_analysis.md`](brightness_analysis.md) (confound analysis),
[`dataset.md`](dataset.md), [`pipeline.md`](pipeline.md)

---

## 1. Executive summary

This project asks a narrow, falsifiable question on a very small clinical
cohort: can a convolutional network trained from scratch classify obstructive
coronary artery disease (`>70%` maximum stenosis) from patient-level coronary
angiographic video frames, and does any apparent improvement survive rigorous
controls?

The main findings, in order of evidential strength:

1. **Framing the task as binary (`>70%` vs `<=70%`) is the one change that
   reliably moves the primary metric.** Pooled over two training seeds (10
   fold-runs), balanced accuracy is **0.695 ± 0.134** for the binary scratch
   CNN versus **0.524 ± 0.162** for the best three-class recipe (paired
   difference **+0.171**, 95% CI **[+0.030, +0.292]**, 9/10 folds won) and
   **0.476 ± 0.139** for the original baseline (+0.219, [+0.092, +0.341],
   9/10 folds won). The obstructive-disease AUC, however, is essentially flat
   at **0.80–0.88** across every task, preprocessing, and backbone. The
   binary reformulation stopped discarding a ranking the model already had; it
   did not create new diagnostic information.
2. **Capacity, augmentation, and pretrained backbones do not beat the simple
   baseline.** ResNet-18 (frozen except the last block + head) is
   indistinguishable from the scratch CNN on the binary task (−0.003, 1/5
   folds) and worse on three-class (−0.089, 0/5 folds). Augmentation, focal
   loss, and per-image standardization were inside noise or worse; the
   alternative imbalance mechanisms are covered in point 5. The ceiling on
   this cohort is data and label design, not architecture capacity.
3. **The brightness/exposure confound is only partly neutralised.** Raw mean
   intensity alone separates the obstructive class at patient-level AUC 0.816.
   Per-image z-scoring removes affine brightness and contrast exactly, but
   scale-invariant statistics (relative edge energy AUC 0.788, skewness 0.811)
   remain strongly class-correlated. Inside the narrow intensity-overlap
   region (22 patients, 8 positive), model AUC falls from 0.84 to 0.73 (seed
   42) and 0.66 (seed 137). This is the single biggest threat to any clinical
   interpretation of the ~0.85 AUC. A five-partition histogram-equalization
   probe removes marginal-distribution signals (skewness relevance drops from
   AUC 0.811 to 0.395) but not relative edge-energy class differences; it
   lowers rank-pooled AUC from 0.776 to 0.712 (fold-level paired Δ −0.071,
   95% CI [−0.137, −0.011], 7/25 folds; partition-level same-patient bootstrap
   Δ −0.064, [−0.154, +0.014]) and does not selectively remove the overlap
   gap ([§4.6](#46-histogram-equalization-as-a-confound-control-probe)).
4. **Repeated partition cross-validation confirms the binary result.**
   Across five patient-level partitions (25 fold-runs), partition-level
   out-of-fold balanced accuracy is **0.686 ± 0.035**
   (0.661 / 0.696 / 0.643 / 0.696 / 0.732) and macro F1 **0.687 ± 0.040**.
   Rank-pooled AUC is **0.776 ± 0.065** (range 0.670–0.844), and fold-level
   balanced accuracy is 0.679 ± 0.163. The original partition is still on the
   optimistic end for AUC, but the five-partition estimate is more stable than
   the earlier three-partition estimate.
5. **Targeted attempts to fix the non-obstructive under-call did not produce a
   confirmed improvement.** The unbiased ROC operating table is reported
   without threshold tuning ([§4.5](#45-operating-points-and-the-non-obstructive-class)).
   An exploratory class-weight exponent of 2.0 (E19, seed 42) raised
   `<=70%` recall from 0.533 to 0.667 and reduced `>70%` recall from 0.827 to
   0.720; balanced accuracy was 0.693 ± 0.053 versus 0.680 ± 0.183
   (Δ +0.013, 95% CI [−0.140, +0.187], 2/5 folds won) and AUC 0.864 versus
   0.854 (Δ +0.010, CI [−0.103, +0.100]). The effect is inside noise and
   single-seed, so it is reported as exploratory and not adopted. A
   sampler-only variant (E25, E30–E42; `--loss ce --sampler balanced`) looked
   like the strongest candidate on the binary task across 10 partition-seed
   pairs: balanced accuracy +0.050 [−0.000, +0.107] (9/10 pairs; fold-level
   +0.055 [+0.025, +0.087]) and recall `<=70%` +0.121 [+0.027, +0.232]
   (9/10), with a small rank-AUC gain (+0.039 [+0.006, +0.075]). A
   pre-registered confirmatory evaluation on three fresh partitions × two
   fresh training seeds (E43–E54) **rejected it**: balanced accuracy −0.021
   [−0.082, +0.048] (4/6 pairs; 9/30 fold-runs) and recall `>70%` −0.113
   [−0.179, −0.056] (0/6 pairs; 1/30 fold-runs). All three adoption criteria
   failed, so weighted CE remains the default. Pooling all 16 partition-seed
   pairs gives balanced accuracy +0.023 [−0.023, +0.072] and recall `>70%`
   −0.056 [−0.094, −0.024], confirming that the apparent gain was largely an
   operating-point shift with an obstructive-recall cost.

The honest bottom line is **weak-but-valid / moderate**: a small-data,
single-centre, patient-level benchmark with a reproducible binary
classification result, a clear falsification of several intuitive modelling
improvements, and a documented acquisition confound that prevents over-claiming
anatomical generalisation.

---

## 2. Data and task definition

### 2.1 Cohort

The CADICA dataset is a single-centre coronary angiography collection:

| Quantity | Value |
|---|---:|
| Patients | 42 |
| Angiographic videos | 382 |
| Sampled frames (≤8 evenly spaced per video) | 3,042 |
| Frames per patient (median, range) | 64 (17–128) |
| Videos per patient (median, range) | 8 (3–16) |
| Severity groups patients | `<20%`: 6, `20-50%`: 8, `>70%`: 28 |
| Frames per group | 384, 448, 2,210 |

The raw frames are 512×512 PNGs on disk, converted to RGB and resized to
224×224 by the deterministic evaluation transform. No patient appears in both
training and validation within a fold; stratified 5-fold partitions at the
patient level are used throughout.

### 2.2 Why the primary task is binary

Three-class macro F1 is dominated by the 6-patient `<20%` class and the
hard `<20%` vs `20-50%` boundary. The validation folds each contain only 1–2
patients from each minority class, so one patient flip changes fold macro F1
by 0.11–0.33. Across every three-class configuration, the ranking metric
(AUC for `>70%` vs rest) remained 0.80–0.88 while three-class balanced
accuracy stayed near 0.45–0.60. Reframing as `<=70%` vs `>70%` matches the
clinically actionable obstructive-disease decision and stops the argmax rule
from throwing away the available ranking. Three-class remains available via
`--task 3class` for comparability.

### 2.3 Measurement protocol

- **Headline protocol (frozen):** fixed 60 epochs, no early stopping, last
  epoch is the headline. Best-epoch tables are secondary and selection-biased.
- **Metrics:** patient-level accuracy, balanced accuracy, macro F1, quadratic
  weighted kappa, ordinal MAE, per-class recall, and obstructive-disease AUC.
- **Pooling:** `video_max` — mean frame probability per video, then elementwise
  maximum across videos — matching the patient-level maximum-stenosis label.
- **Reported uncertainty:** mean ± standard deviation across folds; paired
  bootstrap 95% CIs across fold-runs when comparing conditions.
- **Evidence standard for an improvement:** fixed-budget, mean ± std across
  folds, replicated on a second seed, and paired CI excluding zero.

---

## 3. Model and training

All headline runs use the adopted recipe (D-013):

| Component | Setting |
|---|---|
| Model | 4-block VGG-style CNN from scratch (32→64→128→256, global average pool) |
| Input | 224×224 RGB, per-image z-score standardization |
| Loss | Class-weighted cross-entropy (inverse patient frequency, mean-normalised) |
| Sampler | None (weights instead of oversampling) |
| Augmentation | Off (negative result on this cohort) |
| Optimizer | Adam, lr 1e-3, batch 16 |
| Scheduler | `ReduceLROnPlateau`, mode=max on patient-level macro F1 |
| Budget | 60 epochs, last epoch headline |
| Pooling | `video_max` at patient level |
| Hardware | NVIDIA RTX 4050 Laptop, 6 GB VRAM |

The backbone comparison adds ResNet-18 (ImageNet weights, head + `layer4`
trainable) and EfficientNet-B0 options (`--backbone`). Training/runs record
full provenance (seed, fold, manifests, preprocessing, loss, weights,
augmentation, backbone) in checkpoints.

---

## 4. Experiments and results

### 4.1 Task reframing is the only replicated improvement

Seed-42 fixed-budget results (5 folds each, last epoch):

| Run | Task | Balanced acc | Macro F1 | AUC `>70%` |
|---|---|---:|---:|---:|
| E1 | 3-class, baseline | 0.424 ± 0.236 | 0.411 ± 0.187 | 0.877 |
| E9 | 3-class, standardized + weighted CE | 0.553 ± 0.144 | 0.514 ± 0.119 | 0.849 |
| E15 | **binary**, scratch CNN | **0.680 ± 0.183** | 0.652 ± 0.195 | 0.854 |
| E16 | binary, ResNet-18 | 0.677 ± 0.093 | 0.650 ± 0.086 | 0.858 |
| E17 | 3-class, ResNet-18 | 0.509 ± 0.118 | 0.407 ± 0.077 | 0.800 |

Two-seed pooled binary vs three-class comparison (paired by fold and seed,
n = 10 fold-runs):

| Comparison | Δ balanced accuracy | 95% CI | Folds won |
|---|---:|---|---:|
| Binary scratch CNN − 3-class E9 | **+0.171** | **[+0.030, +0.292]** | **9 / 10** |
| Binary scratch CNN − 3-class E1 | **+0.219** | **[+0.092, +0.341]** | **9 / 10** |

Binary balanced accuracy is 0.680 ± 0.183 (seed 42) and 0.710 ± 0.081
(seed 137), pooled **0.695 ± 0.134**. Obstructive AUC is 0.854 / 0.844 per fold
mean (0.849 pooled mean), confirming that ranking quality was always present.
Per-class binary recall is the remaining weakness: `<=70%` recall is 0.533
(seed 42) / 0.667 (seed 137) versus `>70%` recall 0.827 / 0.753.

### 4.2 What was ruled out

| Approach | Result | Evidence |
|---|---|---|
| Augmentation | No gain; normalization + augmentation degenerate | E2, E8 |
| Oversampling / balanced sampler | 3-class: raised rare-class recall, lowered macro F1. Binary: a 10-pair candidate (+0.050 balanced accuracy) failed pre-registered fresh confirmation (balanced accuracy −0.021, obstructive recall −0.113) and is rejected | E1 vs E9; E25, E30–E54; D-017 |
| Focal loss | Worse on fixed budget | E10 |
| Per-image standardization alone | No reliable effect after 2 seeds | E9 vs E1; D-013 |
| Pretrained ResNet-18 | No gain on binary; **worse** on 3-class | E16/E17; D-016 |
| Bigger capacity / backbones | AUC flat 0.80–0.88 everywhere | every run |
| Early stopping / best-epoch selection | Inflates scores (selection bias) | D-008 |

### 4.3 Repeated patient-level cross-validation

Four independent stratified patient-level 5-fold partitions were generated with
split seeds 7, 13, 99, and 2024 (`scripts/make_repeated_splits.py`) and run with
the same fixed-budget binary recipe and training seed 42, alongside the original
seed-42 partition (E15).

Partition-level out-of-fold metrics (each patient scored once by a model that
never saw that patient):

| Partition | Run tag | Accuracy | Balanced acc | Macro F1 | Rank-pooled AUC | Recall `<=70%` | Recall `>70%` |
|---|---|---:|---:|---:|---:|---:|---:|
| Original (split 42) | `e15_bin_cnn_s42` | 0.714 | 0.661 | 0.666 | 0.844 | 0.500 | 0.821 |
| Split 7 | `r7_bin_s42` | 0.714 | 0.696 | 0.689 | 0.776 | 0.643 | 0.750 |
| Split 13 | `r13_bin_s42` | 0.667 | 0.643 | 0.637 | 0.670 | 0.571 | 0.714 |
| Split 99 | `r99_bin_s42` | 0.738 | 0.696 | 0.700 | 0.804 | 0.571 | 0.821 |
| Split 2024 | `r2024_bin_s42` | 0.786 | 0.732 | 0.744 | 0.784 | 0.571 | 0.893 |
| **Mean ± std** | | **0.724 ± 0.043** | **0.686 ± 0.035** | **0.687 ± 0.040** | **0.776 ± 0.065** | **0.571 ± 0.051** | **0.800 ± 0.070** |

Across all 25 fold-runs, fold-level metrics are: accuracy 0.722 ± 0.118,
balanced accuracy 0.679 ± 0.163 (bootstrap 95% CI [0.617, 0.740]),
macro F1 0.664 ± 0.165 [0.601, 0.726], AUC 0.779 ± 0.211 [0.694, 0.856],
recall `<=70%` 0.560 ± 0.326, recall `>70%` 0.799 ± 0.123. A same-patient
bootstrap of the partition means (the same resampled patients scored in every
partition) gives 95% CIs: balanced accuracy [0.550, 0.819], macro F1
[0.545, 0.809], AUC [0.617, 0.908].

Interpretation:

- **Balanced accuracy replicates across partitions** (0.643–0.732), which
  supports the binary result being above chance rather than a single lucky
  split. The five-partition estimate (0.686 ± 0.035) is slightly higher and
  more precise than the earlier three-partition estimate.
- **AUC is moderately split-sensitive.** The original split's 0.844 remains the
  highest, split 13 gives 0.670, and the five-partition mean is 0.776 ± 0.065.
  With only 42 patients (14 non-obstructive) and 8–9 validation patients per
  fold, the ranking metric still varies enough that ~0.85 should not be quoted
  as a fixed dataset property.
- **The non-obstructive error mode persists** in every partition (recall
  0.50–0.64), and the fold-level std for `<=70%` recall (0.326) shows how few
  negative patients each fold contains.

### 4.4 Brightness and contrast confound

Full analysis is in [`brightness_analysis.md`](brightness_analysis.md). Key
numbers from 3,042 frames / 42 patients:

| Statistic | `<=70%` mean | `>70%` mean | Patient-level AUC | p (permutation) |
|---|---:|---:|---:|---:|
| Raw mean intensity | 0.5495 | 0.4890 | 0.184 (inverted 0.816) | 0.0010 |
| Raw intensity std | 0.1359 | 0.1066 | 0.217 | 0.0055 |
| Standardized gradient energy | 0.1372 | 0.1131 | 0.212 | 0.0050 |
| Standardized skewness | −0.2156 | 0.0355 | 0.811 | 0.0010 |
| Standardized entropy | 3.8854 | 3.8922 | 0.472 | 0.7856 |

- Per-image z-scoring removes absolute intensity and contrast from the network
  input, but **relative edge energy and intensity-distribution shape still
  differ by class**.
- In the brightness-overlap region (raw mean intensity ≥ 0.5238; 22 patients,
  14 non-obstructive and 8 obstructive), E15's AUC drops from 0.844 to 0.728
  and E18's from 0.832 to 0.661. The subset is small, so this is a warning
  sign rather than a precise estimate.
- Model scores correlate with raw mean intensity overall (−0.62 / −0.57
  Spearman for E15/E18) and within obstructive patients (−0.47 for both),
  meaning the confound is not fully removed by the current preprocessing.

### 4.5 Operating points and the non-obstructive class

`scripts/operating_points.py` reports, without tuning on validation, the
stored-decision sensitivity/specificity and the threshold-free ROC curve. For
the binary runs (42 patients pooled):

| Run | E15 (seed 42) | E18 (seed 137) | E19 (w², seed 42) |
|---|---:|---:|---:|
| Sensitivity at stored operating point (pooled) | 0.821 | 0.750 | 0.714 |
| Specificity at stored operating point (pooled) | 0.500 | 0.643 | 0.643 |
| Balanced accuracy at operating point (pooled) | 0.661 | 0.696 | 0.679 |
| Mean per-fold AUC | 0.854 | 0.844 | 0.864 |
| Pooled out-of-fold rank AUC | 0.765 | 0.765 | 0.816 |
| Sensitivity at mean per-fold specificity ≥ 0.80 | 0.713 | 0.640 | 0.667 |

No validation-fold threshold tuning was performed; the per-fold negative count
is only ~3, so any operating point chosen on these folds would be unstable.
The `<=70%` side is under-called in the adopted recipe (E15/E18).

**Exploratory class-weight test (E19, D-021).** Scaling class weights as
`(1 / patient_count)^2` (weights ≈ 2.0 : 0.5 instead of 1.33 : 0.67) was
intended to raise non-obstructive recall. Fixed-budget, seed 42, five folds:

| Metric | E15 (power 1.0) | E19 (power 2.0) | Δ (95% CI) |
|---|---:|---:|---:|
| Balanced accuracy | 0.680 ± 0.183 | 0.693 ± 0.053 | +0.013 [−0.140, +0.187], 2/5 folds |
| Macro F1 | 0.652 ± 0.195 | 0.657 ± 0.104 | — |
| Per-fold AUC | 0.854 ± 0.186 | 0.864 ± 0.128 | +0.010 [−0.103, +0.100], 2/5 folds |
| Recall `<=70%` | 0.533 ± 0.380 | 0.667 ± 0.236 | — |
| Recall `>70%` | 0.827 ± 0.119 | 0.720 ± 0.259 | — |

Directionally it traded obstructive recall for non-obstructive recall (fold 1
rose 0.42 → 0.75, but folds 3 and 5 fell), with no clear mean gain and only 2/5
folds won. The single-seed result is not replicated; power 2.0 remains
exploratory and the default stays at power 1.0. If pursued, it needs a second
seed and repeated partitions before any claim.

**Sampler-only test (E25, E30–E42; D-017).** The alternative imbalance
mechanism — equal weighting with a balanced patient sampler
(`--loss ce --sampler balanced`) — was evaluated on the same frozen recipe
across five patient-level partitions at both training seeds. Partition-level
out-of-fold results:

| Condition | Balanced acc | Macro F1 | Rank AUC | Recall `<=70%` | Recall `>70%` |
|---|---:|---:|---:|---:|---:|
| Weighted CE, seed 42 (E15, E20, E21, E23, E24) | 0.686 ± 0.035 | 0.687 ± 0.040 | 0.776 ± 0.065 | 0.571 ± 0.051 | 0.800 ± 0.070 |
| Sampler, seed 42 (E25, E31–E34) | 0.743 ± 0.020 | 0.729 ± 0.028 | 0.803 ± 0.030 | 0.729 ± 0.032 | 0.757 ± 0.059 |
| Weighted CE, seed 137 (E18, E39–E42) | 0.700 ± 0.034 | 0.700 ± 0.035 | 0.765 ± 0.039 | 0.600 ± 0.064 | 0.800 ± 0.041 |
| Sampler, seed 137 (E30, E35–E38) | 0.743 ± 0.041 | 0.737 ± 0.038 | 0.816 ± 0.043 | 0.686 ± 0.081 | 0.800 ± 0.041 |

Paired `sampler − weighted CE` deltas (same-patient bootstrap, 4,000
replicates; partition-level / fold-level):

| Metric | Seed 42 | Seed 137 | Pooled 10 partition-seed pairs |
|---|---|---|---|
| Balanced accuracy | +0.057 [−0.004, +0.128], 5/5; fold +0.058 [+0.007, +0.109] | +0.043 [−0.002, +0.100], 4/5; fold +0.053 [+0.017, +0.088] | **+0.050 [−0.000, +0.107]**, 9/10; fold **+0.055 [+0.025, +0.087]**, 23/50 |
| Macro F1 | +0.042 [−0.021, +0.114], 4/5; fold +0.055 [+0.002, +0.109] | +0.037 [−0.008, +0.092], 5/5; fold +0.054 [+0.016, +0.092] | +0.040 [−0.009, +0.097], 9/10; fold **+0.054 [+0.023, +0.088]**, 23/50 |
| Rank-pooled AUC | +0.028 [−0.019, +0.073], 2/5; fold +0.032 [−0.005, +0.069] | **+0.051 [+0.007, +0.098]**, 4/5; fold +0.048 [−0.006, +0.106] | **+0.039 [+0.006, +0.075]**, 6/10; fold **+0.040 [+0.008, +0.074]**, 26/50 |
| Recall `<=70%` | **+0.157 [+0.043, +0.292]**, 5/5; fold +0.160 [+0.073, +0.260] | **+0.086 [+0.014, +0.200]**, 4/5; fold +0.100 [+0.020, +0.180] | **+0.121 [+0.027, +0.232]**, 9/10; fold **+0.130 [+0.070, +0.193]**, 16/50 |
| Recall `>70%` | −0.043 [−0.093, +0.007], 0/5; fold −0.044 [−0.111, +0.013] | 0.000 [−0.046, +0.049], 2/5; fold +0.005 [−0.039, +0.049] | −0.021 [−0.053, +0.004], 2/10; fold −0.019 [−0.060, +0.019], 8/50 |

The sampler shifts the operating point toward the under-called non-obstructive
class consistently across the ten partition-seed pairs, whereas single-partition
comparisons are noisy in either direction (E25 at seed 42: fold balanced
accuracy +0.080 [−0.080, +0.233]; E30 at seed 137: +0.003 [−0.083, +0.077]).
Patient-level score ranks correlate 0.83 (mean Spearman, seed 42) between
conditions, so the ranking is largely preserved even though rank-pooled AUC
also improves modestly; much of the gain is a shift in the stored operating
point rather than new information. Under D-017's analytic equivalence no
difference is expected in expectation, but finite-sample, batch-normalised
training is not equivalent and the sampler indeed shifts the class ratio
draw-to-draw. Single-seed differences of this size are within seed noise (same
recipe, E15 vs E18: balanced accuracy +0.036 [−0.065, +0.146], `<=70%` recall
+0.143 [0.000, +0.357]). The 10-pair evidence made the sampler a candidate, but
the partition-level balanced-accuracy CI still had a lower bound of 0.000 and
only 23/50 fold-runs favoured it, so it was not adopted pending confirmation.

**Pre-registered confirmatory result (E43–E54).** The fresh test registered in
[`experiments.md` §4.10](experiments.md#410-pre-specified-confirmatory-sampler-evaluation-registered-2026-12-21-before-training)
used three previously unused patient-level partition seeds (314, 159, 2718) and
two previously unused training seeds (2025, 2026). Partition-level
out-of-fold results:

| Fresh pair | Weighted CE bal. acc | Sampler bal. acc | Δ bal. acc | Weighted recall `>70%` | Sampler recall `>70%` |
|---|---:|---:|---:|---:|---:|
| 314 / 2025 | 0.732 | 0.768 | +0.036 | 0.821 | 0.750 |
| 314 / 2026 | 0.661 | 0.714 | +0.054 | 0.893 | 0.786 |
| 159 / 2025 | 0.696 | 0.768 | +0.071 | 0.750 | 0.750 |
| 159 / 2026 | 0.696 | 0.714 | +0.018 | 0.750 | 0.714 |
| 2718 / 2025 | 0.821 | 0.589 | −0.232 | 0.857 | 0.536 |
| 2718 / 2026 | 0.732 | 0.661 | −0.071 | 0.821 | 0.679 |
| **Mean ± std** | **0.723 ± 0.055** | **0.702 ± 0.068** | **−0.021** | **0.816 ± 0.057** | **0.702 ± 0.089** |

Paired fresh-only deltas: balanced accuracy −0.021 [−0.082, +0.048] (4/6 pairs;
fold-level 9/30) and recall `>70%` −0.113 [−0.179, −0.056] (0/6 pairs; 1/30).
All three pre-registered criteria failed: the primary CI lower bound is not
above zero, fold-run wins are far below 16/30, and the obstructive-recall CI is
entirely below zero. Partition 2718 accounts for most of the balanced-accuracy
loss (−0.232 at seed 2025), but even excluding it the remaining pairs still
lose obstructive recall (−0.054), so the safety failure is not explained by one
partition. The exclusion is post hoc and is not used for the decision.
**Weighted CE remains the adopted recipe.** Pooling the original 10 and fresh
6 pairs (16 partition-seed pairs) attenuates the apparent balanced-accuracy
gain to +0.023 [−0.023, +0.072] and makes the obstructive-recall cost explicit
(−0.056 [−0.094, −0.024], 2/16); the original 10 pairs are selection evidence,
and the fresh 6 are the confirmation test that rejects the candidate.

### 4.6 Histogram equalization as a confound-control probe

Global histogram equalization maps each frame to an approximately uniform
intensity distribution, removing marginal-distribution shape differences
(skewness, entropy) on top of the affine differences already removed by
z-scoring. It is parameter-free and applied to each frame independently.

**Feature-level probe** (`scripts/preprocessing_probe.py`, 3,042 frames / 42
patients, 2,000 permutations):

| Feature | Baseline z-score AUC (p) | Equalize + z-score AUC (p) |
|---|---:|---:|
| Raw mean intensity | 0.184 (0.0010) | 0.671 (0.0755) |
| Raw intensity std | 0.217 (0.0010) | 0.602 (0.2919) |
| Standardized gradient energy | 0.212 (0.0025) | **0.202 (0.0010)** |
| Standardized Laplacian energy | 0.189 (0.0015) | **0.184 (0.0015)** |
| Standardized skewness | 0.811 (0.0010) | 0.395 (0.2859) |
| Standardized entropy | 0.472 (0.7856) | 0.395 (0.2889) |

Equalization removes the marginal-shape signals (skewness/entropy become
class-uninformative; raw mean/std lose significance), but relative edge energy
remains strongly class-correlated (inverted AUC ≈ 0.80, p ≤ 0.002).

**Model-level probe (E22, E26–E29).** Five paired patient-level partitions
rerun the frozen binary recipe with `--intensity-norm equalize`:

| Metric (partition OOF) | z-score | equalize | Paired Δ (95% CI), partitions won |
|---|---:|---:|---:|
| Balanced accuracy | 0.686 ± 0.035 | 0.661 ± 0.052 | −0.025 [−0.109, +0.053], 0/5 |
| Macro F1 | 0.687 ± 0.040 | 0.668 ± 0.055 | −0.020 [−0.101, +0.058], 0/5 |
| Rank-pooled AUC | 0.776 ± 0.065 | 0.712 ± 0.047 | −0.064 [−0.154, +0.014], 1/5 |
| Recall `<=70%` | 0.571 ± 0.051 | 0.471 ± 0.081 | −0.100 [−0.259, +0.055], 0/5 |
| Recall `>70%` | 0.800 ± 0.070 | 0.850 ± 0.030 | **+0.050 [+0.011, +0.104]**, 4/5 |

These partition-level CIs use the corrected same-patient bootstrap (the same
resampled patients are scored in every partition and both conditions). The
fold-level paired AUC difference is −0.071 [−0.137, −0.011] (7/25 folds), the
one AUC interval that excludes zero; fold-level recall `<=70%` is −0.093
[−0.187, −0.013] and `>70%` is +0.051 [+0.009, +0.092].
Equalized scores no longer track the equalized marginal statistics (Spearman
+0.05 with equalized raw mean vs −0.53 for baseline; −0.03 with equalized
skewness vs +0.40), but they still correlate with original-image statistics and
with equalized relative edge energy (−0.20). In the 22-patient
brightness-overlap stratum, AUC falls from 0.678 ± 0.060 to 0.613 ± 0.081 —
approximately the same magnitude as the all-patient drop — so equalization does
not selectively remove the overlap gap; it lowers ranking broadly. Equalized
input remains above chance, but it lowers AUC (fold-level CI excludes zero;
partition-level CI includes zero) and shifts recall toward the obstructive
class. Equalization is **not adopted** and does not by itself establish
anatomical signal.

---

## 5. Discussion

### 5.1 What the evidence supports

- On this cohort, patient-level binary obstructive-disease classification is
  feasible above chance: pooled two-seed balanced accuracy is 0.695 ± 0.134
  on the original partition, and repeated-partition out-of-fold balanced
  accuracy is 0.686 ± 0.035. The binary task has a clear, replicated advantage
  over the three-class task for the pre-registered metric.
- Balanced accuracy is stable across two training seeds on the original
  partition and across five re-shuffled patient-level partitions, whereas AUC
  varies moderately with the partition (0.670–0.844, mean 0.776 ± 0.065).
- The exploratory class-weight change (E19) traded obstructive for
  non-obstructive recall with no confirmed balanced-accuracy or AUC gain.
- Histogram equalization removes class-correlated marginal-shape image
  statistics, but across five paired partitions it lowers rank-pooled AUC
  (0.776 → 0.712; fold-level Δ −0.071 [−0.137, −0.011]; partition-level
  same-patient bootstrap −0.064 [−0.154, +0.014]) and does not selectively
  remove the brightness-overlap gap; residual edge-energy correlation remains.
  Neither result resolves the acquisition confound.
- The sampler-only binary variant was a 10-pair candidate (balanced accuracy
  +0.050 [−0.000, +0.107], 9/10; recall `<=70%` +0.121 [+0.027, +0.232],
  9/10), but a pre-registered fresh evaluation rejected it: balanced accuracy
  −0.021 [−0.082, +0.048] (4/6 pairs; 9/30 folds) and obstructive recall
  −0.113 [−0.179, −0.056] (0/6 pairs; 1/30). Pooled over 16 pairs the
  balanced-accuracy gain falls to +0.023 [−0.023, +0.072] with a recall `>70%`
  cost of −0.056 [−0.094, −0.024]. Weighted CE remains the default.
- The pipeline is leak-free at the patient level, deterministic, tested
  (pytest), and documented with full provenance.

### 5.2 What the evidence does **not** support

- No claim of anatomical generalisation: the single-centre cohort is small
  (42 patients) and has a strong exposure/acquisition confound that survives
  per-image standardization.
- No claim that a pretrained backbone, augmentation, focal loss, or oversampling
  improves performance on this dataset; those directions are empirically
  negative here.
- No claim of clinical readiness: predictions are uncalibrated, there is no
  external validation, no held-out test set, and no prospective evaluation.
- The three-class `<20%` class is not learned (recall ≤ 0.30 in every tested
  configuration).

### 5.3 Limitations

1. **Sample size:** 42 patients, 6 in the rarest three-class group; each
   validation fold has 8–9 patients.
2. **Confound:** brightness and scale-invariant structure differences are
   class-correlated; overlap-subset performance is lower (estimated from only
   22 patients). Histogram equalization removes the marginal-distribution
   component but lowers AUC overall and does not selectively remove the
   overlap gap.
3. **Protocol:** cross-validation validation folds double as model-selection
   folds; early-stopped / best-epoch numbers are selection-biased and reported
   only as secondary.
4. **Labels:** the patient-level maximum severity label is applied to
   frame-level inputs; a `>70%` patient also has videos of less-diseased
   vessels.
5. **Calibration:** no probability calibration was performed; operating
   points are reported rather than tuned on validation.
6. **Split coverage:** repeated CV used five patient-level partitions (25
   fold-runs), but all partitions share the same 42 patients. AUC split
   variance remains moderate (0.670–0.844, mean 0.776 ± 0.065).

---

## 6. Reproducibility

Environment (see `experiments.md` §9): CPython 3.14 workspace `.venv` with
torch 2.11, torchvision, scikit-learn, pandas, matplotlib; CUDA on RTX 4050
Laptop. Set:

```bash
export CADICA_DATA_ROOT="/run/media/shaunakmishra25/DATA/Coronary Research/CADICA a new dataset for coronary artery disease/CADICA/CADICA"
```

Main commands:

```bash
# tests
../.venv/bin/python -m pytest -q

# original binary baseline (seed 42 / 137; E15 / E18)
cadica-train --fold 1 --epochs 60 --batch-size 16 --num-workers 0 \
  --seed 42 --run-tag e15_bin_cnn_s42 --no-early-stopping --task binary
cadica-aggregate --run-tag e15_bin_cnn_s42 --variant last

# repeated splits
python scripts/make_repeated_splits.py --seeds 7 13 99 2024
python -m cadica.cli.train --fold 1 --epochs 60 --batch-size 16 --num-workers 0 \
  --seed 42 --run-tag r7_bin_s42 --no-early-stopping --task binary \
  --train-csv data/folds/repeated/split_7/train_fold_1.csv \
  --val-csv data/folds/repeated/split_7/val_fold_1.csv
python scripts/repeated_cv_analysis.py --tags e15_bin_cnn_s42 r7_bin_s42 r13_bin_s42

# exploratory class-weight power 2.0 (E19)
python -m cadica.cli.train --fold 1 --epochs 60 --batch-size 16 --num-workers 0 \
  --seed 42 --run-tag e19_bin_w2_s42 --no-early-stopping --task binary \
  --class-weight-power 2.0
python -m cadica.cli.aggregate --run-tag e19_bin_w2_s42 --variant last
python scripts/compare_runs.py --baseline e15_bin_cnn_s42 \
  --candidate e19_bin_w2_s42 --metric balanced_accuracy

# confound check and operating points
python scripts/brightness_analysis.py --permutations 2000
python scripts/operating_points.py --run-tag e15_bin_cnn_s42
python scripts/operating_points.py --run-tag e18_bin_cnn_s137
python scripts/operating_points.py --run-tag e19_bin_w2_s42

# report figures and demo
python scripts/make_report_figures.py
python scripts/predict_patient.py \
  --checkpoint checkpoints/e18_bin_cnn_s137_fold_1_last.pt --patient p16
```

All results are regenerated into `results/` (git-ignored); figures are in
`docs/figures/`.

---

## 7. Figures

- `docs/figures/binary_confusion.png` — aggregated patient-level confusion
  matrices for E15 and E18.
- `docs/figures/binary_roc.png` — mean ± std per-fold ROC curves for the binary
  scratch CNN on both seeds.
- `docs/figures/repeated_cv_balanced_accuracy.png` — per-fold balanced
  accuracy across repeated patient-level partitions.
- `docs/figures/brightness_auc.png` — patient-level AUC of raw and
  scale-invariant image statistics versus the model AUC and overlap-subset AUC.
- `docs/figures/preprocessing_probe.png` — class AUC of image statistics
  before and after histogram equalization.
- `docs/figures/equalize_repeated_cv.png` — paired partition-level balanced
  accuracy and rank AUC for z-score vs equalized input.
- `docs/figures/sampler_repeated_cv.png` — paired partition-level balanced
  accuracy and rank AUC for weighted CE vs balanced sampler across five
  partitions and both training seeds (the selection experiment).
- `docs/figures/confirmatory_sampler_cv.png` — paired fresh-partition balanced
  accuracy and recall `>70%` for the pre-registered confirmatory test
  (partitions 314, 159, 2718; training seeds 2025, 2026).

---

## 8. Conclusion

On the CADICA cohort, the evidence favours a small, honest result: binary
obstructive-disease classification with a simple from-scratch CNN is
reproducible across two seeds and five patient-level partitions, and clearly
better than the original three-class framing for balanced accuracy. Across
partitions, balanced accuracy is stable (0.686 ± 0.035) while AUC varies
moderately (0.776 ± 0.065, range 0.670–0.844), so the original ~0.85 should
not be over-interpreted. Every attempt to improve capacity, augmentation, loss
weighting, or imbalance handling was negative or inconclusive (E19's class
weighting traded recall between classes without a confirmed gain; the
sampler-only variant produced a 10-pair candidate signal but was rejected by a
pre-registered fresh evaluation, with balanced accuracy −0.021 and obstructive
recall −0.113 — §4.5). The main
scientific caution is the acquisition confound: absolute brightness is removed
by standardization, but class-correlated scale-invariant structure persists
and overlap-subset discrimination is lower. Histogram equalization removes the
marginal-distribution component but not local edge-energy differences; a
five-partition replication shows it lowers AUC (0.776 → 0.712; fold-level
Δ −0.071 [−0.137, −0.011]) rather than improving generalisation, so it is not
adopted. Future work should validate on an external, intensity-matched cohort
before claiming anatomical generalisation.
