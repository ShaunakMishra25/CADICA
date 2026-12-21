# Progress log

A chronological, reviewer-facing record of what has been tried on this project, what the
results were, and what was concluded. The internal engineering rationale, decision IDs
(D-001 … D-021), and full tables live in [`experiments.md`](experiments.md); this document is
the readable narrative and is written to be understood without that context.

**Convention:** every change or new approach gets an entry here on the day it happens, with
its result, so the diff history and this log move together.

---

## How to read the results

The cohort is small, so the project uses a deliberately strict evidence standard. A result is
only called an improvement when **all** of the following hold:

1. It is a **fixed-budget** number — last epoch of 60, no early stopping. Best-epoch numbers
   are reported separately and labelled as selection-biased, because the validation fold is
   used to pick that epoch.
2. It is **mean ± std across folds**, not a single fold.
3. It **replicates on a second seed** (42 and 137), because single-seed wins have reversed
   twice in this project.
4. The **paired confidence interval excludes zero** and the effect wins on most folds.

Most things tried here pass (1) and (2) and fail (3) and (4). One thing has passed all four.

---

## Current status — 2026-12-21

| | Value |
|---|---|
| **Task** | Binary: obstructive (`>70%` stenosis) vs not |
| **Model** | Small 4-block CNN, trained from scratch |
| **Preprocessing** | Per-image intensity standardization |
| **Imbalance handling** | Patient-level class-weighted cross-entropy (power 1.0; no oversampling) |
| **Patient pooling** | Mean within each video, elementwise max across videos |
| **Balanced accuracy (same split, 2 seeds)** | **0.695 ± 0.134** (10 fold-runs) |
| **Balanced accuracy (5 repeated splits, seed 42)** | **0.686 ± 0.035** (partition-level, n=42 each; same-patient bootstrap 95% CI [0.550, 0.819]) |
| **Balanced accuracy (5 repeated splits, seed 137)** | **0.700 ± 0.034** (matched weighted-CE baseline) |
| **AUC for `>70%` (5 repeated splits, seed 42)** | **0.776 ± 0.065** (range 0.670–0.844; same-patient bootstrap 95% CI [0.617, 0.908]) |
| **Equalized-input probe (5 splits)** | AUC **0.712 ± 0.047**, balanced accuracy **0.661 ± 0.052** (not adopted) |
| **Sampler-only probe (5 splits × 2 seeds)** | selection: balanced accuracy **0.743 ± 0.031 vs 0.693 ± 0.034** (Δ +0.050 [−0.000, +0.107], 9/10 partition-seed pairs; recall `<=70%` +0.121 [+0.027, +0.232]); pre-registered fresh confirmation **rejected it**: balanced accuracy **−0.021 [−0.082, +0.048]** (4/6 pairs; 9/30 folds), recall `>70%` **−0.113 [−0.179, −0.056]** (0/6; 1/30); weighted CE remains |
| **Macro F1 (same split)** | 0.652 (s42) / 0.683 (s137) |

Headline comparison, paired by fold and seed (n = 10):

| Comparison | Δ balanced accuracy | 95% CI | Folds won |
|---|---:|---|---:|
| Binary task vs best 3-class recipe | **+0.171** | **[+0.030, +0.292]** | 9 / 10 |
| Binary task vs 3-class baseline | **+0.219** | [+0.092, +0.341] | 9 / 10 |

This is the only comparison in the project whose confidence interval excludes zero.

Repeated-partition check (2026-12-21): across five patient-level partitions
(original split 42, plus split seeds 7, 13, 99, and 2024; 25 fold-runs),
partition-level out-of-fold balanced accuracy is **0.686 ± 0.035** and macro F1
**0.687 ± 0.040**. Rank-pooled AUC is **0.776 ± 0.065**
(0.844 / 0.776 / 0.670 / 0.804 / 0.784), so the original split's ~0.85 is still
on the optimistic end but the estimate is more stable than the earlier
three-partition value. Same-patient bootstrap 95% CIs for the partition means
are balanced accuracy [0.550, 0.819], macro F1 [0.545, 0.809], and AUC
[0.617, 0.908].

### What this does and does not mean

- **Does mean:** the model reliably separates obstructive from non-obstructive patients, and
  the binary formulation scores that ability instead of discarding it.
- **Does not mean:** the model improved. Obstructive-disease AUC was ~0.85 from the first
  experiment onward, though repeated partitions show the ranking estimate varies widely
  (0.670–0.844, mean 0.776 ± 0.065). The three-class decision rule was cutting the ranking
  at points the data cannot support; removing it changed the score, not the model.
- **Confound:** brightness/contrast analysis shows the adopted preprocessing removes affine
  brightness but not all class-correlated scale-invariant structure; overlap-subset AUC is
  lower (0.73 / 0.66 for E15 / E18). Histogram equalization removes marginal-distribution
  cues but not local edge-energy differences; five-partition replication shows it lowers AUC
  (0.712 vs 0.776) and does not selectively remove the overlap gap, so it is not adopted.
- **Does not transfer:** single-centre CADICA, 42 patients. No external validation exists.

---

## Timeline

### 2026-12-19 — Operating points and class weighting

**Question asked:** can the non-obstructive under-call be fixed without leaking the
validation fold?

The stored decisions were reported as an unbiased operating table
(`scripts/operating_points.py`): E15 sensitivity/specificity 0.821/0.500 (balanced 0.661),
E18 0.750/0.643 (balanced 0.696). No validation-fold threshold was tuned. Both runs have
pooled out-of-fold rank AUC 0.765 and mean per-fold AUC 0.854/0.844.

A class-weight exponent is now available (`--class-weight-power`; 1.0 is the adopted
recipe, 0 is uniform, >1 increases minority emphasis). E19 tests power 2.0 at seed 42 to
see whether stronger weighting raises `<=70%` recall.

**E19 result (2026-12-19):** balanced accuracy 0.693 ± 0.053 vs E15 0.680 ± 0.183
(Δ +0.013, 95% CI [−0.140, +0.187], 2/5 folds); macro F1 0.657 ± 0.104; per-fold AUC
0.864 ± 0.128 vs 0.854 (Δ +0.010, CI [−0.103, +0.100], 2/5 folds). Recall shifted as
intended — `<=70%` 0.533 → 0.667, `>70%` 0.827 → 0.720 — but the balanced-accuracy gain is
inside noise and single-seed, so power 2.0 stays exploratory. Verdict: not adopted; would
need a second seed and repeated partitions.

### 2026-12-21 — Repeated patient-level cross-validation completed (5 partitions)

**Question asked:** does the binary result depend on one lucky fold assignment?

Generated alternative stratified patient-level 5-fold partitions (seeds 7, 13, 99, 2024)
and trained all four with the same fixed-budget recipe and training seed 42. Fold runs
were ~4× faster after adding deterministic in-RAM frame caching (`--cache-images`),
which does not change the no-augmentation math.

| Partition | Balanced acc (OOF) | Macro F1 (OOF) | Rank AUC (OOF) | Recall `<=70%` | Recall `>70%` |
|---|---:|---:|---:|---:|---:|
| Original split 42 (E15) | 0.661 | 0.666 | 0.844 | 0.500 | 0.821 |
| Split 7 (E20) | 0.696 | 0.689 | 0.776 | 0.643 | 0.750 |
| Split 13 (E21) | 0.643 | 0.637 | 0.670 | 0.571 | 0.714 |
| Split 99 (E23) | 0.696 | 0.700 | 0.804 | 0.571 | 0.821 |
| Split 2024 (E24) | 0.732 | 0.744 | 0.784 | 0.571 | 0.893 |
| **Mean ± std** | **0.686 ± 0.035** | **0.687 ± 0.040** | **0.776 ± 0.065** | 0.571 ± 0.051 | 0.800 ± 0.070 |

Fold-level across 25 runs: balanced accuracy 0.679 ± 0.163 (bootstrap 95% CI
[0.617, 0.740]), AUC 0.779 ± 0.211 [0.694, 0.856]. A same-patient bootstrap of the
partition means (the same resampled patients scored in every partition) gives 95% CIs:
balanced accuracy [0.550, 0.819], macro F1 [0.545, 0.809], AUC [0.617, 0.908].
Balanced accuracy replicates across partitions; AUC still varies moderately
(0.670–0.844), so the ~0.85 figure should not be quoted as a fixed property, but the
five-partition estimate (0.776 ± 0.065) is more stable than the earlier three-partition
estimate.

### 2026-12-21 — Histogram equalization as a confound-control probe (D-022)

**Question asked:** does the class-correlated marginal intensity distribution
surviving z-scoring contribute to the model's apparent signal?

- Added opt-in `--intensity-norm equalize` (global histogram equalization per frame,
  then resize and z-score); default remains `standardize`.
- Feature probe (`scripts/preprocessing_probe.py`, 3,042 frames / 42 patients, 2,000
  permutations): equalization makes skewness class-uninformative (AUC 0.811 → 0.395,
  p = 0.286) and entropy non-significant (0.472 → 0.395, p = 0.289), but relative
  gradient/Laplacian energy stays strongly class-correlated (inverted AUC ≈ 0.80,
  p ≤ 0.002).
- Model probe replicated across five paired patient-level partitions (E22, E26–E29):
  partition OOF balanced accuracy 0.661 ± 0.052 vs 0.686 ± 0.035 (Δ −0.025,
  CI [−0.109, +0.053], 0/5 partitions); rank-pooled AUC 0.712 ± 0.047 vs
  0.776 ± 0.065 (Δ −0.064, CI [−0.154, +0.014], 1/5; fold-level Δ −0.071
  [−0.137, −0.011], 7/25 folds); recall `<=70%` 0.471 ± 0.081 vs 0.571 ± 0.051
  (Δ −0.100, CI [−0.259, +0.055]; fold-level −0.093 [−0.187, −0.013], 2/25); recall
  `>70%` 0.850 ± 0.030 vs 0.800 ± 0.070 (Δ +0.050, CI [+0.011, +0.104], 4/5;
  fold-level +0.051 [+0.009, +0.092], 9/25). CIs use the shared same-patient bootstrap
  (see bootstrap fix entry below).
- Equalized scores no longer track equalized raw mean intensity (+0.05 vs −0.53) or
  equalized skewness (−0.03 vs +0.40), but still correlate with original-image
  statistics and equalized edge energy (−0.20). In the 22-patient brightness-overlap
  subset, AUC falls 0.678 → 0.613, about the same magnitude as the all-patient drop,
  so equalization does not selectively remove the overlap gap.
- **Not adopted.** Five-partition replication shows equalization consistently lowers
  rank AUC (fold-level paired CI excludes zero; partition-level CI includes zero after
  the bootstrap correction) and shifts recall toward the obstructive class; it removes
  useful contrast information and does not establish anatomical validation.

### 2026-12-21 — Bootstrap fix for repeated-partition CIs

`scripts/compare_repeated.py` and `scripts/repeated_cv_analysis.py` previously resampled
patients independently within each partition. Because the partitions are repeated
cross-validation on the same 42 patients and share the same labels, that treated a
shared patient draw as independent across partitions and understated the uncertainty of
partition-mean CIs. Both scripts now draw one patient-index resample per bootstrap
replicate and score the same resampled patients in every partition and both conditions,
aligned by `patient_id`, with label/patient mismatch validation. Added
`tests/test_bootstrap_scripts.py` (5 tests; 79 passed in total). Point estimates are
unchanged, but partition-level CIs widened: equalization rank-AUC Δ is now −0.064
[−0.154, +0.014] (fold-level −0.071 [−0.137, −0.011] remains the only AUC interval
excluding zero), and the sampler seed-42 balanced-accuracy Δ is +0.057
[−0.004, +0.128].

### 2026-12-21 — Binary sampler-only test across five partitions and two seeds (E25, E30–E42)

**Question asked:** the binary recipe uses class-weighted CE (no sampler); does the
equivalent sampler mechanism improve the non-obstructive under-call? (D-017 untested corner.)

- E25 (`--loss ce --sampler balanced`, seed 42, original partition): fold balanced accuracy
  0.760 ± 0.117 vs E15 0.680 ± 0.183 (paired Δ +0.080, CI [−0.080, +0.233], 3/5 folds);
  macro F1 0.730 ± 0.100 vs 0.652; AUC 0.856 vs 0.854; recall `<=70%` 0.733 vs 0.533,
  `>70%` 0.787 vs 0.827; partition OOF balanced accuracy 0.750 vs 0.661, rank AUC
  0.844 vs 0.844.
- E30 (seed 137, original partition) **did not replicate that single-partition gain**:
  fold balanced accuracy 0.713 ± 0.094 vs E18 0.710 ± 0.081 (Δ +0.003 [−0.083, +0.077],
  2/5); AUC 0.809 ± 0.216 vs 0.844; partition OOF balanced accuracy 0.696 vs 0.696,
  rank AUC 0.797 vs 0.832.
- **Five partitions at seed 42 (E25, E31–E34 vs E15, E20, E21, E23, E24):** partition
  OOF balanced accuracy 0.743 ± 0.020 vs 0.686 ± 0.035 (paired Δ +0.057 [−0.004, +0.128],
  **5/5 partitions**; fold-level Δ +0.058 [+0.007, +0.109], 11/25); macro F1
  +0.042 [−0.021, +0.114] (4/5; fold-level +0.055 [+0.002, +0.109], 11/25); recall
  `<=70%` +0.157 [+0.043, +0.292] (5/5; fold-level +0.160 [+0.073, +0.260], 9/25);
  recall `>70%` −0.043 [−0.093, +0.007] (0/5); rank AUC +0.028 [−0.019, +0.073] (2/5).
- **Five partitions at seed 137 (E30, E35–E38 vs matched weighted-CE baselines E18,
  E39–E42):** partition OOF balanced accuracy 0.743 ± 0.041 vs 0.700 ± 0.034
  (paired Δ +0.043 [−0.002, +0.100], 4/5; fold-level Δ +0.053 [+0.017, +0.088], 12/25);
  macro F1 +0.037 [−0.008, +0.092] (5/5; fold-level +0.054 [+0.016, +0.092], 12/25);
  recall `<=70%` +0.086 [+0.014, +0.200] (4/5; fold-level +0.100 [+0.020, +0.180], 7/25);
  recall `>70%` 0.000 [−0.046, +0.049] (2/5); rank AUC +0.051 [+0.007, +0.098] (4/5;
  fold-level +0.048 [−0.006, +0.106], 13/25).
- **Pooled across 10 partition-seed pairs (E15/E25 etc. and E18/E30 etc.):** partition
  OOF balanced accuracy 0.693 ± 0.034 → 0.743 ± 0.031, Δ +0.050 [−0.000, +0.107],
  9/10 pairs (fold-level +0.055 [+0.025, +0.087], 23/50); macro F1 Δ +0.040
  [−0.009, +0.097], 9/10 (fold-level +0.054 [+0.023, +0.088], 23/50); rank AUC Δ +0.039
  [+0.006, +0.075], 6/10 (fold-level +0.040 [+0.008, +0.074], 26/50); recall `<=70%`
  Δ +0.121 [+0.027, +0.232], 9/10 (fold-level +0.130 [+0.070, +0.193], 16/50);
  recall `>70%` Δ −0.021 [−0.053, +0.004], 2/10; accuracy Δ +0.026 [−0.014, +0.071], 6/10.
- Diagnostics (seed 42): patient-level score ranks correlate 0.83 between conditions;
  median predicted `>70%` probability is 0.985 vs 0.992; in-sample oracle-threshold
  balanced accuracy 0.771 vs 0.811 (selection-biased diagnostic only).
- Seed-noise reference (E15 vs E18, same recipe, different seed): balanced accuracy
  +0.036 [−0.065, +0.146], `<=70%` recall +0.143 [0.000, +0.357], rank AUC −0.013
  [−0.126, +0.089]. E25's single-partition gain was the same size as seed noise.

**Selection result (10 pairs).** The sampler was the strongest candidate found on the
binary task: it produced a consistent **operating-point shift** toward the under-called
non-obstructive class (balanced accuracy and `<=70%` recall improved on 9/10 pairs; rank
AUC improved modestly, partition-level CI excluding zero; no confirmed obstructive-recall
cost), and it was not seed-specific. But the project's evidence bar for the primary metric
was not met at partition level: the balanced-accuracy CI had a lower bound of 0.000 and
only 23/50 fold-runs favoured the sampler. D-017's expected-gradient equivalence still
holds, but finite-sample/batch-normalised training is not equivalent: the sampler's
draw-to-draw class ratio shifts the stored decision. A pre-registered fresh evaluation was
therefore required before changing the default; that evaluation is reported next and
**rejected the sampler**.

### 2026-12-21 — Confirmatory sampler evaluation: candidate rejected (E43–E54)

The pre-registered test ran on three fresh patient-level partitions (314, 159, 2718) × two
fresh training seeds (2025, 2026), both conditions under the frozen protocol.

| Fresh pair | Weighted CE bal. acc | Sampler bal. acc | Δ bal. acc | Weighted recall `>70%` | Sampler recall `>70%` |
|---|---:|---:|---:|---:|---:|
| 314 / 2025 | 0.732 | 0.768 | +0.036 | 0.821 | 0.750 |
| 314 / 2026 | 0.661 | 0.714 | +0.054 | 0.893 | 0.786 |
| 159 / 2025 | 0.696 | 0.768 | +0.071 | 0.750 | 0.750 |
| 159 / 2026 | 0.696 | 0.714 | +0.018 | 0.750 | 0.714 |
| 2718 / 2025 | 0.821 | 0.589 | −0.232 | 0.857 | 0.536 |
| 2718 / 2026 | 0.732 | 0.661 | −0.071 | 0.821 | 0.679 |
| **Mean ± std** | **0.723 ± 0.055** | **0.702 ± 0.068** | **−0.021** | **0.816 ± 0.057** | **0.702 ± 0.089** |

Fresh paired deltas (same-patient bootstrap): balanced accuracy −0.021 [−0.082, +0.048],
4/6 pairs but only 9/30 fold-runs; recall `>70%` −0.113 [−0.179, −0.056], 0/6 pairs and
1/30 fold-runs. **All three pre-registered criteria failed** — the primary CI lower bound
is not above zero, fold-run wins are far below 16/30, and the obstructive-recall CI lies
entirely below zero. Partition 2718 drives most of the balanced-accuracy loss (−0.232 at
seed 2025), but excluding it post hoc still leaves obstructive recall lower by −0.054, so
the safety failure is not one partition; the exclusion is not used for the decision.

Pooling the original 10 and fresh 6 pairs (16 partition-seed pairs) attenuates balanced
accuracy to +0.023 [−0.023, +0.072] (13/16) and makes the obstructive-recall cost explicit
(−0.056 [−0.094, −0.024], 2/16). The original 10 pairs are selection evidence; the fresh 6
are the confirmation test. **Weighted CE remains the default recipe.**

### 2026-12-21 — Pre-specified confirmatory sampler evaluation registered (E43–E54)

Before generating new splits or training, the confirmation test was registered in
[`experiments.md` §4.10](experiments.md#410-pre-specified-confirmatory-sampler-evaluation-registered-2026-12-21-before-training):

- Design: three previously unused patient-level partition seeds (**314, 159, 2718**) ×
  two previously unused training seeds (**2025, 2026**) = 6 fresh partition-seed pairs;
  both weighted CE and `--loss ce --sampler balanced` trained under the frozen 60-epoch,
  last-epoch recipe (12 runs, E43–E54).
- Primary endpoint: fresh-only paired partition-level OOF balanced accuracy difference,
  same-patient bootstrap 95% CI (4,000 replicates).
- Decision rule, fixed before training: adopt the sampler as default only if (1) the
  fresh primary CI lower bound > 0; (2) sampler wins on ≥4/6 fresh pairs and ≥16/30
  fresh fold-runs (ties count as non-wins); and (3) the fresh recall-`>70%` CI does not
  lie entirely below 0. Otherwise weighted CE remains the default.

### 2026-12-19 — Brightness and contrast confound quantified

**Question asked:** does the brightness shortcut survive per-image standardization, and
does model performance hold where the classes overlap in intensity?

On 3,042 frames / 42 patients: raw mean intensity separates `>70%` from `<=70%` at AUC
0.816; after standardization, scale-invariant relative edge energy (inverted AUC 0.788)
and skewness (AUC 0.811) remain class-correlated (permutation p ≤ 0.005). In the
brightness-overlap subset (22 patients: 14 negative, 8 positive, raw mean ≥ 0.5238),
model rank AUC falls from 0.844 to 0.728 (E15) and from 0.832 to 0.661 (E18). Model
scores correlate with raw mean intensity overall (Spearman −0.62 / −0.57) and within
obstructive patients (−0.47 both). Full analysis: [`brightness_analysis.md`](brightness_analysis.md).

**Verdict:** the adopted standardization removes absolute brightness but not all
acquisition-correlated structure; this is the main caveat on clinical interpretation, and
the overlap estimate is based on only 8 positive patients.

### 2026-12-19 — Reliability fixes for repeated runs

Added `--cache-images` (default on; auto-disabled with augmentation; DataLoader workers
forced to 0 when cached), `--amp`, `--class-weight-power`, `--train-csv`/`--val-csv`, and
fixed the `>70%` argparse help formatting. A deterministic cache preserves results for
non-augmented runs and speeds folds ~4×. Test suite: 73 passed.

### 2026-12-13 — Class imbalance: does oversampling the small class help?

**Question asked:** oversample the minority class during training until it matches the
majority class, then test. Would that improve results?

**Answer: mostly no, and it has already been tried in an equivalent form.**

Two facts settle most of it:

1. **Oversampling and class-weighted loss are the same thing in expectation.** Sampling class
   *c* with probability *p_c* and using plain cross-entropy produces the same expected
   gradient as weighting the loss by *p_c*. Oversampling the minority until classes are equal
   *is* inverse-frequency weighting.
2. **The project already runs inverse-frequency weights.** The binary weights are
   1.33 : 0.67, derived from 14 non-obstructive vs 28 obstructive patients. That is exactly
   the rebalancing oversampling would produce, in a lower-variance form.

There is direct three-class evidence too. The original baseline oversampled with
`WeightedRandomSampler`; the rarest class (`<20%`, 6 patients) recall rose from 0.10 to 0.30,
but the middle class collapsed from 0.70 to 0.30 and macro F1 fell from 0.514 to 0.411. No
data was added — attention was moved between classes.

**Untested corner:** the *binary* task has never been run with the sampler. There the minority
side (14 patients) is the under-called side (recall 0.67 vs 0.75), so it is a fair test, not
a repetition. Expected effect is small because the weights already encode the same 2:1
correction. Also a risk: duplicating frames from 14 patients makes the model re-see
near-identical images, which can memorise patients rather than learn the class. Patient-level
folds keep that out of the validation score, so it would look better than it generalises.

**Status:** resolved 2026-12-21 — binary sampler tested across five partitions at both
seeds (E25, E30–E42): pooled 10 pairs balanced accuracy +0.050 [−0.000, +0.107] (9/10;
fold-level +0.055 [+0.025, +0.087]), recall `<=70%` +0.121 [+0.027, +0.232] (9/10),
rank AUC +0.039 [+0.006, +0.075]. An operating-point shift and the strongest candidate,
but the partition-level balanced-accuracy CI included zero and only 23/50 fold-runs
favoured it. The pre-registered fresh confirmation (E43–E54) **rejected the sampler**:
balanced accuracy −0.021 [−0.082, +0.048] (4/6 pairs; 9/30 folds) and recall `>70%`
−0.113 [−0.179, −0.056] (0/6; 1/30). Weighted CE remains the default.

### 2026-12-13 — Binary task confirmed on a second seed; adopted as the default

Re-ran the binary condition with seed 137 (E18). It replicated and improved:

| Balanced accuracy | seed 42 | seed 137 | Pooled |
|---|---:|---:|---:|
| Binary, scratch CNN | 0.680 ± 0.183 | **0.710 ± 0.081** | **0.695 ± 0.134** |
| 3-class, best recipe | 0.598 ± 0.114 | 0.451 ± 0.181 | 0.524 ± 0.162 |

The two seeds agree on the binary task and disagree on three-class. Worst fold is 0.42 for
binary, against 0.20–0.33 for three-class. `--task` now defaults to `binary`; `--task 3class`
still reproduces all earlier work.

**Verdict: adopted.** First effect to survive a second seed and clear zero.

### 2026-12-13 — Task reframing vs pretrained backbone

Ran three conditions at seed 42: binary with the scratch CNN (E15), binary with a frozen
ImageNet ResNet-18 (E16), and three-class with the same ResNet-18 (E17).

| Run | Balanced acc | AUC `>70%` |
|---|---:|---:|
| Binary, scratch CNN | 0.680 | 0.854 |
| Binary, ResNet-18 | 0.677 | 0.858 |
| 3-class, ResNet-18 | 0.509 | 0.800 |

- **The backbone does nothing.** Binary: −0.003, 1/5 folds. Three-class: **−0.089, 0/5
  folds** — significantly worse.
- **AUC is flat at 0.80–0.88 for every architecture.** Capacity redistributes errors; it does
  not add information.

**Verdict: the hypothesis that the from-scratch CNN was capacity-limited is falsified.** The
pretrained-backbone direction is closed and marked as a negative result (D-016).

### 2026-11-25 — Two-seed confirmation: the earlier "wins" were noise

Re-ran the two leading configurations on a second seed. The seed-42 win for
standardization + weighted CE (E9) **reversed**:

| Condition | seed 42 | seed 137 | Pooled |
|---|---:|---:|---:|
| Baseline (E1) | 0.411 ± 0.187 | 0.465 ± 0.203 | 0.438 ± 0.186 |
| Standardize + weighted CE (E9) | 0.514 ± 0.119 | 0.354 ± 0.100 | 0.434 ± 0.134 |

Paired difference −0.004, 95% CI [−0.117, +0.102]. **The study cannot resolve any effect
smaller than ~0.11.**

But the diagnosis was informative: AUC for `>70%` was 0.80–0.84 in *every* run, seed, and
pooling rule. The model was ranking correctly and being scored on a decision boundary. That
observation is what motivated the task reframing that finally worked.

**Verdict:** all preprocessing and loss changes to this point are inside noise. Stop tuning
them.

### 2026-11-25 — Patient pooling aligned to the label

The label is the patient's **maximum** stenosis across vessels, but evaluation averaged every
frame from every vessel, diluting diseased-vessel evidence with healthy-vessel frames. Added
video-level pooling: mean within each video, then max across videos.

Mean macro F1 barely moved, but fold variance roughly halved. Adopted for correctness and
stability, not as a performance claim.

**Verdict:** adopted; no improvement claimed.

### 2026-11-25 — Preprocessing and loss comparison

One imbalance mechanism at a time, seed 42, five folds each:

| Variant | Macro F1 | Note |
|---|---:|---|
| Intensity norm + sampler (E7) | 0.363 | |
| Intensity norm + augmentation (E8) | 0.079 | **degenerate** — never fit, LR driven to 1e-6 |
| Intensity norm + weighted CE (E9) | **0.514** | best at seed 42 — later reversed |
| Focal loss (E10) | 0.381 | |

**Verdict:** weighting beats sampling; augmentation interacts badly with the scheduler. The
E9 "win" did not replicate two entries above.

### 2026-11-25 — Augmentation

Rotation, translation, brightness/contrast jitter, and noise, applied to the training split
only, with a deterministic evaluation transform. Horizontal flip shipped but disabled —
coronary laterality makes it anatomically wrong.

**Verdict:** no improvement (E2). Augmentation is now opt-in and documented as a negative
result on this cohort rather than removed.

### Earlier — Baseline pipeline

Patient-level stratified 5-fold splits (no patient appears in both training and validation),
deterministic frame sampling (8 evenly spaced frames per video, first and last always
included), a small 4-block CNN, and a training CLI with checkpointing. Baseline three-class
macro F1 0.411 ± 0.187 at seed 42.

---

## What has been ruled out

| Approach | Result | Evidence |
|---|---|---|
| Data augmentation | No gain | E2, single seed, inside noise |
| Oversampling / balanced sampler | 3-class: raises rare-class recall, lowers macro F1. Binary: a 10-pair candidate (balanced accuracy +0.050, 9/10; recall `<=70%` +0.121) **failed pre-registered fresh confirmation** (balanced accuracy −0.021 [−0.082, +0.048], 4/6 pairs, 9/30 folds; recall `>70%` −0.113 [−0.179, −0.056], 0/6; 1/30); pooled 16 pairs balanced accuracy +0.023 [−0.023, +0.072], recall `>70%` −0.056 [−0.094, −0.024]; rejected | E1 vs E9; E25, E30–E54; NO data added |
| Focal loss | Worse | E10 |
| Augmentation + standardization | Degenerate | E8, train loss stalled at ~0.85 |
| Pretrained ResNet-18 | No gain on binary; **worse** on 3-class | E16/E17, 0/5 folds |
| Larger model capacity generally | AUC flat at 0.80–0.88 | every run |
| Per-image standardization alone | No effect after 2 seeds | pooled −0.004 |
| Early stopping / best-epoch selection | Inflates scores | selection bias, documented |

---

## Known limitations

- **42 patients**, 382 videos, 3,042 frames. Six patients in the rarest three-class group.
- Each validation fold holds 8–9 patients, so one patient moves macro F1 by 0.11–0.33.
- **The non-obstructive side is under-called** in the adopted weighted-CE recipe: binary
  recall 0.50–0.64 (`<=70%`) vs 0.71–0.89 (`>70%`) across the five repeated partitions.
  Clinically the safer direction, but the main remaining error mode. Conversely, only
  ~3 negative patients sit in each validation fold, so recall on that side is noisy.
  (The sampler variant shifted recall to ~0.71 `<=70%` in selection but failed its
  pre-registered confirmation with obstructive recall −0.113, so weighted CE remains.)
- **A brightness/contrast confound remains partly visible after standardization.** Per-image
  z-scoring removes absolute brightness exactly, but scale-invariant structure (relative edge
  energy, skewness) remains class-correlated (permutation p ≤ 0.005), and model AUC drops in
  the 22-patient brightness-overlap subset (from 0.84 to 0.73 / 0.66 for the two seeds). See
  [`brightness_analysis.md`](brightness_analysis.md).
- **Split variance remains moderate for AUC**: 0.670–0.844 across five patient-level
  partitions (balanced accuracy is more stable, 0.643–0.732).
- Single centre, no external validation, no calibration of predicted probabilities.

---

## Next

1. **Decide whether E19 (class-weight power 2.0) warrants a second seed** — it did not show a
   confirmed balanced-accuracy gain on seed 42 (Δ +0.013, CI includes zero, 2/5 folds), so
   only pursue if a specific hypothesis about the recall trade-off justifies replication on
   seed 137 and alternative partitions.
2. **Test an acquisition-confound control** — pre-specified histogram matching or CLAHE, or
   evaluate on intensity-matched external data; report performance separately in the
   brightness-overlap stratum. Histogram equalization has been tested and rejected; external
   matched validation remains the highest-value direction.
3. ~~**Evaluate the histogram-equalization control on repeated partitions**~~ done: five
   paired partitions show lower rank AUC (0.712 vs 0.776; fold-level Δ −0.071
   [−0.137, −0.011], partition-level same-patient bootstrap −0.064 [−0.154, +0.014]) and
   no selective removal of the overlap gap. Equalization is not adopted.
4. ~~**Sampler-only binary recipe**~~ resolved and rejected: the 10-pair selection
   result (balanced accuracy +0.050 [−0.000, +0.107], 9/10; recall `<=70%` +0.121
   [+0.027, +0.232]) failed the pre-registered fresh confirmation on partitions
   314/159/2718 × seeds 2025/2026 (E43–E54): balanced accuracy −0.021 [−0.082,
   +0.048] (4/6; 9/30 folds) and recall `>70%` −0.113 [−0.179, −0.056] (0/6; 1/30).
   All three adoption criteria failed; weighted CE remains the default. Pooled 16
   pairs: balanced accuracy +0.023 [−0.023, +0.072], recall `>70%` −0.056 [−0.094,
   −0.024].

---

## Reproducing any entry

```bash
# From ClassificationImplementations/; the workspace venv is one level up.
export CADICA_DATA_ROOT="/run/media/shaunakmishra25/DATA/Coronary Research/CADICA a new dataset for coronary artery disease/CADICA/CADICA"

# Current default: binary, 5 folds, fixed budget (frames cached in RAM by default)
for f in 1 2 3 4 5; do
  ../.venv/bin/python -m cadica.cli.train --fold $f --epochs 60 --batch-size 16 \
    --num-workers 0 --seed 42 --run-tag my_run --no-early-stopping --task binary
done
../.venv/bin/python -m cadica.cli.aggregate --run-tag my_run --variant last

# Repeated-partition run (example: split 7, fold 1)
../.venv/bin/python -m cadica.cli.train --fold 1 --epochs 60 --batch-size 16 \
  --num-workers 0 --seed 42 --run-tag r7_bin_s42 --no-early-stopping --task binary \
  --train-csv data/folds/repeated/split_7/train_fold_1.csv \
  --val-csv data/folds/repeated/split_7/val_fold_1.csv

# Original three-class benchmark
../.venv/bin/python -m cadica.cli.train --fold 1 --epochs 60 --task 3class \
  --intensity-norm none --loss ce --sampler balanced --run-tag e1_repro --no-early-stopping
```

Outputs go to the git-ignored `results/` and `checkpoints/` directories. Full decision
records, per-fold tables, and the experiment registry are in
[`experiments.md`](experiments.md).
