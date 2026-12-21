# Brightness and contrast confound — quantitative analysis

**Date:** 2026-12-19
**Script:** `scripts/brightness_analysis.py`
**Outputs:** `results/brightness_analysis.json`, `results/brightness_patient_features.csv`
**Data:** 3,042 sampled frames from 42 patients (all frames, patient-level means)

## Question

Week-2 diagnosis showed that `>70%` frames are systematically darker, and that a
raw-intensity threshold separates `>70%` from the rest at 78.6%. The adopted
recipe applies per-image z-scoring, which removes affine brightness/contrast
exactly. Two questions remained:

1. Do any **scale-invariant** image statistics (relative edge energy,
   skewness, entropy) that survive z-scoring still correlate with the label?
2. Does the model's AUC persist when measured only in the brightness range
   where the two classes actually overlap?

## Per-patient feature separation (n = 42 patients)

Each statistic is averaged over all sampled frames of a patient. AUC is for
`>70%` vs `<=70%`; `p_perm` is a two-sided permutation p-value (2,000
permutations). An AUC below 0.5 means the feature is *smaller* in `>70%`.

| Feature | `<=70%` mean | `>70%` mean | AUC | p_perm |
|---|---:|---:|---:|---:|
| Raw mean intensity | 0.5495 | 0.4890 | 0.184 | 0.0010 |
| Raw intensity std | 0.1359 | 0.1066 | 0.217 | 0.0055 |
| Raw p95−p05 range | 0.4444 | 0.3491 | 0.212 | 0.0005 |
| Raw skewness | −0.2156 | 0.0355 | 0.811 | 0.0005 |
| Raw kurtosis | 1.0259 | 0.9174 | 0.365 | 0.1644 |
| Raw gradient energy | 0.0183 | 0.0118 | 0.153 | 0.0005 |
| Raw Laplacian energy | 0.0205 | 0.0123 | 0.128 | 0.0005 |
| Raw histogram entropy | 3.9879 | 3.6008 | 0.235 | 0.0045 |
| **Standardized gradient energy** (grad / raw std) | 0.1372 | 0.1131 | **0.212** | 0.0050 |
| **Standardized Laplacian energy** | 0.1545 | 0.1168 | **0.189** | 0.0010 |
| **Standardized skewness** | −0.2156 | 0.0355 | **0.811** | 0.0010 |
| Standardized entropy | 3.8854 | 3.8922 | 0.472 | 0.7856 |
| Standardized kurtosis | 1.0259 | 0.9174 | 0.365 | 0.1744 |

Three-class means (raw): `raw_mean` is 0.5579 (`20-50%`), 0.5382 (`<20%`),
0.4890 (`>70%`); `raw_std` is 0.1343, 0.1381, 0.1066 respectively.

### Findings

- **Raw exposure separates the classes strongly.** Raw mean intensity alone
  has patient-level AUC 0.816 (0.184 inverted), even before any structure is
  considered.
- **Per-image z-scoring removes affine intensity/contrast but not all
  class-correlated structure.** Relative edge energy (`grad_energy / raw_std`,
  AUC 0.212 → 0.788 inverted) and skewness (AUC 0.811) remain significantly
  associated with `>70%`. These are scale-invariant statistics that the network
  *can* still see after standardization.
- **Two classes barely overlap in brightness.** All 14 non-obstructive
  patients have raw mean intensity ≥ 0.5238; only 8 of 28 obstructive patients
  fall inside that range. A matched reweighting of the non-obstructive group
  down to the obstructive mean is outside its support.

## Brightness-overlap control for model scores

Model scores are within-fold percentile ranks (pooled across the 5 folds of a
run) so cross-fold calibration differences do not affect the AUC.

| Run | All 42 patients (rank AUC) | Overlap subset (n=22: 14 neg, 8 pos) |
|---|---:|---:|
| E15 binary CNN, seed 42 | 0.844 | **0.728** |
| E18 binary CNN, seed 137 | 0.832 | **0.661** |

Model score correlates strongly with raw mean intensity overall
(Spearman −0.62 / −0.57 for E15 / E18), with partial within-class
correlations (e.g. −0.47 for both seeds among obstructive patients). In
contrast, `std_entropy` is uncorrelated with the label (AUC 0.472) and has
weaker score correlation (−0.14 / −0.22 overall).

## Interpretation and recommendation

1. **The brightness shortcut is neutralised only in its affine form.**
   Z-scoring guarantees the network cannot read absolute mean or contrast.
   However scale-invariant acquisition differences (edge sharpness, intensity
   distribution shape) remain class-correlated. The AUC staying near 0.85
   across preprocessing variants is therefore **not proof of anatomical
   signal**.
2. **Inside the brightness-overlap region, discrimination drops**
   (0.844 → 0.728 for E15; 0.832 → 0.661 for E18) on only 22 patients. This is
   a warning, not a precise estimate: the subset has 8 positives and a wide
   confidence interval.
3. **For any clinical claim**, collect/validate on intensity-matched cohorts
   or apply histogram matching / CLAHE as a pre-specified preprocessing step,
   and report performance separately in the overlap stratum. Until then,
   report these numbers as subject to an acquisition confound, and do not
   claim vessel-anatomy generalisation from this single-centre cohort.

## Preprocessing probe: does histogram equalization remove the shortcut?

`scripts/preprocessing_probe.py` applies global histogram equalization to every
frame (before resizing and z-scoring) and repeats the per-patient feature
analysis (`results/preprocessing_probe.json`, 2,000 permutations, 3,042 frames /
42 patients):

| Feature | Baseline z-score AUC (p) | Equalize + z-score AUC (p) |
|---|---:|---:|
| Raw mean intensity | 0.184 (0.0010) | 0.671 (0.0755) |
| Raw intensity std | 0.217 (0.0010) | 0.602 (0.2919) |
| Standardized gradient energy | 0.212 (0.0025) | **0.202 (0.0010)** |
| Standardized Laplacian energy | 0.189 (0.0015) | **0.184 (0.0015)** |
| Standardized skewness | 0.811 (0.0010) | 0.395 (0.2859) |
| Standardized entropy | 0.472 (0.7856) | 0.395 (0.2889) |

- **Equalization removes the marginal-distribution shortcut:** skewness and
  entropy become class-uninformative (p > 0.28), and raw mean/std lose
  significance (p = 0.076 / 0.292; small residual differences reflect discrete
  histogram/background fraction).
- **It does not remove the local edge-energy shortcut:** relative gradient and
  Laplacian energy remain strongly class-correlated after equalization
  (inverted AUC ≈ 0.80, p ≤ 0.002). This is a stronger control than affine
  standardization but still does not isolate vessel anatomy from acquisition
  sharpness/contrast.
- **Model-level replication (five partitions):** equalized input lowers
  rank-pooled AUC from 0.776 ± 0.065 to 0.712 ± 0.047 (fold-level paired Δ
  −0.071, 95% CI [−0.137, −0.011]; partition-level same-patient bootstrap
  Δ −0.064, 95% CI [−0.154, +0.014]), lowers `<=70%` recall from 0.571 to
  0.471 (Δ −0.100 [−0.259, +0.055]; fold-level −0.093 [−0.187, −0.013]), and
  raises `>70%` recall from 0.800 to 0.850 (Δ +0.050 [+0.011, +0.104]). In the
  22-patient brightness-overlap subset, AUC falls from 0.678 ± 0.060 to
  0.613 ± 0.081, about the same magnitude as the all-patient drop, so
  equalization does not selectively remove the overlap gap. Equalization is
  not adopted.
- The corresponding equalized-input model runs are reported in
  [`final_report.md`](final_report.md) §4.6 and `experiments.md` §4.7.2.
