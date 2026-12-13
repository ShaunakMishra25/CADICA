# Progress log

A chronological, reviewer-facing record of what has been tried on this project, what the
results were, and what was concluded. The internal engineering rationale, decision IDs
(D-001 … D-016), and full tables live in [`experiments.md`](experiments.md); this document is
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

## Current status — 2026-12-13

| | Value |
|---|---|
| **Task** | Binary: obstructive (`>70%` stenosis) vs not |
| **Model** | Small 4-block CNN, trained from scratch |
| **Preprocessing** | Per-image intensity standardization |
| **Imbalance handling** | Patient-level class-weighted cross-entropy (no oversampling) |
| **Patient pooling** | Mean within each video, elementwise max across videos |
| **Balanced accuracy** | **0.695 ± 0.134** (pooled over 2 seeds × 5 folds = 10 runs) |
| **AUC for `>70%`** | **0.849** |
| **Macro F1** | 0.652 (s42) / 0.683 (s137) |

Headline comparison, paired by fold and seed (n = 10):

| Comparison | Δ balanced accuracy | 95% CI | Folds won |
|---|---:|---|---:|
| Binary task vs best 3-class recipe | **+0.171** | **[+0.030, +0.292]** | 9 / 10 |
| Binary task vs 3-class baseline | **+0.219** | [+0.092, +0.341] | 9 / 10 |

This is the only comparison in the project whose confidence interval excludes zero.

### What this does and does not mean

- **Does mean:** the model reliably separates obstructive from non-obstructive patients, and
  the binary formulation scores that ability instead of discarding it.
- **Does not mean:** the model improved. Obstructive-disease AUC was ~0.85 from the first
  experiment onward and is still ~0.85. The three-class decision rule was cutting the ranking
  at points the data cannot support; removing it changed the score, not the model.
- **Does not transfer:** single-centre CADICA, 42 patients. No external validation exists.

---

## Timeline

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

**Status:** logged as a design question; optional run `binary + --sampler balanced` pending.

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
| Oversampling / balanced sampler | Raises rare-class recall, lowers macro F1 | E1 vs E9; NO data added |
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
- **The non-obstructive side is under-called**: binary recall 0.53–0.67 (`<=70%`) vs 0.75–0.83
  (`>70%`). Clinically the safer direction, but the main remaining error mode.
- **The raw frames carry a brightness shortcut, but the adopted recipe neutralizes it.**
  `>70%` frames are systematically darker (mean intensity 124.8 vs 138.5–141.8), and a single
  brightness threshold alone separates them at 78.6% on **un-normalized** frames. The current
  models apply per-image standardization, which subtracts each frame's own mean, so absolute
  brightness cannot reach the network. Whether contrast/structure differences that survive
  standardization still correlate with class is not yet quantified; AUC is ≈0.85 both with and
  without normalization, which is suggestive but not proof either way.
- Single centre, no external validation, no calibration of predicted probabilities.

---

## Next

1. **Attack the non-obstructive class** — softer class weights, or a threshold chosen on the
   training folds only (never the validation fold). Measure on balanced accuracy and AUC.
2. **Tighten the confidence interval with repeated cross-validation** — the current ±0.134
   comes from one fixed set of folds trained twice. Reshuffling the folds tests whether the
   result depends on a lucky split, and is the first thing a reviewer will ask for.
3. **Close the brightness question quantitatively** — measure class-wise contrast statistics
   *after* standardization, and re-score with a brightness-matched control, to separate anatomy
   from acquisition.
4. Optional: binary + `--sampler balanced` to close the oversampling question empirically.

---

## Reproducing any entry

```bash
source ~/.venvs/cadica/bin/activate

# Current default: binary, 5 folds, fixed budget
for f in 1 2 3 4 5; do
  cadica-train --fold $f --epochs 60 --batch-size 16 --num-workers 4 \
    --seed 42 --run-tag my_run --no-early-stopping
done
cadica-aggregate --run-tag my_run --variant last

# Original three-class benchmark
cadica-train --fold 1 --epochs 60 --task 3class --intensity-norm none \
  --loss ce --sampler balanced --run-tag e1_repro --no-early-stopping
```

Outputs go to the git-ignored `results/` and `checkpoints/` directories. Full decision
records, per-fold tables, and the experiment registry are in
[`experiments.md`](experiments.md).
