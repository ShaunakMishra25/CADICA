"""Quantify the brightness/contrast shortcut before and after standardization.

The Week-2 diagnosis found that ``>70%`` frames are systematically darker
(mean intensity ~124.8 vs ~138.5-141.8) and that a single brightness threshold
separates them at 78.6% on raw frames.  The adopted recipe applies per-image
z-scoring, which removes any affine intensity/contrast difference exactly.
What remains open is whether higher-order image structure (relative edge
energy, skewness, entropy) that survives z-scoring still correlates with the
label, and whether model scores are explained by the nuisance exposure signal.

This script measures, per patient (mean over all sampled frames):

* raw intensity statistics (mean, std, range, gradient energy, entropy);
* scale-invariant statistics after per-image z-scoring
  (skewness, kurtosis, gradient energy / raw std, entropy);
* class-wise means and univariate AUCs with permutation p-values;
* correlation of E15/E18 model scores with each statistic;
* a brightness-overlap control: recompute model AUC only in the raw-intensity
  region where both classes actually overlap (inverse-propensity reweighting
  would extrapolate outside the non-obstructive group's support).

Outputs ``results/brightness_analysis.json`` and prints a readable summary.
No model is trained or tuned here; this is a measurement / confound check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import kurtosis, skew
from sklearn.metrics import roc_auc_score

from cadica.config import RESULTS_DIR, SAMPLED_FRAMES_PATH, SELECTED_ROOT

DEFAULT_MODEL_RUNS = {
    "e15_bin_cnn_s42": 42,
    "e18_bin_cnn_s137": 137,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Optionally analyse only the first N frame rows (for smoke tests).",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=2000,
        help="Permutations for univariate AUC p-values.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore cached per-patient statistics and re-read every frame.",
    )
    return parser.parse_args()


def frame_statistics(path: Path) -> dict[str, float]:
    """Return raw and scale-invariant intensity/structure statistics for a frame."""
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    return array_statistics(gray)


def array_statistics(gray: np.ndarray) -> dict[str, float]:
    """Compute raw and scale-invariant intensity/structure statistics on [0, 1]."""
    mean = float(gray.mean())
    std = float(gray.std())
    p05, p95 = np.percentile(gray, [5, 95])
    # Finite differences measure edge / vessel-structure energy.
    dx = np.abs(np.diff(gray, axis=1)).mean()
    dy = np.abs(np.diff(gray, axis=0)).mean()
    grad = float(dx + dy)
    lap = float(np.abs(
        gray[1:-1, 1:-1] * 4
        - gray[:-2, 1:-1]
        - gray[2:, 1:-1]
        - gray[1:-1, :-2]
        - gray[1:-1, 2:]
    ).mean())

    z = (gray - mean) / max(std, 1e-6)
    # Histogram entropy on a fixed 32-bin grid over [0, 1] raw, and over
    # [-4, 4] after standardization.
    raw_hist, _ = np.histogram(gray, bins=32, range=(0.0, 1.0))
    raw_p = raw_hist / max(raw_hist.sum(), 1)
    raw_p = raw_p[raw_p > 0]
    raw_entropy = float(-(raw_p * np.log2(raw_p)).sum())

    z_hist, _ = np.histogram(z, bins=32, range=(-4.0, 4.0))
    z_p = z_hist / max(z_hist.sum(), 1)
    z_p = z_p[z_p > 0]
    z_entropy = float(-(z_p * np.log2(z_p)).sum())

    return {
        "raw_mean": mean,
        "raw_std": std,
        "raw_range_p95_p05": float(p95 - p05),
        "raw_skew": float(skew(gray.ravel())),
        "raw_kurtosis": float(kurtosis(gray.ravel())),
        "raw_grad_energy": grad,
        "raw_laplacian_energy": lap,
        "raw_entropy": raw_entropy,
        # Invariant to affine per-image intensity scaling (what z-scoring removes):
        "std_grad_energy": grad / max(std, 1e-6),
        "std_laplacian_energy": lap / max(std, 1e-6),
        "std_entropy": z_entropy,
        "std_skew": float(skew(z.ravel())),
        "std_kurtosis": float(kurtosis(z.ravel())),
    }


def permutation_pvalue(
    y: np.ndarray, x: np.ndarray, n_perm: int, rng: np.random.Generator
) -> float:
    observed = roc_auc_score(y, x)
    null = np.empty(n_perm)
    for i in range(n_perm):
        null[i] = roc_auc_score(rng.permutation(y), x)
    # two-sided, around 0.5
    extreme = np.abs(null - 0.5) >= abs(observed - 0.5) - 1e-12
    return float((extreme.sum() + 1) / (n_perm + 1))


def patient_features(
    sample: int | None = None, recompute: bool = False
) -> pd.DataFrame:
    cache_path = RESULTS_DIR / "brightness_patient_features.csv"
    if sample is None and not recompute and cache_path.exists():
        cached = pd.read_csv(cache_path).set_index("patient_id")
        cached["obstructive"] = (cached["severity"] == ">70%").astype(int)
        return cached

    manifest = pd.read_csv(SAMPLED_FRAMES_PATH)
    if sample is not None:
        manifest = manifest.head(sample)

    rows = []
    for record in manifest.itertuples(index=False):
        path = Path(record.image_path)
        if not path.is_absolute():
            path = SELECTED_ROOT / path
        stats = frame_statistics(path)
        stats["patient_id"] = record.patient_id
        stats["severity"] = record.severity
        rows.append(stats)

    frames = pd.DataFrame(rows)
    numeric = [c for c in frames.columns if c not in {"patient_id", "severity"}]
    patients = frames.groupby("patient_id")[numeric].mean()
    labels = (
        frames.groupby("patient_id")["severity"].first().rename("severity")
    )
    patients = patients.join(labels)
    patients["obstructive"] = (patients["severity"] == ">70%").astype(int)
    if sample is None:
        patients.reset_index().to_csv(cache_path, index=False)
    return patients


def model_scores() -> pd.DataFrame:
    """Patient-level predictions for the two binary seeds.

    Scores are converted to within-fold percentile ranks before pooling so
    that fold-to-fold calibration differences between five separate models
    do not depress the pooled AUC.
    """
    frames = []
    for run_tag in DEFAULT_MODEL_RUNS:
        for fold in range(1, 6):
            path = RESULTS_DIR / f"{run_tag}_patient_predictions_fold_{fold}.csv"
            if not path.exists():
                continue
            table = pd.read_csv(path)
            table["run"] = run_tag
            table["fold"] = fold
            table["score_rank"] = table["p_>70%"].rank(pct=True).to_numpy()
            frames.append(table)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    keep = ["run", "patient_id", "actual", "p_>70%", "score_rank", "predicted", "fold"]
    return combined[keep]


def brightness_overlap_control(
    raw_mean: np.ndarray, y: np.ndarray
) -> dict[str, float]:
    """Evaluate discrimination only where the two classes overlap in brightness.

    Non-obstructive patients are all at the bright end (minimum 0.524). Only
    the brightest 8 obstructive patients fall inside that range, so a
    brightness-matched comparison cannot reweight the non-obstructive group
    down to the obstructive mean without extrapolating outside its support.
    Instead we report the overlap region (raw_mean >= minimum non-obstructive
    intensity) and its class counts. AUC computed inside this region is a
    conservative check of how much discrimination survives after restricting
    to patients with comparable exposure.
    """
    neg_min = float(raw_mean[y == 0].min())
    mask = raw_mean >= neg_min
    return {
        "threshold_raw_mean": neg_min,
        "overlap_patients": int(mask.sum()),
        "overlap_negatives": int((y[mask] == 0).sum()),
        "overlap_positives": int((y[mask] == 1).sum()),
    }


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    patients = patient_features(args.sample, recompute=args.recompute)
    y = patients["obstructive"].to_numpy()
    numeric = [c for c in patients.columns if c not in {"severity", "obstructive"}]

    features: dict[str, dict[str, float]] = {}
    for name in numeric:
        values = patients[name].to_numpy()
        auc = float(roc_auc_score(y, values))
        pos = values[y == 1]
        neg = values[y == 0]
        features[name] = {
            "mean_<=70%": float(neg.mean()),
            "std_<=70%": float(neg.std(ddof=1)) if len(neg) > 1 else 0.0,
            "mean_>70%": float(pos.mean()),
            "std_>70%": float(pos.std(ddof=1)) if len(pos) > 1 else 0.0,
            "auc_obstructive": auc,
            "permutation_p": permutation_pvalue(
                y, values, args.permutations, rng
            ),
        }

    # Class-wise 3-class means for raw_mean, raw_std and scale-invariant grads.
    class_table = (
        patients.groupby("severity")[["raw_mean", "raw_std", "std_grad_energy",
                                       "std_entropy", "std_skew"]]
        .agg(["mean", "std"])
        .round(4)
    )

    scores = model_scores()
    model_results: dict[str, dict[str, float]] = {}
    if not scores.empty:
        merged_all = []
        for run_tag, part in scores.groupby("run"):
            table = part.merge(
                patients.reset_index(), on="patient_id", how="left", suffixes=("", "_img")
            )
            y_model = (table["actual"].astype(int) == 1).to_numpy()
            p = table["score_rank"].to_numpy()
            raw_mean = table["raw_mean"].to_numpy()
            overlap = brightness_overlap_control(raw_mean, y_model)
            overlap_mask = raw_mean >= overlap["threshold_raw_mean"]
            overlap_auc = (
                float(roc_auc_score(y_model[overlap_mask], p[overlap_mask]))
                if len(set(y_model[overlap_mask])) == 2
                else float("nan")
            )
            corr = {}
            for name in ["raw_mean", "raw_std", "std_grad_energy", "std_entropy"]:
                v = table[name].to_numpy()
                within = []
                for label in (0, 1):
                    mask = y_model == label
                    if mask.sum() > 2:
                        within.append(
                            float(np.corrcoef(p[mask], v[mask])[0, 1])
                        )
                corr[name] = {
                    "overall_spearman": float(
                        pd.Series(p).corr(pd.Series(v), method="spearman")
                    ),
                    "within_class_corr": within,
                }
            model_results[run_tag] = {
                "n_patients": int(len(table)),
                "auc_unweighted_rank": float(roc_auc_score(y_model, p)),
                "auc_overlap_subset": overlap_auc,
                "overlap": overlap,
                "correlations": corr,
            }

    out = {
        "n_frames": int(len(pd.read_csv(SAMPLED_FRAMES_PATH)) if args.sample is None else args.sample),
        "n_patients": int(len(patients)),
        "per_frame_stats": features,
        "class_table": json.loads(class_table.to_json()),
        "model_scores": model_results,
    }
    out_path = RESULTS_DIR / "brightness_analysis.json"
    out_path.write_text(json.dumps(out, indent=2))

    print("=" * 70)
    print("BRIGHTNESS / CONTRAST SHORTCUT ANALYSIS")
    print("=" * 70)
    print(f"Frames: {out['n_frames']} | patients: {out['n_patients']}")
    print("\nPer-patient features (mean over frames within patient):")
    print(f"{'feature':<22} {'<=70%':>9} {'>70%':>9} {'AUC':>7} {'p_perm':>9}")
    for name, row in features.items():
        print(
            f"{name:<22} {row['mean_<=70%']:>9.4f} {row['mean_>70%']:>9.4f} "
            f"{row['auc_obstructive']:>7.3f} {row['permutation_p']:>9.4f}"
        )
    print("\nThree-class means for raw / scale-invariant statistics:")
    print(class_table.to_string())
    if model_results:
        print("\nModel score vs nuisance intensity (brightness-matched control):")
        for run_tag, row in model_results.items():
            ov = row["overlap"]
            print(
                f"  {run_tag}: pooled rank AUC {row['auc_unweighted_rank']:.3f}; "
                f"overlap subset AUC {row['auc_overlap_subset']:.3f} "
                f"(n={ov['overlap_patients']}: {ov['overlap_negatives']} neg, "
                f"{ov['overlap_positives']} pos)"
            )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
