"""Feature-level probe of histogram equalization as an acquisition-confound control.

The adopted recipe z-scores each frame, which removes affine brightness and
contrast but leaves marginal intensity shape (skewness, entropy). This probe
asks whether global histogram equalization (``--intensity-norm equalize``)
removes those class-correlated statistics while preserving spatial structure
statistics. It reads every sampled frame once, computes per-patient means for
baseline z-scoring and equalized+z-scored frames, and reports univariate AUCs
with permutation p-values.

Outputs:
    results/preprocessing_probe.json
    results/preprocessing_probe_patient_features.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import roc_auc_score

from brightness_analysis import array_statistics, permutation_pvalue
from cadica.config import RESULTS_DIR, SAMPLED_FRAMES_PATH, SELECTED_ROOT

KEY_FEATURES = [
    "raw_mean",
    "raw_std",
    "std_grad_energy",
    "std_laplacian_energy",
    "std_skew",
    "std_entropy",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    manifest = pd.read_csv(SAMPLED_FRAMES_PATH)

    rows = []
    for record in manifest.itertuples(index=False):
        path = Path(record.image_path)
        if not path.is_absolute():
            path = SELECTED_ROOT / path
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            gray = np.asarray(rgb.convert("L"), dtype=np.float32) / 255.0
            equalized = ImageOps.equalize(rgb.convert("L"))
            eq_gray = np.asarray(equalized, dtype=np.float32) / 255.0

        base = array_statistics(gray)
        eq = array_statistics(eq_gray)
        row = {"patient_id": record.patient_id, "severity": record.severity}
        row.update({f"base_{k}": v for k, v in base.items()})
        row.update({f"eq_{k}": v for k, v in eq.items()})
        rows.append(row)

    frames = pd.DataFrame(rows)
    numeric = [c for c in frames.columns if c not in {"patient_id", "severity"}]
    patients = frames.groupby("patient_id")[numeric].mean()
    labels = frames.groupby("patient_id")["severity"].first()
    patients = patients.join(labels)
    patients["obstructive"] = (labels == ">70%").astype(int).reindex(patients.index)
    y = patients["obstructive"].to_numpy()

    summary: dict[str, dict[str, float]] = {}
    for feature in KEY_FEATURES:
        entry: dict[str, float] = {}
        for prefix in ("base", "eq"):
            values = patients[f"{prefix}_{feature}"].to_numpy()
            entry[f"{prefix}_auc"] = float(roc_auc_score(y, values))
            entry[f"{prefix}_p"] = permutation_pvalue(
                y, values, args.permutations, rng
            )
            entry[f"{prefix}_mean_<=70%"] = float(values[y == 0].mean())
            entry[f"{prefix}_mean_>70%"] = float(values[y == 1].mean())
        summary[feature] = entry

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "preprocessing_probe_patient_features.csv"
    json_path = RESULTS_DIR / "preprocessing_probe.json"
    patients.reset_index().to_csv(csv_path, index=False)
    json_path.write_text(
        json.dumps(
            {
                "n_frames": int(len(frames)),
                "n_patients": int(len(patients)),
                "preprocessing": {
                    "base": "per-image z-score (adopted recipe)",
                    "eq": "global histogram equalization then per-image z-score",
                },
                "features": summary,
            },
            indent=2,
        )
    )

    print("PREPROCESSING PROBE: baseline z-score vs histogram equalization")
    print(f"Frames: {len(frames)} | patients: {len(patients)}")
    print(f"{'feature':<24} {'base AUC':>9} {'base p':>8} {'eq AUC':>9} {'eq p':>8}")
    for feature, row in summary.items():
        print(
            f"{feature:<24} {row['base_auc']:>9.3f} {row['base_p']:>8.4f} "
            f"{row['eq_auc']:>9.3f} {row['eq_p']:>8.4f}"
        )
    print(f"\nWrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
