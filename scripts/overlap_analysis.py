"""Evaluate model discrimination inside the brightness-overlap stratum.

Every patient-level partition shares the same 42 patients, so the raw-intensity
overlap region (patients at or above the minimum non-obstructive raw mean
intensity) is fixed: 22 patients (14 non-obstructive, 8 obstructive). This
script computes pooled rank AUC and overlap-subset AUC for each repeated-CV
run, with a patient-bootstrap CI for the overlap AUC, and aggregates by
condition. It also reports how strongly each condition's within-fold rank
scores track marginal-shape and edge-energy image statistics.

Usage::

    python scripts/overlap_analysis.py
    python scripts/overlap_analysis.py --baseline-tags e15_bin_cnn_s42 e22_bin_eq_s42

Outputs ``results/overlap_analysis.json``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from brightness_analysis import patient_features
from cadica.config import N_SPLITS, RESULTS_DIR

DEFAULT_BASELINE_TAGS = [
    "e15_bin_cnn_s42",
    "r7_bin_s42",
    "r13_bin_s42",
    "r99_bin_s42",
    "r2024_bin_s42",
]
DEFAULT_EQUALIZE_TAGS = [
    "e22_bin_eq_s42",
    "r7_bin_eq_s42",
    "r13_bin_eq_s42",
    "r99_bin_eq_s42",
    "r2024_bin_eq_s42",
]
FEATURES = [
    "base_raw_mean",
    "base_std_skew",
    "base_std_grad_energy",
    "eq_raw_mean",
    "eq_std_skew",
    "eq_std_grad_energy",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-tags", nargs="+", default=DEFAULT_BASELINE_TAGS
    )
    parser.add_argument(
        "--equalize-tags", nargs="+", default=DEFAULT_EQUALIZE_TAGS
    )
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_oof(run_tag: str) -> pd.DataFrame:
    frames = []
    for fold in range(1, N_SPLITS + 1):
        path = RESULTS_DIR / f"{run_tag}_patient_predictions_fold_{fold}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing predictions: {path}")
        table = pd.read_csv(path)
        table["fold"] = fold
        frames.append(table)
    combined = pd.concat(frames, ignore_index=True)
    combined["actual"] = combined["actual"].astype(int)
    combined["score_rank"] = combined.groupby("fold")["p_>70%"].rank(pct=True)
    return combined


def bootstrap_auc_ci(
    y: np.ndarray, scores: np.ndarray, n_boot: int, rng: np.random.Generator
) -> list[float]:
    draws = []
    attempts = 0
    max_attempts = n_boot * 5
    while len(draws) < n_boot and attempts < max_attempts:
        attempts += 1
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        draws.append(roc_auc_score(y[idx], scores[idx]))
    return [
        float(np.percentile(draws, 2.5)),
        float(np.percentile(draws, 97.5)),
    ]


def analyse_run(
    run_tag: str,
    patients: pd.DataFrame,
    overlap_mask: pd.Series,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    oof = load_oof(run_tag).merge(
        patients.reset_index(), on="patient_id", how="left"
    )
    if len(oof) != len(patients):
        raise ValueError(f"{run_tag}: OOF rows do not match patient table")
    y = oof["actual"].to_numpy()
    scores = oof["score_rank"].to_numpy()
    in_overlap = overlap_mask.reindex(oof["patient_id"]).to_numpy()

    overlap_y = y[in_overlap]
    overlap_scores = scores[in_overlap]
    correlations = {
        feature: float(
            pd.Series(scores).corr(pd.Series(oof[feature].to_numpy()), method="spearman")
        )
        for feature in FEATURES
    }
    return {
        "run_tag": run_tag,
        "n_patients": int(len(oof)),
        "auc_all": float(roc_auc_score(y, scores)),
        "auc_overlap": float(roc_auc_score(overlap_y, overlap_scores)),
        "auc_overlap_ci95_bootstrap": bootstrap_auc_ci(
            overlap_y, overlap_scores, n_boot, rng
        ),
        "overlap_patients": int(in_overlap.sum()),
        "overlap_negatives": int((overlap_y == 0).sum()),
        "overlap_positives": int((overlap_y == 1).sum()),
        "rank_feature_spearman": correlations,
    }


def summarise(runs: list[dict[str, object]]) -> dict[str, object]:
    auc_all = np.array([row["auc_all"] for row in runs])
    auc_overlap = np.array([row["auc_overlap"] for row in runs])

    def mean_std(values: np.ndarray) -> dict[str, float]:
        return {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "values": [round(float(v), 4) for v in values],
        }

    correlations = {}
    for feature in FEATURES:
        values = np.array([row["rank_feature_spearman"][feature] for row in runs])
        correlations[feature] = mean_std(values)
    return {
        "n_runs": len(runs),
        "auc_all": mean_std(auc_all),
        "auc_overlap": mean_std(auc_overlap),
        "rank_feature_spearman": correlations,
    }


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    patients = patient_features()
    overlap_threshold = float(
        patients.loc[patients["obstructive"] == 0, "raw_mean"].min()
    )
    overlap_mask = patients["raw_mean"] >= overlap_threshold

    probe_path = RESULTS_DIR / "preprocessing_probe_patient_features.csv"
    if not probe_path.exists():
        raise FileNotFoundError(
            f"Run scripts/preprocessing_probe.py first: {probe_path}"
        )
    probe = pd.read_csv(probe_path).set_index("patient_id")
    patients = patients.join(probe[[c for c in probe.columns if c in FEATURES]])

    results: dict[str, dict[str, object]] = {}
    for label, tags in (
        ("standardize", args.baseline_tags),
        ("equalize", args.equalize_tags),
    ):
        runs = [analyse_run(tag, patients, overlap_mask, args.bootstrap, rng) for tag in tags]
        results[label] = {
            "tags": tags,
            "summary": summarise(runs),
            "runs": runs,
        }

    out = {
        "overlap_threshold_raw_mean": overlap_threshold,
        "overlap_patients": int(overlap_mask.sum()),
        "overlap_negatives": int(
            ((patients["obstructive"] == 0) & overlap_mask).sum()
        ),
        "overlap_positives": int(
            ((patients["obstructive"] == 1) & overlap_mask).sum()
        ),
        "conditions": results,
    }
    out_path = RESULTS_DIR / "overlap_analysis.json"
    out_path.write_text(json.dumps(out, indent=2))

    print("=" * 72)
    print("BRIGHTNESS-OVERLAP STRATUM ANALYSIS")
    print("=" * 72)
    print(
        f"Threshold raw_mean >= {overlap_threshold:.4f}: "
        f"{out['overlap_patients']} patients "
        f"({out['overlap_negatives']} <=70%, {out['overlap_positives']} >70%)"
    )
    for label, block in results.items():
        summary = block["summary"]
        print(f"\n{label} ({summary['n_runs']} partitions):")
        print(
            f"  AUC all 42:      {summary['auc_all']['mean']:.3f} +/- "
            f"{summary['auc_all']['std']:.3f}  {summary['auc_all']['values']}"
        )
        print(
            f"  AUC overlap (22): {summary['auc_overlap']['mean']:.3f} +/- "
            f"{summary['auc_overlap']['std']:.3f}  {summary['auc_overlap']['values']}"
        )
        for run in block["runs"]:
            lo, hi = run["auc_overlap_ci95_bootstrap"]
            print(
                f"    {run['run_tag']:<20} all={run['auc_all']:.3f} "
                f"overlap={run['auc_overlap']:.3f} [{lo:.3f}, {hi:.3f}]"
            )
        print("  Rank-score Spearman with image statistics (mean +/- std):")
        for feature in FEATURES:
            row = summary["rank_feature_spearman"][feature]
            print(f"    {feature:<24} {row['mean']:+.3f} +/- {row['std']:.3f}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
