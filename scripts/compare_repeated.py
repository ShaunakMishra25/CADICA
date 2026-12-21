"""Paired comparison between two repeated-partition CV conditions.

Compares a baseline set of per-partition run tags with a candidate set trained
on the same patient-level partitions. Reports:

* partition-level out-of-fold metrics for both conditions and paired
  ``candidate - baseline`` deltas;
* a patient-level paired bootstrap CI for the mean partition-level delta
  (patients are resampled within each partition and scored by both conditions
  on the same resample);
* paired per-fold deltas across all fold-runs with a fold-level bootstrap CI.

Usage::

    python scripts/compare_repeated.py \
        --baseline-tags e15_bin_cnn_s42 r7_bin_s42 r13_bin_s42 r99_bin_s42 r2024_bin_s42 \
        --candidate-tags e22_bin_eq_s42 r7_bin_eq_s42 r13_bin_eq_s42 r99_bin_eq_s42 r2024_bin_eq_s42 \
        --label standardize_vs_equalize
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from cadica.config import RESULTS_DIR
from repeated_cv_analysis import fold_metrics, load_predictions, partition_oof_metrics

PARTITION_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "auc_rank_pooled",
    "recall_non_obstructive",
    "recall_obstructive",
]
FOLD_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "auc_obstructive",
    "recall_non_obstructive",
    "recall_obstructive",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-tags", nargs="+", required=True)
    parser.add_argument("--candidate-tags", nargs="+", required=True)
    parser.add_argument(
        "--label",
        default="repeated_comparison",
        help="Name used for the output JSON file.",
    )
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _partition_oof_frame(tables: list[pd.DataFrame]) -> pd.DataFrame:
    combined = pd.concat(tables, ignore_index=True)
    combined["actual"] = combined["actual"].astype(int)
    combined["predicted"] = combined["predicted"].astype(int)
    combined["score_rank"] = combined.groupby("fold")["p_>70%"].rank(pct=True)
    return (
        combined[["patient_id", "actual", "predicted", "score_rank", "fold"]]
        .sort_values("patient_id", kind="mergesort")
        .reset_index(drop=True)
    )


def _metrics(
    actual: np.ndarray, predicted: np.ndarray, ranks: np.ndarray
) -> dict[str, float] | None:
    if len(np.unique(actual)) < 2:
        return None
    return {
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
        "auc_rank_pooled": roc_auc_score(actual, ranks),
        "recall_non_obstructive": float((predicted[actual == 0] == 0).mean()),
        "recall_obstructive": float((predicted[actual == 1] == 1).mean()),
    }


def paired_patient_bootstrap_ci(
    baseline_frames: list[pd.DataFrame],
    candidate_frames: list[pd.DataFrame],
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, list[float]]:
    """Bootstrap patients once and evaluate every partition on that resample.

    Every tag set contains the same 42 patients, so the same bootstrap patient
    indices are applied to all partitions and both conditions. This captures
    the shared patient-sampling uncertainty of the mean partition-level delta.
    """
    pairs = []
    for base_frame, cand_frame in zip(baseline_frames, candidate_frames):
        merged = base_frame.merge(
            cand_frame,
            on="patient_id",
            how="inner",
            suffixes=("_base", "_cand"),
        )
        if len(merged) != len(base_frame) or len(merged) != len(cand_frame):
            raise ValueError("Baseline and candidate partitions have different patients")
        if not (
            merged["actual_base"].to_numpy() == merged["actual_cand"].to_numpy()
        ).all():
            raise ValueError("Baseline and candidate labels disagree")
        pairs.append(merged.sort_values("patient_id", kind="mergesort").reset_index(drop=True))

    reference_patients = pairs[0]["patient_id"].to_numpy()
    for merged in pairs[1:]:
        if not np.array_equal(merged["patient_id"].to_numpy(), reference_patients):
            raise ValueError("Partitions must contain the same patients")
    n_patients = len(reference_patients)

    draws = {metric: [] for metric in PARTITION_METRICS}
    attempts = 0
    max_attempts = max(n_boot * 5, n_boot + 100)
    while len(draws["accuracy"]) < n_boot and attempts < max_attempts:
        attempts += 1
        idx = rng.integers(0, n_patients, size=n_patients)
        per_partition = {metric: [] for metric in PARTITION_METRICS}
        valid = True
        for merged in pairs:
            sample = merged.iloc[idx]
            actual = sample["actual_base"].to_numpy()
            base = _metrics(
                actual,
                sample["predicted_base"].to_numpy(),
                sample["score_rank_base"].to_numpy(),
            )
            cand = _metrics(
                actual,
                sample["predicted_cand"].to_numpy(),
                sample["score_rank_cand"].to_numpy(),
            )
            if base is None or cand is None:
                valid = False
                break
            for metric in PARTITION_METRICS:
                per_partition[metric].append(cand[metric] - base[metric])
        if valid:
            for metric in PARTITION_METRICS:
                draws[metric].append(float(np.mean(per_partition[metric])))
    return {
        metric: [
            float(np.percentile(draws[metric], 2.5)),
            float(np.percentile(draws[metric], 97.5)),
        ]
        for metric in PARTITION_METRICS
    }


def main() -> None:
    args = parse_args()
    if len(args.baseline_tags) != len(args.candidate_tags):
        raise SystemExit("--baseline-tags and --candidate-tags must have equal length")
    rng = np.random.default_rng(args.seed)

    baseline_fold_rows: list[dict[str, float]] = []
    candidate_fold_rows: list[dict[str, float]] = []
    baseline_partition_rows: list[dict[str, float]] = []
    candidate_partition_rows: list[dict[str, float]] = []
    baseline_frames: list[pd.DataFrame] = []
    candidate_frames: list[pd.DataFrame] = []

    for partition, (base_tag, cand_tag) in enumerate(
        zip(args.baseline_tags, args.candidate_tags)
    ):
        base_tables = load_predictions(base_tag)
        cand_tables = load_predictions(cand_tag)
        baseline_frames.append(_partition_oof_frame(base_tables))
        candidate_frames.append(_partition_oof_frame(cand_tables))

        for row in fold_metrics(base_tables):
            row["run_tag"] = base_tag
            row["partition"] = partition
            baseline_fold_rows.append(row)
        for row in fold_metrics(cand_tables):
            row["run_tag"] = cand_tag
            row["partition"] = partition
            candidate_fold_rows.append(row)

        for target, tables, run_tag in (
            (baseline_partition_rows, base_tables, base_tag),
            (candidate_partition_rows, cand_tables, cand_tag),
        ):
            row = partition_oof_metrics(tables)
            row["run_tag"] = run_tag
            row["partition"] = partition
            target.append(row)

    base_part = pd.DataFrame(baseline_partition_rows)
    cand_part = pd.DataFrame(candidate_partition_rows)
    base_fold = pd.DataFrame(baseline_fold_rows)
    cand_fold = pd.DataFrame(candidate_fold_rows)

    partition_deltas = {}
    for metric in PARTITION_METRICS:
        delta = cand_part[metric].to_numpy() - base_part[metric].to_numpy()
        partition_deltas[metric] = {
            "baseline_mean": float(base_part[metric].mean()),
            "baseline_std": float(base_part[metric].std(ddof=1))
            if len(base_part) > 1
            else 0.0,
            "candidate_mean": float(cand_part[metric].mean()),
            "candidate_std": float(cand_part[metric].std(ddof=1))
            if len(cand_part) > 1
            else 0.0,
            "delta_mean": float(delta.mean()),
            "delta_std": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
            "delta_values": delta.round(4).tolist(),
            "partitions_won": int((delta > 0).sum()),
            "n_partitions": len(delta),
        }

    fold_deltas = {}
    for metric in FOLD_METRICS:
        base_values = base_fold[metric].to_numpy()
        cand_values = cand_fold[metric].to_numpy()
        if len(base_values) != len(cand_values):
            raise ValueError("Baseline and candidate fold counts differ")
        delta = cand_values - base_values
        draws = rng.choice(
            delta, size=(args.bootstrap, len(delta)), replace=True
        ).mean(axis=1)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        fold_deltas[metric] = {
            "baseline_mean": float(base_values.mean()),
            "candidate_mean": float(cand_values.mean()),
            "delta_mean": float(delta.mean()),
            "delta_std": float(delta.std(ddof=1)),
            "ci95_bootstrap": [float(lo), float(hi)],
            "pairs_won": int((delta > 0).sum()),
            "n_pairs": len(delta),
        }

    result = {
        "baseline_tags": args.baseline_tags,
        "candidate_tags": args.candidate_tags,
        "n_partitions": len(args.baseline_tags),
        "partition_level": partition_deltas,
        "partition_level_ci95_patient_bootstrap": paired_patient_bootstrap_ci(
            baseline_frames, candidate_frames, args.bootstrap, rng
        ),
        "fold_level": fold_deltas,
        "per_partition": {
            "baseline": base_part.to_dict(orient="records"),
            "candidate": cand_part.to_dict(orient="records"),
        },
    }

    out_path = RESULTS_DIR / f"compare_repeated_{args.label}.json"
    out_path.write_text(json.dumps(result, indent=2))

    print("=" * 72)
    print(f"PAIRED REPEATED-CV COMPARISON — {args.label}")
    print("=" * 72)
    print(f"Baseline tags:  {args.baseline_tags}")
    print(f"Candidate tags: {args.candidate_tags}")
    print("\nPartition-level OOF (mean +/- std across partitions):")
    for metric in PARTITION_METRICS:
        row = partition_deltas[metric]
        lo, hi = result["partition_level_ci95_patient_bootstrap"][metric]
        print(
            f"  {metric:<24} {row['baseline_mean']:.4f} +/- {row['baseline_std']:.4f} -> "
            f"{row['candidate_mean']:.4f} +/- {row['candidate_std']:.4f} | "
            f"delta {row['delta_mean']:+.4f} [{lo:+.4f}, {hi:+.4f}], "
            f"{row['partitions_won']}/{row['n_partitions']} partitions"
        )
    print("\nFold-level (paired across fold-runs):")
    for metric in FOLD_METRICS:
        row = fold_deltas[metric]
        lo, hi = row["ci95_bootstrap"]
        print(
            f"  {metric:<24} {row['baseline_mean']:.4f} -> {row['candidate_mean']:.4f} | "
            f"delta {row['delta_mean']:+.4f} [{lo:+.4f}, {hi:+.4f}], "
            f"{row['pairs_won']}/{row['n_pairs']} folds"
        )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
