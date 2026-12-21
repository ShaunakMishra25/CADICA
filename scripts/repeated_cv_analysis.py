"""Aggregate repeated patient-level cross-validation runs.

Reads the per-fold prediction files of one condition trained on the original
partition (seed 42) and on alternative partitions (splits 7, 13, 99, 2024),
then reports:

* fold-level mean +/- std across every fold-run;
* partition-level out-of-fold metrics (each patient scored once per partition,
  using within-fold rank scores so cross-model calibration differences do not
  depress the pooled AUC) and their mean +/- std across partitions;
* a non-parametric bootstrap 95% CI on the fold-level balanced accuracy.

Usage::

    python scripts/repeated_cv_analysis.py --tags e15_bin_cnn_s42 r7_bin_s42 r13_bin_s42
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

from cadica.config import N_SPLITS, RESULTS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tags", nargs="+", required=True)
    parser.add_argument(
        "--label",
        default="condition",
        help="Name used for the output files.",
    )
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_predictions(run_tag: str) -> list[pd.DataFrame]:
    tables = []
    for fold in range(1, N_SPLITS + 1):
        path = RESULTS_DIR / f"{run_tag}_patient_predictions_fold_{fold}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing predictions: {path}")
        table = pd.read_csv(path)
        table["fold"] = fold
        table["run_tag"] = run_tag
        tables.append(table)
    return tables


def fold_metrics(tables: list[pd.DataFrame]) -> list[dict[str, float]]:
    rows = []
    for table in tables:
        actual = table["actual"].astype(int).to_numpy()
        predicted = table["predicted"].astype(int).to_numpy()
        score = table["p_>70%"].astype(float).to_numpy()
        rows.append(
            {
                "fold": int(table["fold"].iloc[0]),
                "patients": len(table),
                "accuracy": accuracy_score(actual, predicted),
                "balanced_accuracy": balanced_accuracy_score(actual, predicted),
                "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
                "auc_obstructive": roc_auc_score(actual, score),
                "recall_non_obstructive": float((predicted[actual == 0] == 0).mean()),
                "recall_obstructive": float((predicted[actual == 1] == 1).mean()),
            }
        )
    return rows


def partition_oof_metrics(tables: list[pd.DataFrame]) -> dict[str, float]:
    combined = pd.concat(tables, ignore_index=True)
    actual = combined["actual"].astype(int).to_numpy()
    predicted = combined["predicted"].astype(int).to_numpy()
    # Rank within each fold so five independently calibrated models share a scale.
    ranks = combined.groupby("fold")["p_>70%"].rank(pct=True).to_numpy()
    return {
        "patients": len(combined),
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, average="macro", zero_division=0),
        "auc_rank_pooled": roc_auc_score(actual, ranks),
        "recall_non_obstructive": float((predicted[actual == 0] == 0).mean()),
        "recall_obstructive": float((predicted[actual == 1] == 1).mean()),
    }


def bootstrap_ci(values: list[float], n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    draws = rng.choice(array, size=(n_boot, len(array)), replace=True).mean(axis=1)
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _oof_arrays(
    table: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    table = table.sort_values("patient_id", kind="mergesort").reset_index(drop=True)
    patients = table["patient_id"].to_numpy()
    actual = table["actual"].astype(int).to_numpy()
    predicted = table["predicted"].astype(int).to_numpy()
    ranks = table.groupby("fold")["p_>70%"].rank(pct=True).to_numpy()
    return patients, actual, predicted, ranks


def _bootstrap_metrics(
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


def partition_patient_bootstrap_ci(
    tables: list[pd.DataFrame],
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, list[float]]:
    """Bootstrap the same patients across every partition, then average.

    Partitions are repeated cross-validation on the same cohort, so a patient
    resampled in one partition is resampled in all of them (a single patient
    index draw per replicate, aligned by ``patient_id``). This captures
    patient-sampling uncertainty conditional on the observed partitions; it is
    reported alongside the across-partition std rather than replacing it.
    Replicates in which a resampled partition has only one class are skipped.
    """
    arrays = [_oof_arrays(table) for table in tables]
    reference_patients = arrays[0][0]
    for patients, *_ in arrays[1:]:
        if not np.array_equal(patients, reference_patients):
            raise ValueError("Partitions must contain the same patients")
    n_patients = len(reference_patients)
    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "auc_rank_pooled",
        "recall_non_obstructive",
        "recall_obstructive",
    ]
    draws: dict[str, list[float]] = {name: [] for name in metric_names}
    attempts = 0
    max_attempts = max(n_boot * 5, n_boot + 100)
    while len(draws["accuracy"]) < n_boot and attempts < max_attempts:
        attempts += 1
        idx = rng.integers(0, n_patients, size=n_patients)
        per_partition: dict[str, list[float]] = {name: [] for name in metric_names}
        valid = True
        for _, actual, predicted, ranks in arrays:
            values = _bootstrap_metrics(actual[idx], predicted[idx], ranks[idx])
            if values is None:
                valid = False
                break
            for name in metric_names:
                per_partition[name].append(values[name])
        if valid:
            for name in metric_names:
                draws[name].append(float(np.mean(per_partition[name])))
    return {
        name: [
            float(np.percentile(draws[name], 2.5)),
            float(np.percentile(draws[name], 97.5)),
        ]
        for name in metric_names
    }


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    all_fold_rows: list[dict[str, float]] = []
    partition_rows: list[dict[str, float]] = []
    per_tag_folds: dict[str, list[float]] = {}
    all_tables: list[pd.DataFrame] = []

    for index, run_tag in enumerate(args.tags):
        tables = load_predictions(run_tag)
        all_tables.append(pd.concat(tables, ignore_index=True))
        folds = fold_metrics(tables)
        for row in folds:
            row["run_tag"] = run_tag
            all_fold_rows.append(row)
        part = partition_oof_metrics(tables)
        part["run_tag"] = run_tag
        part["partition"] = index
        partition_rows.append(part)
        per_tag_folds[run_tag] = [row["balanced_accuracy"] for row in folds]

    fold_df = pd.DataFrame(all_fold_rows)
    part_df = pd.DataFrame(partition_rows)

    metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "auc_obstructive",
        "recall_non_obstructive",
        "recall_obstructive",
    ]
    summary = {
        "tags": args.tags,
        "n_partitions": len(args.tags),
        "n_fold_runs": len(fold_df),
        "fold_level": {
            metric: {
                "mean": float(fold_df[metric].mean()),
                "std": float(fold_df[metric].std(ddof=1)),
                "ci95_bootstrap": bootstrap_ci(
                    fold_df[metric].tolist(), args.bootstrap, rng
                ),
            }
            for metric in metrics
        },
        "partition_level": {
            metric: {
                "mean": float(part_df[metric].mean()),
                "std": float(part_df[metric].std(ddof=1))
                if len(part_df) > 1
                else 0.0,
                "values": part_df[metric].round(4).tolist(),
            }
            for metric in [
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "auc_rank_pooled",
                "recall_non_obstructive",
                "recall_obstructive",
            ]
        },
        "partition_level_ci95_patient_bootstrap": partition_patient_bootstrap_ci(
            all_tables, args.bootstrap, rng
        ),
        "per_partition": part_df.to_dict(orient="records"),
    }

    out_path = RESULTS_DIR / f"repeated_cv_{args.label}.json"
    out_path.write_text(json.dumps(summary, indent=2))

    print("=" * 72)
    print(f"REPEATED CV SUMMARY — {args.label}")
    print("=" * 72)
    print(f"Tags: {args.tags}")
    print(f"Partitions: {len(args.tags)} | fold-runs: {len(fold_df)}")
    print("\nFold-level (mean +/- std across all fold-runs; bootstrap 95% CI):")
    for metric in metrics:
        row = summary["fold_level"][metric]
        lo, hi = row["ci95_bootstrap"]
        print(
            f"  {metric:<24} {row['mean']:.4f} +/- {row['std']:.4f} "
            f"[{lo:.4f}, {hi:.4f}]"
        )
    print("\nPartition-level out-of-fold (n=42 per partition):")
    print(part_df.round(3).to_string(index=False))
    print("\nMean +/- std across partitions:")
    for metric, row in summary["partition_level"].items():
        print(f"  {metric:<24} {row['mean']:.4f} +/- {row['std']:.4f}  values={row['values']}")
    print("\nPatient-bootstrap 95% CI for the partition-level mean:")
    for metric, (lo, hi) in summary["partition_level_ci95_patient_bootstrap"].items():
        print(f"  {metric:<24} [{lo:.4f}, {hi:.4f}]")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
