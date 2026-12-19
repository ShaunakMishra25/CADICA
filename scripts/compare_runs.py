"""Paired per-fold comparison between two run tags on the same partition.

Computes a patient-level metric for each fold from saved predictions, then the
paired difference ``candidate - baseline``, a bootstrap 95% CI over folds, and
the number of folds won. This is the same evidence rule used in the
experiment log; with five folds the CI is deliberately coarse.

Usage::

    python scripts/compare_runs.py --baseline e15_bin_cnn_s42 --candidate e19_w2_s42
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

METRICS = {
    "balanced_accuracy": lambda y, p, s: balanced_accuracy_score(y, p),
    "accuracy": lambda y, p, s: accuracy_score(y, p),
    "macro_f1": lambda y, p, s: f1_score(y, p, average="macro", zero_division=0),
    "auc_obstructive": lambda y, p, s: roc_auc_score(y, s),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--metric", choices=sorted(METRICS), default="balanced_accuracy")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def per_fold(run_tag: str, metric: str) -> list[float]:
    values = []
    for fold in range(1, N_SPLITS + 1):
        path = RESULTS_DIR / f"{run_tag}_patient_predictions_fold_{fold}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        table = pd.read_csv(path)
        actual = table["actual"].astype(int).to_numpy()
        predicted = table["predicted"].astype(int).to_numpy()
        score = table["p_>70%"].astype(float).to_numpy()
        values.append(float(METRICS[metric](actual, predicted, score)))
    return values


def main() -> None:
    args = parse_args()
    base = np.asarray(per_fold(args.baseline, args.metric))
    cand = np.asarray(per_fold(args.candidate, args.metric))
    diff = cand - base
    rng = np.random.default_rng(args.seed)
    draws = rng.choice(diff, size=(args.bootstrap, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    result = {
        "metric": args.metric,
        "baseline": args.baseline,
        "candidate": args.candidate,
        "baseline_values": base.round(4).tolist(),
        "candidate_values": cand.round(4).tolist(),
        "baseline_mean": float(base.mean()),
        "candidate_mean": float(cand.mean()),
        "delta_mean": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "folds_won": int((diff > 0).sum()),
        "n_folds": len(diff),
    }
    out_path = RESULTS_DIR / f"compare_{args.baseline}_vs_{args.candidate}_{args.metric}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
