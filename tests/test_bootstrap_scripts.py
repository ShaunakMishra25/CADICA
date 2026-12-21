"""Tests for the repeated-partition bootstrap scripts."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import compare_repeated  # noqa: E402
import repeated_cv_analysis  # noqa: E402


class CountingRng:
    """Deterministic identity-resample RNG that counts index draws."""

    def __init__(self) -> None:
        self.calls = 0

    def integers(self, low: int, high: int, size: int | None = None) -> np.ndarray:
        self.calls += 1
        count = high if size is None else size
        return np.arange(count) % high


def _patient_table(shift: int = 0) -> pd.DataFrame:
    patient_ids = [f"p{i}" for i in range(6)]
    actual = [0, 0, 0, 1, 1, 1]
    predicted = [0, 1, 0, 1, 1, 1]
    scores = np.linspace(0.1, 0.9, 6) + 0.01 * shift
    return pd.DataFrame(
        {
            "patient_id": patient_ids,
            "actual": actual,
            "predicted": predicted,
            "score_rank": scores,
            "fold": [1, 1, 1, 2, 2, 2],
        }
    )


def _fold_predictions(shift: int = 0) -> pd.DataFrame:
    table = _patient_table(shift)
    table["p_>70%"] = table["score_rank"]
    return table


def test_compare_repeated_resamples_patients_once_per_replicate() -> None:
    """Repeated partitions must share the same patient bootstrap indices."""
    rng = CountingRng()
    baseline = [_patient_table(), _patient_table(shift=1)]
    candidate = [_patient_table(shift=2), _patient_table(shift=3)]
    per_metric = compare_repeated.paired_patient_bootstrap_ci(
        baseline, candidate, n_boot=5, rng=rng
    )
    assert rng.calls == 5
    assert set(per_metric) == set(compare_repeated.PARTITION_METRICS)


def test_compare_repeated_aligns_shuffled_patient_order() -> None:
    rng_ordered = CountingRng()
    rng_shuffled = CountingRng()
    baseline = [_patient_table()]
    candidate = [_patient_table(shift=2)]
    shuffled = candidate[0].iloc[::-1].reset_index(drop=True)
    first = compare_repeated.paired_patient_bootstrap_ci(
        baseline, candidate, n_boot=5, rng=rng_ordered
    )
    second = compare_repeated.paired_patient_bootstrap_ci(
        baseline, [shuffled], n_boot=5, rng=rng_shuffled
    )
    for metric in compare_repeated.PARTITION_METRICS:
        assert first[metric] == pytest.approx(second[metric])


def test_compare_repeated_rejects_mismatched_patients() -> None:
    candidate = _patient_table().iloc[:-1]
    with pytest.raises(ValueError, match="different patients"):
        compare_repeated.paired_patient_bootstrap_ci(
            [_patient_table()], [candidate], n_boot=2, rng=CountingRng()
        )


def test_repeated_cv_resamples_patients_once_per_replicate() -> None:
    """Patient-level CIs across partitions share one patient resample."""
    rng = CountingRng()
    tables = [_fold_predictions(), _fold_predictions(shift=1)]
    result = repeated_cv_analysis.partition_patient_bootstrap_ci(
        tables, n_boot=5, rng=rng
    )
    assert rng.calls == 5
    assert "balanced_accuracy" in result


def test_repeated_cv_rejects_mismatched_patients() -> None:
    first = _fold_predictions()
    second = _fold_predictions()
    second.loc[0, "patient_id"] = "other"
    with pytest.raises(ValueError, match="same patients"):
        repeated_cv_analysis.partition_patient_bootstrap_ci(
            [first, second], n_boot=2, rng=CountingRng()
        )
