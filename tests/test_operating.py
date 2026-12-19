"""Tests for the operating-point analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cadica.operating import (
    fold_operating_point,
    pooled_operating_point,
    positive_labels,
)


def table(actual: list[int], scores: list[float], predicted: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": [f"p{i}" for i in range(len(actual))],
            "actual": actual,
            "predicted": predicted,
            "p_<=70%": [1.0 - s for s in scores],
            "p_>70%": scores,
        }
    )


def test_positive_labels_use_the_highest_class_index() -> None:
    binary = table([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert positive_labels(binary).tolist() == [0, 0, 1, 1]

    three_class = pd.DataFrame(
        {
            "actual": [0, 1, 2, 2],
            "predicted": [0, 1, 2, 2],
            "p_<20%": [0.8, 0.1, 0.0, 0.0],
            "p_20-50%": [0.2, 0.8, 0.1, 0.2],
            "p_>70%": [0.0, 0.1, 0.9, 0.8],
        }
    )
    assert positive_labels(three_class).tolist() == [0, 0, 1, 1]


def test_operating_point_reads_the_stored_decision_not_a_0_5_threshold() -> None:
    """video_max breaks normalisation, so argmax != thresholding at 0.5.

    Here p(>70%) is below 0.5 for the last patient, yet the stored prediction is
    positive. The operating point must follow the stored prediction.
    """
    data = table(
        actual=[0, 0, 1, 1],
        scores=[0.2, 0.6, 0.7, 0.45],
        predicted=[0, 1, 1, 1],
    )

    row = fold_operating_point(data)

    assert row["sens_at_operating"] == pytest.approx(1.0)
    assert row["spec_at_operating"] == pytest.approx(0.5)
    assert row["balanced_accuracy"] == pytest.approx(0.75)


def test_operating_point_rejects_single_class_fold() -> None:
    data = table(actual=[1, 1], scores=[0.7, 0.8], predicted=[1, 1])
    with pytest.raises(ValueError):
        fold_operating_point(data)


def test_perfect_ranking_has_unit_auc_and_high_sensitivity() -> None:
    data = table(
        actual=[0, 0, 1, 1],
        scores=[0.05, 0.15, 0.85, 0.95],
        predicted=[0, 0, 1, 1],
    )

    row = fold_operating_point(data)

    assert row["auc"] == pytest.approx(1.0)
    assert row["sensitivity_at_spec_0.90"] == pytest.approx(1.0)
    assert row["specificity_at_sens_0.90"] == pytest.approx(1.0)


def test_pooled_operating_point_counts_every_patient() -> None:
    fold_one = table(actual=[0, 1], scores=[0.2, 0.9], predicted=[0, 1])
    fold_two = table(actual=[0, 1], scores=[0.3, 0.8], predicted=[0, 1])

    row = pooled_operating_point([fold_one, fold_two])

    assert row["patients"] == 4
    assert row["negatives"] == 2
    assert row["auc"] == pytest.approx(1.0)
    assert row["sens_at_operating"] == pytest.approx(1.0)
    assert row["spec_at_operating"] == pytest.approx(1.0)


def test_pooled_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        pooled_operating_point([])


def test_sensitivity_at_fixed_specificity_is_monotone_in_threshold() -> None:
    rng = np.random.default_rng(0)
    actual = np.array([0] * 20 + [1] * 30)
    scores = np.concatenate([rng.normal(0.3, 0.15, 20), rng.normal(0.6, 0.15, 30)])

    data = table(actual.tolist(), scores.tolist(), (scores > 0.45).astype(int).tolist())
    row = fold_operating_point(data)

    assert (
        row["sensitivity_at_spec_0.80"]
        >= row["sensitivity_at_spec_0.90"]
        >= row["sensitivity_at_spec_0.95"]
    )
