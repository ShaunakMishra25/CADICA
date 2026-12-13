"""Tests for patient-level pooling of frame probabilities."""

from __future__ import annotations

import numpy as np
import pytest

from cadica.evaluation import AGGREGATION_MODES, aggregate_frame_probabilities


def frames(rows: list[list[float]]) -> np.ndarray:
    return np.asarray(rows, dtype=np.float64)


def test_patient_mean_averages_every_frame() -> None:
    by_video = {
        "v1": frames([[1.0, 0.0, 0.0]]),
        "v2": frames([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
    }

    out = aggregate_frame_probabilities(by_video, mode="patient_mean")

    assert out == pytest.approx([1 / 3, 0.0, 2 / 3])


def test_video_mean_weights_videos_equally() -> None:
    by_video = {
        "v1": frames([[1.0, 0.0, 0.0]]),
        "v2": frames([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
    }

    out = aggregate_frame_probabilities(by_video, mode="video_mean")

    assert out == pytest.approx([0.5, 0.0, 0.5])


def test_video_max_keeps_the_most_diseased_video() -> None:
    by_video = {
        "healthy": frames([[0.6, 0.3, 0.1], [0.7, 0.2, 0.1]]),
        "diseased": frames([[0.05, 0.05, 0.9]]),
    }

    out = aggregate_frame_probabilities(by_video, mode="video_max")

    assert out.argmax() == 2
    assert out == pytest.approx([0.65, 0.25, 0.9])


def test_video_mean_dilutes_the_diseased_video() -> None:
    by_video = {
        "healthy": frames([[0.6, 0.3, 0.1], [0.7, 0.2, 0.1]]),
        "diseased": frames([[0.05, 0.05, 0.9]]),
    }

    out = aggregate_frame_probabilities(by_video, mode="video_mean")

    assert out == pytest.approx([0.35, 0.15, 0.5])


def test_single_video_modes_coincide() -> None:
    by_video = {"v1": frames([[0.2, 0.5, 0.3], [0.1, 0.6, 0.3]])}

    for mode in AGGREGATION_MODES:
        assert aggregate_frame_probabilities(by_video, mode) == pytest.approx(
            [0.15, 0.55, 0.30]
        )


def test_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError):
        aggregate_frame_probabilities({"v1": frames([[1.0, 0.0, 0.0]])}, mode="max")


def test_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        aggregate_frame_probabilities({}, mode="video_max")
