"""Patient-level pooling of frame probabilities.

The dataset label is the patient's *maximum* stenosis across all vessels, while
the model scores one frame at a time. How frames are pooled therefore changes
the prediction: averaging every frame of every vessel dilutes the diseased
vessel with healthy ones.

``video_max`` pools within a video first and then takes the elementwise maximum
across videos, which matches "maximum involvement" semantics.
"""

from __future__ import annotations

import numpy as np

#: Supported pooling strategies.
AGGREGATION_MODES = ("patient_mean", "video_mean", "video_max")


def aggregate_frame_probabilities(
    frames_by_video: dict[str, list[np.ndarray]],
    mode: str = "video_max",
) -> np.ndarray:
    """Pool frame-level class probabilities into one patient-level vector.

    Parameters
    ----------
    frames_by_video:
        Mapping of ``video_id`` to the per-frame probability vectors from that
        video. A patient with no video information should be passed under a
        single key.
    mode:
        ``"patient_mean"`` averages all frames (the historical behaviour),
        ``"video_mean"`` averages within each video and then across videos, and
        ``"video_max"`` averages within each video and takes the elementwise
        maximum across videos.
    """
    if mode not in AGGREGATION_MODES:
        raise ValueError(
            f"aggregation must be one of {AGGREGATION_MODES}, got {mode!r}"
        )

    videos = [np.asarray(frames, dtype=np.float64) for frames in frames_by_video.values()]
    if not videos:
        raise ValueError("no frames supplied for aggregation")

    video_means = np.stack([frames.mean(axis=0) for frames in videos])

    if mode == "patient_mean":
        return np.concatenate(videos, axis=0).mean(axis=0)

    if mode == "video_mean":
        return video_means.mean(axis=0)

    return video_means.max(axis=0)
