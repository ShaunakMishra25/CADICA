"""Operating-point analysis for obstructive-disease (`>70%`) prediction.

The patient-level decision comes from an argmax over pooled probabilities, but
``video_max`` takes an elementwise maximum, so the pooled vector does not sum to
one and the argmax is **not** equivalent to thresholding ``p_>70%`` at 0.5. This
module therefore reports two separate things:

* a threshold-free ranking measure (ROC AUC on ``p_>70%``), and
* the sensitivity/specificity of the model's actual decision, read from the stored
  ``predicted`` column.

Nothing here selects a threshold on validation data. Sensitivity at fixed
specificity is *reported*, so a reader can choose an operating point without the
reported numbers being contaminated by that choice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

#: Probability column used as the obstructive-disease score.
TARGET_COLUMN = "p_>70%"

SPECIFICITY_LEVELS = (0.80, 0.90, 0.95)
SENSITIVITY_LEVELS = (0.80, 0.90, 0.95)


def positive_labels(predictions: pd.DataFrame) -> np.ndarray:
    """Return 1 where the patient is obstructive.

    Probability columns are written in class-index order and `>70%` is always last,
    so the positive label is the highest class index present: 2 for the three-class
    task and 1 for the binary task.
    """
    actual = predictions["actual"].astype(int)
    return (actual == actual.max()).astype(int).to_numpy()


def _confusion(target: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    tp = int(((predicted == 1) & (target == 1)).sum())
    tn = int(((predicted == 0) & (target == 0)).sum())
    fp = int(((predicted == 1) & (target == 0)).sum())
    fn = int(((predicted == 0) & (target == 1)).sum())
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "sens_at_operating": sensitivity,
        "spec_at_operating": specificity,
        "balanced_accuracy": float(np.nanmean([sensitivity, specificity])),
        "missed_positives": float(fn),
        "false_positives": float(fp),
    }


def fold_operating_point(predictions: pd.DataFrame) -> dict[str, float]:
    """Operating table for a single fold.

    Per-fold specificity can only take a few values (a fold has ~3 negatives), so
    the ``sensitivity_at_spec_*`` columns are coarse. Use :func:`pooled_operating_point`
    for the readable curve.
    """
    target = positive_labels(predictions)
    scores = predictions[TARGET_COLUMN].astype(float).to_numpy()
    predicted = predictions["predicted"].astype(int).to_numpy()

    if not 0 < target.sum() < len(target):
        raise ValueError("a fold needs both positive and negative patients")

    fpr, tpr, _ = roc_curve(target, scores)
    specificity = 1.0 - fpr

    row: dict[str, float] = {
        "patients": float(len(target)),
        "positives": float(target.sum()),
        "auc": float(roc_auc_score(target, scores)),
    }

    for level in SPECIFICITY_LEVELS:
        ok = specificity >= level
        row[f"sensitivity_at_spec_{level:.2f}"] = (
            float(tpr[ok].max()) if ok.any() else float("nan")
        )

    for level in SENSITIVITY_LEVELS:
        ok = tpr >= level
        row[f"specificity_at_sens_{level:.2f}"] = (
            float(specificity[ok].max()) if ok.any() else float("nan")
        )

    row.update(_confusion(target, predicted))
    return row


def pooled_operating_point(tables: list[pd.DataFrame]) -> dict[str, float]:
    """Pool every fold's out-of-fold predictions into one operating table.

    Each patient is still scored by a model that never trained on them, and pooling
    raises the negative count from ~3 per fold to 14 overall. Note that pooling raw
    probabilities from five different models assumes comparable score scales, which
    is not guaranteed, so this estimate is slightly pessimistic relative to the mean
    of per-fold AUCs.
    """
    if not tables:
        raise ValueError("no prediction tables supplied")

    targets = np.concatenate([positive_labels(table) for table in tables])
    scores = np.concatenate(
        [table[TARGET_COLUMN].astype(float).to_numpy() for table in tables]
    )
    predicted = np.concatenate(
        [table["predicted"].astype(int).to_numpy() for table in tables]
    )

    fpr, tpr, _ = roc_curve(targets, scores)
    specificity = 1.0 - fpr

    row: dict[str, float] = {
        "patients": float(len(targets)),
        "negatives": float((targets == 0).sum()),
        "auc": float(roc_auc_score(targets, scores)),
    }

    for level in SPECIFICITY_LEVELS:
        ok = specificity >= level
        row[f"sensitivity_at_spec_{level:.2f}"] = (
            float(tpr[ok].max()) if ok.any() else float("nan")
        )

    for level in SENSITIVITY_LEVELS:
        ok = tpr >= level
        row[f"specificity_at_sens_{level:.2f}"] = (
            float(specificity[ok].max()) if ok.any() else float("nan")
        )

    row.update(_confusion(targets, predicted))
    return row
