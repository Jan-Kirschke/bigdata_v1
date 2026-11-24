"""Phase 4: Cost-aware EFC evaluation metrics, confusion matrices, and threshold sweeps."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from ..clean_split.manifest import CLASSES

OTHER_INDEX = CLASSES.index("other")  # 3
OUTERWEAR_INDICES = tuple(i for i in range(len(CLASSES)) if i != OTHER_INDEX)
DEFAULT_THRESHOLDS = [0.25, 0.35, 0.45, 0.50, 0.60, 0.70, 0.80, 0.90]


def predict_with_other_threshold(probs: np.ndarray, other_threshold: float = 0.50) -> np.ndarray:
    """Predicts `other` only when P(other) >= other_threshold; otherwise picks top outerwear class.

    Higher `other_threshold` protects outerwear recall (fewer customer complaints) at the cost of
    more `other` items routed to the care line (~3 min each).
    """
    outerwear_best = np.argmax(probs[:, OUTERWEAR_INDICES], axis=1)
    is_other = probs[:, OTHER_INDEX] >= other_threshold
    return np.where(is_other, OTHER_INDEX, outerwear_best)


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    other_threshold: float = 0.50,
    minutes_per_fp: int = 3,
) -> dict[str, Any]:
    y_pred = predict_with_other_threshold(probs, other_threshold=other_threshold)
    labels_idx = list(range(len(CLASSES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    recalls = recall_score(y_true, y_pred, labels=labels_idx, average=None, zero_division=0)
    f1s = f1_score(y_true, y_pred, labels=labels_idx, average=None, zero_division=0)

    true_outerwear = y_true != OTHER_INDEX
    pred_outerwear = y_pred != OTHER_INDEX
    tp_out = int(np.sum(true_outerwear & pred_outerwear))
    fn_out = int(np.sum(true_outerwear & ~pred_outerwear))
    fp_other = int(np.sum(~true_outerwear & pred_outerwear))
    tn_other = int(np.sum(~true_outerwear & ~pred_outerwear))

    outerwear_recall = tp_out / max(1, tp_out + fn_out)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels_idx, average="macro", zero_division=0)), 4),
        "outerwear_recall": round(float(outerwear_recall), 4),
        "per_class_recall": {cls: round(float(recalls[i]), 4) for i, cls in enumerate(CLASSES)},
        "per_class_f1": {cls: round(float(f1s[i]), 4) for i, cls in enumerate(CLASSES)},
        "false_negatives_outerwear": fn_out,
        "false_positives_other": fp_other,
        "wasted_care_minutes": fp_other * minutes_per_fp,
        "confusion_matrix": cm.tolist(),
        "binary_confusion_matrix": [[tp_out, fn_out], [fp_other, tn_other]],
    }


def sweep_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: list[float] | None = None,
) -> list[dict[str, Any]]:
    grid = thresholds or DEFAULT_THRESHOLDS
    rows: list[dict[str, Any]] = []
    for t in grid:
        m = evaluate_predictions(y_true, probs, other_threshold=t)
        rows.append(
            {
                "threshold": round(float(t), 2),
                "macro_f1": m["macro_f1"],
                "outerwear_recall": m["outerwear_recall"],
                "hoodie_recall": m["per_class_recall"]["hoodie"],
                "false_negatives_outerwear": m["false_negatives_outerwear"],
                "wasted_care_minutes": m["wasted_care_minutes"],
            }
        )
    return rows
