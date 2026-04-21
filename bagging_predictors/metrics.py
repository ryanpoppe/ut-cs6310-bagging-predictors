"""Small metric helpers used by the experiments."""

from __future__ import annotations

import numpy as np


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return classification accuracy."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have matching shapes")
    return float(np.mean(y_true == y_pred))


def misclassification_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return 1 - accuracy, matching the error-rate view in the bagging paper."""

    return 1.0 - accuracy_score(y_true, y_pred)
