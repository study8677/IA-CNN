"""Per-class statistics. Undefined rates use zero, absent losses use None."""

from typing import Any

import numpy as np

from .data import CLASSES, Array, labels
from .sampling import cross_entropy


def ratio(a: Array, b: Array) -> Array:
    out = np.zeros_like(a, dtype=float)
    np.divide(a, b, out=out, where=b != 0)
    return out


def calculate_precision(matrix: Array) -> Array:
    if (
        matrix.ndim != 2
        or not matrix.size
        or matrix.shape[0] != matrix.shape[1]
        or matrix.dtype.kind not in "iuf"
        or not np.isfinite(matrix).all()
        or matrix.min() < 0
    ):
        raise ValueError("expected a nonnegative square confusion matrix")
    return ratio(matrix.diagonal(), matrix.sum(axis=0, dtype=float))


def report(y: Array, probs: Array, smoothing: float = 0.1) -> dict[str, Any]:
    y = labels(y)
    if probs.shape != (len(y), CLASSES):
        raise ValueError("expected ten class probabilities per example")
    losses = cross_entropy(y, probs, smoothing)
    predicted = probs.argmax(axis=1)
    cm = np.zeros((CLASSES, CLASSES), dtype=int)
    np.add.at(cm, (y, predicted), 1)
    precision = calculate_precision(cm)
    recall = ratio(cm.diagonal(), cm.sum(axis=1))
    return {
        "accuracy": float(np.mean(y == predicted)),
        "loss": float(cross_entropy(y, probs).mean()),
        "class_entropy": [
            float(losses[y == i].mean()) if np.any(y == i) else None
            for i in range(CLASSES)
        ],
        "confusion": cm.tolist(),
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": ratio(2 * precision * recall, precision + recall).tolist(),
    }
