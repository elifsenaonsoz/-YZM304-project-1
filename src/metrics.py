"""Metrics helpers implemented with NumPy."""

from __future__ import annotations

import numpy as np


def _as_label_array(y: np.ndarray) -> np.ndarray:
    """Normalize label arrays to a flat integer vector."""

    array = np.asarray(y)
    if array.ndim == 2:
        return np.argmax(array, axis=1).astype(int)
    return array.astype(int).ravel()


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int | None = None,
) -> np.ndarray:
    """Compute a multiclass confusion matrix."""

    true_labels = _as_label_array(y_true)
    pred_labels = _as_label_array(y_pred)
    classes = int(
        num_classes
        if num_classes is not None
        else max(true_labels.max(initial=0), pred_labels.max(initial=0)) + 1
    )
    matrix = np.zeros((classes, classes), dtype=int)
    for true_class, predicted_class in zip(true_labels, pred_labels, strict=True):
        matrix[true_class, predicted_class] += 1
    return matrix


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute classification accuracy."""

    true_labels = _as_label_array(y_true)
    pred_labels = _as_label_array(y_pred)
    return float(np.mean(true_labels == pred_labels))


def macro_precision_recall_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int | None = None,
) -> tuple[float, float, float]:
    """Compute macro precision, recall, and F1 scores."""

    matrix = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []

    for class_index in range(matrix.shape[0]):
        true_positive = float(matrix[class_index, class_index])
        false_positive = float(matrix[:, class_index].sum() - true_positive)
        false_negative = float(matrix[class_index, :].sum() - true_positive)

        precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0.0
        recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(f1_scores))


def cross_entropy_loss(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute average multiclass cross-entropy."""

    probs = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1.0)
    if probs.ndim != 2:
        raise ValueError("Probabilities must be a 2D array.")

    if np.asarray(y_true).ndim == 2:
        targets = np.asarray(y_true, dtype=np.float64)
    else:
        labels = _as_label_array(y_true)
        targets = np.zeros_like(probs)
        targets[np.arange(labels.shape[0]), labels] = 1.0

    losses = -np.sum(targets * np.log(probs), axis=1)
    return float(np.mean(losses))


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int | None = None,
) -> dict[str, float | np.ndarray]:
    """Collect standard multiclass classification metrics."""

    precision, recall, f1 = macro_precision_recall_f1(y_true, y_pred, num_classes=num_classes)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "confusion_matrix": confusion_matrix(y_true, y_pred, num_classes=num_classes),
    }
