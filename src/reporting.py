"""Output and reporting helpers for experiment artifacts."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def ensure_output_dirs(project_root: Path) -> dict[str, Path]:
    """Create and return standard output directories."""

    output_root = project_root / "outputs"
    tables_dir = output_root / "tables"
    figures_dir = output_root / "figures"
    reports_dir = output_root / "reports"

    for directory in (output_root, tables_dir, figures_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return {
        "root": output_root,
        "tables": tables_dir,
        "figures": figures_dir,
        "reports": reports_dir,
    }


def save_history_csv(history: dict[str, list[float] | int], output_path: Path) -> None:
    """Save epoch-wise training history as CSV."""

    table = pd.DataFrame(
        {
            "epoch": history["epoch"],
            "train_loss": history["train_loss"],
            "val_loss": history["val_loss"],
            "train_accuracy": history["train_accuracy"],
            "val_accuracy": history["val_accuracy"],
        }
    )
    table.to_csv(output_path, index=False)


def save_confusion_matrix_csv(
    confusion: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    """Save a confusion matrix as a labeled CSV table."""

    labels = [f"true_{label}" for label in class_names]
    columns = [f"pred_{label}" for label in class_names]
    table = pd.DataFrame(confusion, index=labels, columns=columns)
    table.to_csv(output_path)


def save_confusion_matrix_figure(
    confusion: np.ndarray,
    class_names: list[str],
    title: str,
    output_path: Path,
) -> None:
    """Save a confusion matrix heatmap as PNG."""

    matrix = np.asarray(confusion)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)

    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = int(matrix[row_index, column_index])
            color = "white" if value > threshold else "black"
            ax.text(column_index, row_index, str(value), ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_training_curves(
    history: dict[str, list[float] | int],
    title: str,
    output_path: Path,
) -> None:
    """Save loss and accuracy curves for an experiment."""

    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss", linewidth=2)
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_accuracy"], label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, history["val_accuracy"], label="Validation Accuracy", linewidth=2)
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_text_report(
    experiment_name: str,
    backend: str,
    architecture: str,
    preprocessing: str,
    history: dict[str, list[float] | int],
    test_metrics: dict[str, float | np.ndarray],
    config: dict[str, object],
    output_path: Path,
) -> None:
    """Write a plain-text report for one experiment."""

    confusion = np.asarray(test_metrics["confusion_matrix"])
    lines = [
        f"Experiment: {experiment_name}",
        f"Backend: {backend}",
        f"Architecture: {architecture}",
        f"Preprocessing: {preprocessing}",
        f"Best validation epoch: {history['best_epoch']}",
        "",
        "Configuration:",
    ]

    for key, value in config.items():
        lines.append(f"- {key}: {value}")

    lines.extend(
        [
            "",
            "Test Metrics:",
            f"- loss: {float(test_metrics['loss']):.4f}",
            f"- accuracy: {float(test_metrics['accuracy']):.4f}",
            f"- precision_macro: {float(test_metrics['precision_macro']):.4f}",
            f"- recall_macro: {float(test_metrics['recall_macro']):.4f}",
            f"- f1_macro: {float(test_metrics['f1_macro']):.4f}",
            "",
            "Confusion Matrix:",
        ]
    )
    lines.extend(" ".join(map(str, row.tolist())) for row in confusion)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def save_summary_table(summary_rows: list[dict[str, object]], output_path: Path) -> pd.DataFrame:
    """Save the global summary table and return it."""

    table = pd.DataFrame(summary_rows)
    table = table.sort_values(by=["backend", "preprocessing", "architecture"], ignore_index=True)
    table.to_csv(output_path, index=False)
    return table
