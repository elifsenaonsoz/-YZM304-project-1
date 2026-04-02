"""Run all experiments for the YZM304 wine classification project."""

from __future__ import annotations

import warnings
from pathlib import Path

from . import DEFAULT_RANDOM_SEED
from .dataset import PreparedDataset, load_wine_splits
from .numpy_mlp import train_numpy_experiment
from .pytorch_backend import train_pytorch_experiment
from .reporting import (
    ensure_output_dirs,
    save_confusion_matrix_csv,
    save_confusion_matrix_figure,
    save_history_csv,
    save_summary_table,
    save_text_report,
    save_training_curves,
)
from .sklearn_backend import train_sklearn_experiment

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _select_split(dataset: PreparedDataset, preprocessing: str):
    """Return the requested preprocessing scenario."""

    if preprocessing == "raw":
        return dataset.raw
    if preprocessing == "scaled":
        return dataset.scaled
    raise ValueError(f"Unknown preprocessing scenario: {preprocessing}")


def _persist_experiment_outputs(
    output_dirs: dict[str, Path],
    experiment_name: str,
    backend: str,
    architecture: str,
    preprocessing: str,
    result: dict[str, object],
    split_ratio: str,
    random_seed: int,
    class_names: list[str],
    config: dict[str, object],
) -> dict[str, object]:
    """Write all files for a single experiment and return a summary row."""

    history = result["history"]
    test_metrics = result["test_metrics"]

    save_history_csv(history, output_dirs["tables"] / f"{experiment_name}_history.csv")
    save_confusion_matrix_csv(
        test_metrics["confusion_matrix"],
        class_names,
        output_dirs["tables"] / f"{experiment_name}_confusion_matrix.csv",
    )
    save_confusion_matrix_figure(
        test_metrics["confusion_matrix"],
        class_names,
        title=f"{backend.upper()} | {architecture} | {preprocessing} | Confusion Matrix",
        output_path=output_dirs["figures"] / f"{experiment_name}_confusion_matrix.png",
    )
    save_training_curves(
        history,
        title=f"{backend.upper()} | {architecture} | {preprocessing}",
        output_path=output_dirs["figures"] / f"{experiment_name}_curves.png",
    )
    save_text_report(
        experiment_name=experiment_name,
        backend=backend,
        architecture=architecture,
        preprocessing=preprocessing,
        history=history,
        test_metrics=test_metrics,
        config=config,
        output_path=output_dirs["reports"] / f"{experiment_name}_report.txt",
    )

    hidden_dims = result.get("hidden_dims", [])
    return {
        "experiment_name": experiment_name,
        "backend": backend,
        "architecture": architecture,
        "preprocessing": preprocessing,
        "hidden_dims": "-".join(str(dim) for dim in hidden_dims) if hidden_dims else "n/a",
        "l2_lambda": result.get("l2_lambda", 0.0),
        "best_epoch": history["best_epoch"],
        "test_loss": float(test_metrics["loss"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_precision_macro": float(test_metrics["precision_macro"]),
        "test_recall_macro": float(test_metrics["recall_macro"]),
        "test_f1_macro": float(test_metrics["f1_macro"]),
        "random_seed": random_seed,
        "split_ratio": split_ratio,
    }


def main() -> None:
    """Run all required experiments and save output files."""

    dataset = load_wine_splits(random_state=DEFAULT_RANDOM_SEED, test_size=0.2, val_size=0.2)
    output_dirs = ensure_output_dirs(PROJECT_ROOT)

    experiments = [
        {
            "name": "numpy_baseline_raw",
            "backend": "numpy",
            "architecture": "baseline",
            "preprocessing": "raw",
            "runner": train_numpy_experiment,
            "config": {"learning_rate": 0.0001, "epochs": 300, "batch_size": 16},
        },
        {
            "name": "numpy_baseline_scaled",
            "backend": "numpy",
            "architecture": "baseline",
            "preprocessing": "scaled",
            "runner": train_numpy_experiment,
            "config": {"learning_rate": 0.01, "epochs": 300, "batch_size": 16},
        },
        {
            "name": "numpy_wide_scaled",
            "backend": "numpy",
            "architecture": "wide",
            "preprocessing": "scaled",
            "runner": train_numpy_experiment,
            "config": {"learning_rate": 0.01, "epochs": 300, "batch_size": 16},
        },
        {
            "name": "numpy_deep_scaled",
            "backend": "numpy",
            "architecture": "deep",
            "preprocessing": "scaled",
            "runner": train_numpy_experiment,
            "config": {"learning_rate": 0.01, "epochs": 350, "batch_size": 16},
        },
        {
            "name": "numpy_deep_scaled_l2",
            "backend": "numpy",
            "architecture": "regularized",
            "preprocessing": "scaled",
            "runner": train_numpy_experiment,
            "config": {"learning_rate": 0.01, "epochs": 350, "batch_size": 16},
        },
        {
            "name": "sklearn_scaled",
            "backend": "sklearn",
            "architecture": "deep",
            "preprocessing": "scaled",
            "runner": train_sklearn_experiment,
            "config": {"learning_rate": 0.001, "epochs": 300, "batch_size": 16, "alpha": 1e-4},
        },
        {
            "name": "pytorch_scaled",
            "backend": "pytorch",
            "architecture": "deep",
            "preprocessing": "scaled",
            "runner": train_pytorch_experiment,
            "config": {"learning_rate": 0.01, "epochs": 300, "batch_size": 16, "weight_decay": 1e-4},
        },
    ]

    summary_rows: list[dict[str, object]] = []
    split_ratio = "train=0.60,val=0.20,test=0.20"

    for experiment in experiments:
        split = _select_split(dataset, experiment["preprocessing"])
        runner = experiment["runner"]
        run_kwargs = dict(experiment["config"])
        run_kwargs["random_state"] = DEFAULT_RANDOM_SEED

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            result = runner(split, architecture=experiment["architecture"], **run_kwargs)
        summary_rows.append(
            _persist_experiment_outputs(
                output_dirs=output_dirs,
                experiment_name=experiment["name"],
                backend=experiment["backend"],
                architecture=experiment["architecture"],
                preprocessing=experiment["preprocessing"],
                result=result,
                split_ratio=split_ratio,
                random_seed=DEFAULT_RANDOM_SEED,
                class_names=split.target_names,
                config={
                    "random_seed": DEFAULT_RANDOM_SEED,
                    "split_ratio": split_ratio,
                    **experiment["config"],
                },
            )
        )

    save_summary_table(summary_rows, output_dirs["tables"] / "summary_results.csv")


if __name__ == "__main__":
    main()
