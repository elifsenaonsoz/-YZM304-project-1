"""scikit-learn backend for multiclass MLP experiments."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from sklearn.neural_network import MLPClassifier

from . import DEFAULT_RANDOM_SEED
from .dataset import DataSplit
from .metrics import accuracy_score, classification_metrics, cross_entropy_loss

SKLEARN_ARCHITECTURES: dict[str, tuple[int, ...]] = {
    "baseline": (16,),
    "wide": (32,),
    "deep": (32, 16),
}


def train_sklearn_experiment(
    data_split: DataSplit,
    architecture: str = "deep",
    learning_rate: float = 0.01,
    epochs: int = 250,
    batch_size: int = 16,
    alpha: float = 1e-4,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, object]:
    """Train an MLPClassifier incrementally to capture epoch-wise history."""

    if architecture not in SKLEARN_ARCHITECTURES:
        raise ValueError(f"Unknown sklearn architecture: {architecture}")

    model = MLPClassifier(
        hidden_layer_sizes=SKLEARN_ARCHITECTURES[architecture],
        activation="relu",
        solver="adam",
        learning_rate="constant",
        learning_rate_init=learning_rate,
        batch_size=batch_size,
        alpha=alpha,
        max_iter=1,
        shuffle=True,
        warm_start=False,
        random_state=random_state,
        tol=0.0,
    )

    classes = np.unique(data_split.y_train)
    history: dict[str, list[float] | int] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "best_epoch": 0,
    }
    best_val_loss = float("inf")
    best_state: tuple[list[np.ndarray], list[np.ndarray]] | None = None

    for epoch in range(1, epochs + 1):
        if epoch == 1:
            model.partial_fit(data_split.X_train, data_split.y_train, classes=classes)
        else:
            model.partial_fit(data_split.X_train, data_split.y_train)

        train_probabilities = model.predict_proba(data_split.X_train)
        val_probabilities = model.predict_proba(data_split.X_val)
        if not (np.isfinite(train_probabilities).all() and np.isfinite(val_probabilities).all()):
            break
        train_predictions = np.argmax(train_probabilities, axis=1)
        val_predictions = np.argmax(val_probabilities, axis=1)

        train_loss = cross_entropy_loss(data_split.y_train_one_hot, train_probabilities)
        val_loss = cross_entropy_loss(data_split.y_val_one_hot, val_probabilities)
        train_accuracy = accuracy_score(data_split.y_train, train_predictions)
        val_accuracy = accuracy_score(data_split.y_val, val_predictions)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            history["best_epoch"] = epoch
            best_state = (deepcopy(model.coefs_), deepcopy(model.intercepts_))

    if best_state is not None:
        model.coefs_ = deepcopy(best_state[0])
        model.intercepts_ = deepcopy(best_state[1])

    test_predictions = model.predict(data_split.X_test)
    test_probabilities = model.predict_proba(data_split.X_test)
    test_metrics = classification_metrics(data_split.y_test, test_predictions, num_classes=data_split.num_classes)
    test_metrics["loss"] = cross_entropy_loss(data_split.y_test_one_hot, test_probabilities)

    return {
        "model": model,
        "history": history,
        "test_predictions": test_predictions,
        "test_probabilities": test_probabilities,
        "test_metrics": test_metrics,
        "hidden_dims": list(SKLEARN_ARCHITECTURES[architecture]),
        "l2_lambda": alpha,
    }
