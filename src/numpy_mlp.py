"""NumPy implementation of multiclass MLP models."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from . import DEFAULT_RANDOM_SEED
from .dataset import DataSplit
from .metrics import accuracy_score, classification_metrics, cross_entropy_loss

ARCHITECTURES: dict[str, dict[str, object]] = {
    "baseline": {"hidden_dims": [16], "l2_lambda": 0.0},
    "wide": {"hidden_dims": [32], "l2_lambda": 0.0},
    "deep": {"hidden_dims": [32, 16], "l2_lambda": 0.0},
    "regularized": {"hidden_dims": [32, 16], "l2_lambda": 1e-3},
}


class NumpyMLP:
    """A simple ReLU MLP with softmax output trained by mini-batch SGD."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        output_dim: int,
        learning_rate: float = 0.01,
        epochs: int = 250,
        batch_size: int = 16,
        l2_lambda: float = 0.0,
        gradient_clip_value: float = 5.0,
        random_state: int = DEFAULT_RANDOM_SEED,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dims = list(hidden_dims)
        self.output_dim = output_dim
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2_lambda = l2_lambda
        self.gradient_clip_value = gradient_clip_value
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        """Initialize weights conservatively to avoid unstable logits."""

        layer_sizes = [self.input_dim, *self.hidden_dims, self.output_dim]
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:], strict=True):
            weight = self.rng.standard_normal((fan_in, fan_out)) * np.sqrt(1.0 / fan_in)
            bias = np.zeros((1, fan_out), dtype=np.float64)
            self.weights.append(weight.astype(np.float64))
            self.biases.append(bias)

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        """Apply ReLU activation."""

        return np.maximum(0.0, x)

    @staticmethod
    def _relu_derivative(x: np.ndarray) -> np.ndarray:
        """Derivative of ReLU activation."""

        return (x > 0.0).astype(np.float64)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        """Compute stable softmax probabilities."""

        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """Run forward propagation and keep intermediate activations."""

        activations = [X]
        pre_activations: list[np.ndarray] = []
        current = X

        for weight, bias in zip(self.weights[:-1], self.biases[:-1], strict=True):
            z = current @ weight + bias
            current = self._relu(z)
            pre_activations.append(z)
            activations.append(current)

        logits = current @ self.weights[-1] + self.biases[-1]
        probabilities = self._softmax(logits)
        pre_activations.append(logits)
        activations.append(probabilities)
        return probabilities, activations, pre_activations

    def _compute_loss(self, y_true_one_hot: np.ndarray, probabilities: np.ndarray) -> float:
        """Compute cross-entropy with optional L2 penalty."""

        base_loss = cross_entropy_loss(y_true_one_hot, probabilities)
        l2_penalty = 0.5 * self.l2_lambda * sum(np.sum(weight * weight) for weight in self.weights)
        return float(base_loss + l2_penalty)

    def _backward(
        self,
        activations: list[np.ndarray],
        pre_activations: list[np.ndarray],
        y_true_one_hot: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Run backpropagation and return gradients."""

        batch_size = y_true_one_hot.shape[0]
        gradients_w = [np.zeros_like(weight) for weight in self.weights]
        gradients_b = [np.zeros_like(bias) for bias in self.biases]

        delta = (activations[-1] - y_true_one_hot) / batch_size
        gradients_w[-1] = activations[-2].T @ delta + self.l2_lambda * self.weights[-1]
        gradients_b[-1] = np.sum(delta, axis=0, keepdims=True)

        for layer_index in range(len(self.hidden_dims) - 1, -1, -1):
            delta = (delta @ self.weights[layer_index + 1].T) * self._relu_derivative(pre_activations[layer_index])
            gradients_w[layer_index] = activations[layer_index].T @ delta + self.l2_lambda * self.weights[layer_index]
            gradients_b[layer_index] = np.sum(delta, axis=0, keepdims=True)

        return gradients_w, gradients_b

    def _update_parameters(
        self,
        gradients_w: list[np.ndarray],
        gradients_b: list[np.ndarray],
    ) -> None:
        """Apply SGD updates."""

        for index in range(len(self.weights)):
            gradient_w = np.clip(gradients_w[index], -self.gradient_clip_value, self.gradient_clip_value)
            gradient_b = np.clip(gradients_b[index], -self.gradient_clip_value, self.gradient_clip_value)
            self.weights[index] -= self.learning_rate * gradient_w
            self.biases[index] -= self.learning_rate * gradient_b
            self.weights[index] = np.clip(self.weights[index], -10.0, 10.0)

    def fit(
        self,
        X_train: np.ndarray,
        y_train_one_hot: np.ndarray,
        y_train_labels: np.ndarray,
        X_val: np.ndarray,
        y_val_one_hot: np.ndarray,
        y_val_labels: np.ndarray,
    ) -> dict[str, list[float] | int]:
        """Train the model and return epoch-wise history."""

        history: dict[str, list[float] | int] = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_accuracy": [],
            "val_accuracy": [],
            "best_epoch": 0,
        }

        best_val_loss = float("inf")
        best_state = deepcopy((self.weights, self.biases))

        num_samples = X_train.shape[0]
        for epoch in range(1, self.epochs + 1):
            permutation = self.rng.permutation(num_samples)
            X_shuffled = X_train[permutation]
            y_shuffled = y_train_one_hot[permutation]

            for batch_start in range(0, num_samples, self.batch_size):
                batch_end = batch_start + self.batch_size
                X_batch = X_shuffled[batch_start:batch_end]
                y_batch = y_shuffled[batch_start:batch_end]

                probabilities, activations, pre_activations = self.forward(X_batch)
                gradients_w, gradients_b = self._backward(activations, pre_activations, y_batch)
                self._update_parameters(gradients_w, gradients_b)

            train_probabilities = self.predict_proba(X_train)
            val_probabilities = self.predict_proba(X_val)
            if not (np.isfinite(train_probabilities).all() and np.isfinite(val_probabilities).all()):
                break
            train_predictions = np.argmax(train_probabilities, axis=1)
            val_predictions = np.argmax(val_probabilities, axis=1)
            train_loss = self._compute_loss(y_train_one_hot, train_probabilities)
            val_loss = self._compute_loss(y_val_one_hot, val_probabilities)
            train_accuracy = accuracy_score(y_train_labels, train_predictions)
            val_accuracy = accuracy_score(y_val_labels, val_predictions)

            history["epoch"].append(epoch)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_accuracy"].append(train_accuracy)
            history["val_accuracy"].append(val_accuracy)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                history["best_epoch"] = epoch
                best_state = deepcopy((self.weights, self.biases))

        self.weights, self.biases = deepcopy(best_state)
        return history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""

        probabilities, _, _ = self.forward(X)
        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""

        return np.argmax(self.predict_proba(X), axis=1)


def train_numpy_experiment(
    data_split: DataSplit,
    architecture: str,
    learning_rate: float,
    epochs: int,
    batch_size: int,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, object]:
    """Train a configured NumPy experiment and return standardized outputs."""

    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unknown NumPy architecture: {architecture}")

    config = ARCHITECTURES[architecture]
    model = NumpyMLP(
        input_dim=data_split.input_dim,
        hidden_dims=list(config["hidden_dims"]),
        output_dim=data_split.num_classes,
        learning_rate=learning_rate,
        epochs=epochs,
        batch_size=batch_size,
        l2_lambda=float(config["l2_lambda"]),
        random_state=random_state,
    )
    history = model.fit(
        data_split.X_train,
        data_split.y_train_one_hot,
        data_split.y_train,
        data_split.X_val,
        data_split.y_val_one_hot,
        data_split.y_val,
    )

    train_predictions = model.predict(data_split.X_train)
    val_predictions = model.predict(data_split.X_val)
    test_predictions = model.predict(data_split.X_test)
    test_probabilities = model.predict_proba(data_split.X_test)

    test_metrics = classification_metrics(data_split.y_test, test_predictions, num_classes=data_split.num_classes)
    test_metrics["loss"] = cross_entropy_loss(data_split.y_test_one_hot, test_probabilities)

    return {
        "model": model,
        "history": history,
        "train_predictions": train_predictions,
        "val_predictions": val_predictions,
        "test_predictions": test_predictions,
        "test_probabilities": test_probabilities,
        "test_metrics": test_metrics,
        "hidden_dims": list(config["hidden_dims"]),
        "l2_lambda": float(config["l2_lambda"]),
    }
