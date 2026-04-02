"""PyTorch backend for multiclass MLP experiments."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import DEFAULT_RANDOM_SEED
from .dataset import DataSplit
from .metrics import accuracy_score, classification_metrics, cross_entropy_loss

TORCH_ARCHITECTURES: dict[str, tuple[int, ...]] = {
    "baseline": (16,),
    "wide": (32,),
    "deep": (32, 16),
}


class TorchMLP(nn.Module):
    """Simple configurable MLP for multiclass classification."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...], output_dim: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Forward pass."""

        return self.network(inputs)


def _set_torch_seed(random_state: int) -> None:
    """Set PyTorch-related seeds for reproducibility."""

    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_state)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _evaluate_model(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Return loss, accuracy, and probabilities for a dataset split."""

    model.eval()
    with torch.no_grad():
        inputs = torch.tensor(X, dtype=torch.float32)
        labels = torch.tensor(y, dtype=torch.long)
        logits = model(inputs)
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
        loss = nn.CrossEntropyLoss()(logits, labels).item()
        predictions = np.argmax(probabilities, axis=1)
        accuracy = accuracy_score(y, predictions)
    return float(loss), float(accuracy), probabilities


def train_pytorch_experiment(
    data_split: DataSplit,
    architecture: str = "deep",
    learning_rate: float = 0.01,
    epochs: int = 250,
    batch_size: int = 16,
    weight_decay: float = 1e-4,
    random_state: int = DEFAULT_RANDOM_SEED,
) -> dict[str, object]:
    """Train a PyTorch MLP and collect epoch-wise history."""

    if architecture not in TORCH_ARCHITECTURES:
        raise ValueError(f"Unknown PyTorch architecture: {architecture}")

    _set_torch_seed(random_state)
    model = TorchMLP(data_split.input_dim, TORCH_ARCHITECTURES[architecture], data_split.num_classes)

    train_dataset = TensorDataset(
        torch.tensor(data_split.X_train, dtype=torch.float32),
        torch.tensor(data_split.y_train, dtype=torch.long),
    )
    generator = torch.Generator().manual_seed(random_state)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator)

    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    history: dict[str, list[float] | int] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "best_epoch": 0,
    }
    best_val_loss = float("inf")
    best_state = deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        for features, labels in train_loader:
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        train_loss, train_accuracy, _ = _evaluate_model(model, data_split.X_train, data_split.y_train)
        val_loss, val_accuracy, _ = _evaluate_model(model, data_split.X_val, data_split.y_val)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            history["best_epoch"] = epoch
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_loss, _, test_probabilities = _evaluate_model(model, data_split.X_test, data_split.y_test)
    test_predictions = np.argmax(test_probabilities, axis=1)
    test_metrics = classification_metrics(data_split.y_test, test_predictions, num_classes=data_split.num_classes)
    test_metrics["loss"] = cross_entropy_loss(data_split.y_test_one_hot, test_probabilities)

    return {
        "model": model,
        "history": history,
        "test_predictions": test_predictions,
        "test_probabilities": test_probabilities,
        "test_metrics": test_metrics,
        "hidden_dims": list(TORCH_ARCHITECTURES[architecture]),
        "l2_lambda": weight_decay,
        "raw_test_loss": test_loss,
    }
