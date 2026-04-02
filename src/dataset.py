"""Dataset utilities for the YZM304 wine classification project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from . import DEFAULT_RANDOM_SEED

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WINE_CSV = PROJECT_ROOT / "data" / "raw" / "wine.csv"
TARGET_COLUMN = "target"
WINE_TARGET_NAMES = ["class_0", "class_1", "class_2"]


@dataclass
class DataSplit:
    """Container for one preprocessing scenario."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    y_train_one_hot: np.ndarray
    y_val_one_hot: np.ndarray
    y_test_one_hot: np.ndarray
    feature_names: list[str]
    target_names: list[str]

    @property
    def input_dim(self) -> int:
        """Return the number of input features."""

        return int(self.X_train.shape[1])

    @property
    def num_classes(self) -> int:
        """Return the number of output classes."""

        return int(self.y_train_one_hot.shape[1])


@dataclass
class PreparedDataset:
    """Dataset bundle containing both raw and scaled scenarios."""

    raw: DataSplit
    scaled: DataSplit


def load_wine_dataframe(
    csv_path: str | Path | None = None,
) -> tuple[pd.DataFrame, list[str], list[str], str]:
    """Load the wine dataset from CSV when available, otherwise from sklearn."""

    dataset_path = Path(csv_path) if csv_path is not None else DEFAULT_WINE_CSV

    if dataset_path.exists():
        dataframe = pd.read_csv(dataset_path)
        if TARGET_COLUMN not in dataframe.columns:
            raise ValueError(f"Expected '{TARGET_COLUMN}' column in {dataset_path}.")
        feature_names = [column for column in dataframe.columns if column != TARGET_COLUMN]
        return dataframe, feature_names, WINE_TARGET_NAMES.copy(), "csv"

    sklearn_dataset = load_wine(as_frame=True)
    dataframe = sklearn_dataset.frame.copy()
    feature_names = [column for column in dataframe.columns if column != TARGET_COLUMN]
    target_names = [str(name) for name in sklearn_dataset.target_names]
    return dataframe, feature_names, target_names, "sklearn"


def one_hot_encode(y: np.ndarray, num_classes: int | None = None) -> np.ndarray:
    """Convert integer labels into one-hot vectors."""

    labels = np.asarray(y, dtype=int).ravel()
    classes = int(num_classes if num_classes is not None else labels.max() + 1)
    encoded = np.zeros((labels.shape[0], classes), dtype=np.float64)
    encoded[np.arange(labels.shape[0]), labels] = 1.0
    return encoded


def _build_split(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    target_names: list[str],
) -> DataSplit:
    """Build a DataSplit object from arrays."""

    num_classes = len(target_names)
    return DataSplit(
        X_train=X_train.astype(np.float64),
        X_val=X_val.astype(np.float64),
        X_test=X_test.astype(np.float64),
        y_train=y_train.astype(int),
        y_val=y_val.astype(int),
        y_test=y_test.astype(int),
        y_train_one_hot=one_hot_encode(y_train, num_classes),
        y_val_one_hot=one_hot_encode(y_val, num_classes),
        y_test_one_hot=one_hot_encode(y_test, num_classes),
        feature_names=feature_names,
        target_names=target_names,
    )


def load_wine_splits(
    random_state: int = DEFAULT_RANDOM_SEED,
    test_size: float = 0.2,
    val_size: float = 0.2,
    csv_path: str | Path | None = None,
) -> PreparedDataset:
    """Load the wine dataset and create stratified raw/scaled splits."""

    dataframe, feature_names, target_names, _ = load_wine_dataframe(csv_path=csv_path)
    X = dataframe[feature_names].to_numpy(dtype=np.float64)
    y = dataframe[TARGET_COLUMN].to_numpy(dtype=int)

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    adjusted_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=adjusted_val_size,
        random_state=random_state,
        stratify=y_train_val,
    )

    raw_split = _build_split(
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
        feature_names,
        target_names,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    scaled_split = _build_split(
        X_train_scaled,
        X_val_scaled,
        X_test_scaled,
        y_train,
        y_val,
        y_test,
        feature_names,
        target_names,
    )

    return PreparedDataset(raw=raw_split, scaled=scaled_split)
