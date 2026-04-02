"""Basic shape tests for data loading and NumPy MLP outputs."""

from __future__ import annotations

import unittest
import warnings

import numpy as np

from src.dataset import load_wine_splits
from src.numpy_mlp import NumpyMLP, train_numpy_experiment


class DatasetShapeTests(unittest.TestCase):
    """Validate dataset and model output shapes."""

    def test_wine_split_shapes(self) -> None:
        dataset = load_wine_splits()

        self.assertEqual(dataset.raw.X_train.shape, (106, 13))
        self.assertEqual(dataset.raw.X_val.shape, (36, 13))
        self.assertEqual(dataset.raw.X_test.shape, (36, 13))
        self.assertEqual(dataset.raw.y_train_one_hot.shape, (106, 3))
        self.assertEqual(dataset.scaled.X_train.shape, dataset.raw.X_train.shape)
        self.assertEqual(dataset.scaled.y_test_one_hot.shape, (36, 3))

    def test_numpy_mlp_probability_shape(self) -> None:
        dataset = load_wine_splits()
        model = NumpyMLP(input_dim=13, hidden_dims=[16], output_dim=3, epochs=1)
        probabilities = model.predict_proba(dataset.scaled.X_val[:5])

        self.assertEqual(probabilities.shape, (5, 3))
        np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(5), atol=1e-7)

    def test_numpy_training_history_length(self) -> None:
        dataset = load_wine_splits()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            result = train_numpy_experiment(
                dataset.scaled,
                architecture="baseline",
                learning_rate=0.01,
                epochs=5,
                batch_size=16,
            )

        self.assertEqual(len(result["history"]["epoch"]), 5)
        self.assertEqual(len(result["history"]["train_loss"]), 5)
        self.assertTrue(1 <= result["history"]["best_epoch"] <= 5)


if __name__ == "__main__":
    unittest.main()
