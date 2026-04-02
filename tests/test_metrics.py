"""Unit tests for custom metric helpers."""

from __future__ import annotations

import unittest

import numpy as np

from src.metrics import accuracy_score, classification_metrics, confusion_matrix, cross_entropy_loss, macro_precision_recall_f1


class MetricsTests(unittest.TestCase):
    """Verify metric values on a small handcrafted example."""

    def test_confusion_matrix_and_macro_metrics(self) -> None:
        y_true = np.array([0, 1, 2, 2])
        y_pred = np.array([0, 2, 2, 2])

        expected_confusion = np.array(
            [
                [1, 0, 0],
                [0, 0, 1],
                [0, 0, 2],
            ]
        )

        np.testing.assert_array_equal(confusion_matrix(y_true, y_pred), expected_confusion)
        self.assertAlmostEqual(accuracy_score(y_true, y_pred), 0.75)

        precision, recall, f1 = macro_precision_recall_f1(y_true, y_pred)
        self.assertAlmostEqual(precision, (1.0 + 0.0 + (2.0 / 3.0)) / 3.0)
        self.assertAlmostEqual(recall, (1.0 + 0.0 + 1.0) / 3.0)
        self.assertAlmostEqual(f1, (1.0 + 0.0 + 0.8) / 3.0)

    def test_cross_entropy_and_bundle(self) -> None:
        y_true = np.array([0, 1])
        probabilities = np.array(
            [
                [0.8, 0.1, 0.1],
                [0.2, 0.7, 0.1],
            ]
        )
        loss = cross_entropy_loss(y_true, probabilities)
        self.assertAlmostEqual(loss, float((-np.log(0.8) - np.log(0.7)) / 2.0))

        metrics = classification_metrics(np.array([0, 1, 2]), np.array([0, 1, 1]), num_classes=3)
        self.assertIn("accuracy", metrics)
        self.assertIn("confusion_matrix", metrics)
        self.assertEqual(metrics["confusion_matrix"].shape, (3, 3))


if __name__ == "__main__":
    unittest.main()
