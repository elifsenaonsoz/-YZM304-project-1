"""Smoke tests for dataset loading and end-to-end output generation."""

from __future__ import annotations

import unittest

from src.dataset import DEFAULT_WINE_CSV, load_wine_dataframe
from src.run_all import PROJECT_ROOT, main as run_all_main


class PipelineSmokeTests(unittest.TestCase):
    """Cover CSV loading, sklearn fallback, and output generation."""

    def test_csv_dataset_loading(self) -> None:
        dataframe, feature_names, target_names, source = load_wine_dataframe()

        self.assertTrue(DEFAULT_WINE_CSV.exists())
        self.assertEqual(source, "csv")
        self.assertEqual(dataframe.shape, (178, 14))
        self.assertEqual(len(feature_names), 13)
        self.assertEqual(target_names, ["class_0", "class_1", "class_2"])
        self.assertIn("target", dataframe.columns)

    def test_fallback_dataset_loading(self) -> None:
        dataframe, feature_names, target_names, source = load_wine_dataframe(
            csv_path=PROJECT_ROOT / "data" / "raw" / "missing_wine.csv"
        )

        self.assertEqual(source, "sklearn")
        self.assertEqual(dataframe.shape, (178, 14))
        self.assertEqual(len(feature_names), 13)
        self.assertEqual(target_names, ["class_0", "class_1", "class_2"])

    def test_run_all_smoke_outputs_exist(self) -> None:
        run_all_main()

        self.assertTrue((PROJECT_ROOT / "outputs" / "tables" / "summary_results.csv").exists())
        self.assertTrue((PROJECT_ROOT / "outputs" / "figures" / "pytorch_scaled_confusion_matrix.png").exists())
        self.assertTrue((PROJECT_ROOT / "outputs" / "reports" / "pytorch_scaled_report.txt").exists())


if __name__ == "__main__":
    unittest.main()
