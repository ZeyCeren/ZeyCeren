import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from labelcheck import FEATURES, features, sample

ROOT = Path(__file__).resolve().parent


class LabelCheckTests(unittest.TestCase):
    def test_data_is_repeatable_and_features_are_finite(self):
        a = features(sample(1, 1, False))
        np.testing.assert_array_equal(a, features(sample(1, 1, False)))
        self.assertEqual(len(a), len(FEATURES))
        self.assertTrue(np.isfinite(a).all())

    def test_train_and_test_designs_do_not_overlap(self):
        report = json.loads((ROOT / "artifacts/metrics.json").read_text())
        self.assertTrue(set(report["training_designs"]).isdisjoint(report["test_designs"]))
        for method in ("logistic_regression", "laplacian_threshold"):
            self.assertEqual(sum(map(sum, report[method]["confusion_matrix_rows_true_columns_pred"])),
                             report["test_images"])

    def test_cli_predicts_the_two_demo_images(self):
        for name in ("sharp", "blurred"):
            result = subprocess.check_output(
                [sys.executable, "labelcheck.py", "predict", f"examples/{name}.png"], cwd=ROOT
            )
            self.assertEqual(json.loads(result)["prediction"], name)


if __name__ == "__main__":
    unittest.main()
