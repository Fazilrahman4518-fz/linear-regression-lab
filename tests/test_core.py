import json
import tempfile
import unittest
from pathlib import Path

from linear_regression.cli import main
from linear_regression.core import DataValidationError, fit_gradient_descent, load_dataset, mean_absolute_error, r_squared


class LinearRegressionTests(unittest.TestCase):
    def test_gradient_descent_learns_linear_relationship(self):
        features = [[1], [2], [3], [4]]
        targets = [3, 5, 7, 9]
        model = fit_gradient_descent(features, targets, learning_rate=0.05, epochs=2000)
        self.assertAlmostEqual(model.weights[0], 2.0, places=2)
        self.assertAlmostEqual(model.bias, 1.0, places=2)
        self.assertLess(model.loss_history[-1], model.loss_history[0])

    def test_metrics(self):
        self.assertAlmostEqual(mean_absolute_error([1, 2], [1, 4]), 1.0)
        self.assertAlmostEqual(r_squared([1, 2, 3], [1, 2, 3]), 1.0)

    def test_report_contains_named_weights(self):
        report = __import__("linear_regression.core", fromlist=["regression_report"]).regression_report(["x"], [[1], [2], [3]], [2, 4, 6], learning_rate=0.05, epochs=1000)
        self.assertIn("x", report["model"]["weights"])
        self.assertEqual(report["summary"]["samples"], 3)

    def test_invalid_learning_rate_is_rejected(self):
        with self.assertRaises(DataValidationError):
            fit_gradient_descent([[1], [2]], [2, 4], learning_rate=0)

    def test_cli_writes_json(self):
        root = Path(__file__).parents[1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            self.assertEqual(main(["--data", str(root / "examples/housing.csv"), "--epochs", "1500", "--learning-rate", "0.01", "--output", str(output)]), 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["samples"], 10)
            self.assertGreater(report["summary"]["r_squared"], 0.99)

    def test_invalid_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            path.write_text("x,target\nnope,1\n", encoding="utf-8")
            with self.assertRaises(DataValidationError):
                load_dataset(path)


if __name__ == "__main__":
    unittest.main()
