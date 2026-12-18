"""Multivariate linear regression trained with deterministic batch gradient descent."""
from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path


class DataValidationError(ValueError):
    """Raised when regression data or hyperparameters are invalid."""


def load_dataset(path: str | Path, target_column: str = "target") -> tuple[list[str], list[list[float]], list[float]]:
    file_path = Path(path)
    if not file_path.exists():
        raise DataValidationError(f"input file does not exist: {file_path}")
    with file_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or target_column not in reader.fieldnames:
            raise DataValidationError(f"CSV must contain a '{target_column}' column")
        feature_names = [name for name in reader.fieldnames if name != target_column]
        if not feature_names:
            raise DataValidationError("at least one feature column is required")
        features: list[list[float]] = []
        targets: list[float] = []
        for line_number, row in enumerate(reader, start=2):
            try:
                values = [float((row[name] or "").strip()) for name in feature_names]
                target = float((row[target_column] or "").strip())
            except (TypeError, ValueError) as error:
                raise DataValidationError(f"invalid numeric value on line {line_number}") from error
            if not all(math.isfinite(value) for value in values + [target]):
                raise DataValidationError(f"non-finite value on line {line_number}")
            features.append(values)
            targets.append(target)
    if len(targets) < 2:
        raise DataValidationError("at least two rows are required")
    return feature_names, features, targets


def predict(weights: list[float], bias: float, features: list[list[float]]) -> list[float]:
    return [bias + sum(weight * value for weight, value in zip(weights, row)) for row in features]


def mean_absolute_error(actual: list[float], predicted: list[float]) -> float:
    return sum(abs(left - right) for left, right in zip(actual, predicted)) / len(actual)


def root_mean_squared_error(actual: list[float], predicted: list[float]) -> float:
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(actual, predicted)) / len(actual))


def r_squared(actual: list[float], predicted: list[float]) -> float:
    mean = sum(actual) / len(actual)
    total = sum((value - mean) ** 2 for value in actual)
    return 1.0 if total == 0 else 1 - sum((left - right) ** 2 for left, right in zip(actual, predicted)) / total


@dataclass(frozen=True)
class RegressionModel:
    weights: list[float]
    bias: float
    learning_rate: float
    epochs: int
    loss_history: list[float]


def fit_gradient_descent(features: list[list[float]], targets: list[float], learning_rate: float = 0.01, epochs: int = 1000) -> RegressionModel:
    if not features or len(features) != len(targets):
        raise DataValidationError("features and targets must be non-empty and aligned")
    if any(len(row) != len(features[0]) for row in features):
        raise DataValidationError("all feature rows must have the same width")
    if learning_rate <= 0 or epochs < 1:
        raise DataValidationError("learning_rate must be positive and epochs must be positive")
    weights = [0.0] * len(features[0])
    bias = 0.0
    history: list[float] = []
    sample_count = len(features)
    for _ in range(epochs):
        predictions = predict(weights, bias, features)
        errors = [prediction - target for prediction, target in zip(predictions, targets)]
        loss = sum(error * error for error in errors) / (2 * sample_count)
        history.append(loss)
        bias -= learning_rate * sum(errors) / sample_count
        for index in range(len(weights)):
            gradient = sum(error * row[index] for error, row in zip(errors, features)) / sample_count
            weights[index] -= learning_rate * gradient
    return RegressionModel(weights, bias, learning_rate, epochs, history)


def regression_report(feature_names: list[str], features: list[list[float]], targets: list[float], learning_rate: float = 0.01, epochs: int = 1000) -> dict:
    model = fit_gradient_descent(features, targets, learning_rate, epochs)
    predictions = predict(model.weights, model.bias, features)
    return {
        "summary": {"samples": len(targets), "features": len(feature_names), "mae": round(mean_absolute_error(targets, predictions), 8), "rmse": round(root_mean_squared_error(targets, predictions), 8), "r_squared": round(r_squared(targets, predictions), 8)},
        "model": {"bias": model.bias, "weights": dict(zip(feature_names, model.weights)), "learning_rate": model.learning_rate, "epochs": model.epochs, "initial_loss": model.loss_history[0], "final_loss": model.loss_history[-1]},
        "predictions": [{"actual": actual, "predicted": round(predicted, 8)} for actual, predicted in zip(targets, predictions)],
    }
