"""CLI for Linear Regression Lab."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from .core import DataValidationError, load_dataset, regression_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fit multivariate linear regression with batch gradient descent.")
    parser.add_argument("--data", required=True, help="CSV input path")
    parser.add_argument("--target-column", default="target")
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args(argv)
    try:
        names, features, targets = load_dataset(args.data, args.target_column)
        rendered = json.dumps(regression_report(names, features, targets, args.learning_rate, args.epochs), indent=2) + "\n"
        if args.output:
            Path(args.output).write_text(rendered, encoding="utf-8")
        print(rendered, end="")
        return 0
    except DataValidationError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
