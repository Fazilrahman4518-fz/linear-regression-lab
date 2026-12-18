# Linear Regression Lab

A dependency-free Python implementation of multivariate linear regression trained with deterministic batch gradient descent.

## What it does

- Loads numeric feature columns and a numeric target from CSV.
- Learns weights and an intercept using batch gradient descent.
- Tracks half mean-squared-error loss across epochs.
- Reports MAE, RMSE, and R² alongside named feature weights.
- Emits per-row actual and predicted values as JSON.
- Uses only the Python standard library.

This is an educational, inspectable regression baseline. It is intentionally explicit about the optimization loop rather than hiding training inside a framework.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
python -m linear_regression.cli \
  --data examples/housing.csv \
  --learning-rate 0.01 \
  --epochs 1500 \
  --output report.json
```

The input CSV must contain a numeric `target` column; every other column is treated as a numeric feature.

## Methodology

The model is `prediction = bias + sum(weight_i * feature_i)`. Each epoch computes predictions, evaluates half MSE, then updates the bias and weights using the average gradient over all samples. This implementation does not use a closed-form matrix inverse, so it demonstrates the optimization process directly.

## Metrics

- **MAE:** Average absolute prediction error.
- **RMSE:** Square root of average squared error, emphasizing larger mistakes.
- **R²:** Fraction of target variance explained by the predictions.

## CLI options

| Option | Description |
|---|---|
| `--data` | Input CSV path. |
| `--target-column` | Target column name (default: `target`). |
| `--learning-rate` | Positive gradient step size (default: `0.01`). |
| `--epochs` | Number of training passes (default: `1000`). |
| `--output` | Optional JSON report path; output is also printed. |

## Development

```bash
python -m unittest discover -s tests -v
python -m linear_regression.cli --data examples/housing.csv --epochs 1500
```

## Limitations

- Features should be scaled when they have very different magnitudes.
- This version has no regularization, categorical encoding, or train/test split.
- Gradient descent can diverge with an unsuitable learning rate.
- Linear relationships may be too simple for nonlinear data.

## License

MIT. See [LICENSE](LICENSE).
