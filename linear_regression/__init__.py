"""Linear Regression Lab public API."""
from .core import RegressionModel, fit_gradient_descent, mean_absolute_error, predict, r_squared, root_mean_squared_error
__all__ = ["RegressionModel", "fit_gradient_descent", "mean_absolute_error", "predict", "r_squared", "root_mean_squared_error"]
__version__ = "1.0.0"
