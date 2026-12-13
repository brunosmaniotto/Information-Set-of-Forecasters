"""Naive Benchmark Models.

Random Walk: predict the last observed value
Historical Mean: predict the historical average
AR(1): simple autoregressive model
"""

from typing import List, Optional

import numpy as np

from .base import BaseForecaster, register_model


@register_model("random_walk")
class RandomWalk(BaseForecaster):
    """Random Walk model - predicts last observed value."""

    def __init__(self, random_state: int = 42, **kwargs):
        super().__init__(random_state=random_state, **kwargs)
        self._last_value: Optional[float] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "RandomWalk":
        """Fit stores the last observed value.

        Args:
            X: Feature matrix (ignored).
            y: Target vector.
            feature_names: Optional feature names (ignored).

        Returns:
            self
        """
        self.feature_names = feature_names
        self._last_value = float(y[-1])
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, y_eval: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict.

        Args:
            X: Feature matrix (used only for shape).
            y_eval: Realized target over the prediction rows. When supplied the
                forecast is the true one-step-ahead no-change forecast,
                y_hat[t] = y[t-1], with the last training value used for the
                first row. Without it the last training value is repeated,
                which is only a no-change forecast for the first row.

        Returns:
            Array of predictions.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        n_samples = X.shape[0]
        if y_eval is None:
            return np.full(n_samples, self._last_value)
        y_eval = np.asarray(y_eval, dtype=float)
        if len(y_eval) != n_samples:
            raise ValueError("y_eval must have one value per row of X")
        return np.concatenate([[self._last_value], y_eval[:-1]])


@register_model("historical_mean")
class HistoricalMean(BaseForecaster):
    """Historical Mean model - predicts mean of training data."""

    def __init__(self, random_state: int = 42, **kwargs):
        super().__init__(random_state=random_state, **kwargs)
        self._mean: Optional[float] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "HistoricalMean":
        """Fit computes the mean of training target.

        Args:
            X: Feature matrix (ignored).
            y: Target vector.
            feature_names: Optional feature names (ignored).

        Returns:
            self
        """
        self.feature_names = feature_names
        self._mean = float(np.mean(y))
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict historical mean for all samples.

        Args:
            X: Feature matrix.

        Returns:
            Array of predictions (all same value).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")
        n_samples = X.shape[0]
        return np.full(n_samples, self._mean)


@register_model("ar1")
class AR1(BaseForecaster):
    """AR(1) model - simple autoregressive model.

    y_t = c + phi * y_{t-1} + epsilon
    """

    def __init__(self, random_state: int = 42, **kwargs):
        super().__init__(random_state=random_state, **kwargs)
        self._c: Optional[float] = None  # Intercept
        self._phi: Optional[float] = None  # AR coefficient
        self._last_y: Optional[float] = None  # Last y for prediction

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "AR1":
        """Fit AR(1) via OLS.

        Args:
            X: Feature matrix (ignored - uses lagged y).
            y: Target vector.
            feature_names: Optional feature names (ignored).

        Returns:
            self
        """
        self.feature_names = feature_names

        # Create lagged y
        y_lag = y[:-1]
        y_curr = y[1:]

        # OLS: y_t = c + phi * y_{t-1}
        X_ar = np.column_stack([np.ones(len(y_lag)), y_lag])
        coeffs = np.linalg.lstsq(X_ar, y_curr, rcond=None)[0]

        self._c = float(coeffs[0])
        self._phi = float(coeffs[1])
        self._last_y = float(y[-1])

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, y_eval: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict.

        Args:
            X: Feature matrix (used only for shape).
            y_eval: Realized target over the prediction rows. When supplied each
                forecast uses the previous realized value (one step ahead).
                Without it the forecast is iterated forward from the last
                training value, so row k is a k-step-ahead forecast.

        Returns:
            Array of predictions.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        n_samples = X.shape[0]
        if y_eval is not None:
            y_eval = np.asarray(y_eval, dtype=float)
            if len(y_eval) != n_samples:
                raise ValueError("y_eval must have one value per row of X")
            y_prev = np.concatenate([[self._last_y], y_eval[:-1]])
            return self._c + self._phi * y_prev

        preds = np.zeros(n_samples)
        y_prev = self._last_y
        for i in range(n_samples):
            preds[i] = self._c + self._phi * y_prev
            y_prev = preds[i]  # Use prediction for next step
        return preds

    def get_params(self):
        """Return parameters including fitted coefficients."""
        params = super().get_params()
        if self.is_fitted:
            params["c"] = self._c
            params["phi"] = self._phi
        return params
