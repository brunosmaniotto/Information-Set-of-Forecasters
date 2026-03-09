"""Rolling and Time-Varying Models.

RollingElasticNet: Elastic Net with rolling window estimation
TVPRegression: Time-Varying Parameter regression via Kalman filter (pykalman)
"""

from typing import Dict, List, Optional
import warnings

import numpy as np
from sklearn.linear_model import ElasticNet as SkElasticNet
from sklearn.preprocessing import StandardScaler

from .base import BaseForecaster, register_model


@register_model("rolling_enet")
class RollingElasticNet(BaseForecaster):
    """Elastic Net with rolling window estimation.

    Re-estimates the model on a rolling window of recent observations.
    Captures time-varying relationships.
    """

    def __init__(
        self,
        window_size: int = 40,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        random_state: int = 42,
        max_iter: int = 10000,
        **kwargs,
    ):
        """Initialize Rolling Elastic Net.

        Args:
            window_size: Size of rolling window.
            alpha: Regularization strength.
            l1_ratio: L1/L2 mixing parameter.
            random_state: Random seed.
            max_iter: Maximum iterations for solver.
            **kwargs: Additional parameters.
        """
        super().__init__(
            random_state=random_state,
            window_size=window_size,
            alpha=alpha,
            l1_ratio=l1_ratio,
            max_iter=max_iter,
            **kwargs,
        )
        self.window_size = window_size
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.model = None
        self.scaler = StandardScaler()
        self._X_history = None
        self._y_history = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "RollingElasticNet":
        """Fit Rolling Elastic Net on the most recent window.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        self.feature_names = feature_names

        # Store history for rolling predictions
        self._X_history = X.copy()
        self._y_history = y.copy()

        # Fit on most recent window
        window = min(self.window_size, len(X))
        X_window = X[-window:]
        y_window = y[-window:]

        X_scaled = self.scaler.fit_transform(X_window)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = SkElasticNet(
                alpha=self.alpha,
                l1_ratio=self.l1_ratio,
                random_state=self.random_state,
                max_iter=self.max_iter,
            )
            self.model.fit(X_scaled, y_window)

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions using the fitted rolling model.

        Args:
            X: Feature matrix.

        Returns:
            Predictions.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Return absolute coefficient values as importance."""
        if not self.is_fitted or self.feature_names is None:
            return None
        importance = np.abs(self.model.coef_).flatten()
        return dict(zip(self.feature_names, importance))


@register_model("tvp")
class TVPRegression(BaseForecaster):
    """Time-Varying Parameter Regression via Kalman Filter.

    Uses pykalman to estimate time-varying coefficients with random walk
    state evolution. The observation matrix H_t = X_t is time-varying
    (different features each period).

    State equation: β_t = β_{t-1} + w_t  (random walk)
    Observation equation: y_t = X_t @ β_t + v_t

    Covariances are estimated via EM algorithm.
    """

    def __init__(
        self,
        n_features: int = 5,
        n_em_iter: int = 10,
        random_state: int = 42,
        **kwargs,
    ):
        """Initialize TVP Regression.

        Args:
            n_features: Number of features to use (top correlated).
            n_em_iter: Number of EM iterations for covariance estimation.
            random_state: Random seed.
            **kwargs: Additional parameters.
        """
        super().__init__(
            random_state=random_state,
            n_features=n_features,
            n_em_iter=n_em_iter,
            **kwargs,
        )
        self.n_features = n_features
        self.n_em_iter = n_em_iter
        self.kf = None
        self.scaler = StandardScaler()
        self.feature_indices = None
        self._final_state = None
        self._final_cov = None
        self._state_history = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "TVPRegression":
        """Fit TVP Regression using Kalman Filter.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        try:
            from pykalman import KalmanFilter
        except ImportError:
            raise ImportError("Install pykalman: pip install pykalman")

        self.feature_names = feature_names
        T = len(y)

        # Select top correlated features
        n_feat = min(self.n_features, X.shape[1])
        correlations = np.array([
            abs(np.corrcoef(X[:, i], y)[0, 1])
            for i in range(X.shape[1])
        ])
        correlations = np.nan_to_num(correlations, 0)
        self.feature_indices = np.argsort(correlations)[-n_feat:]

        X_sel = X[:, self.feature_indices]
        X_scaled = self.scaler.fit_transform(X_sel)

        # Add intercept: X_with_const has shape (T, n_feat + 1)
        X_with_const = np.column_stack([np.ones(T), X_scaled])
        n_state = X_with_const.shape[1]  # n_features + 1 (intercept)

        # Build time-varying observation matrices
        # Shape: (T, 1, n_state) - each row of X becomes a 1 x n_state matrix
        observation_matrices = X_with_const.reshape(T, 1, n_state)

        # Observations: y reshaped to (T, 1)
        observations = y.reshape(-1, 1)

        # State transition: random walk (identity matrix)
        transition_matrix = np.eye(n_state)

        # Initial guesses for covariances
        initial_state_mean = np.zeros(n_state)
        # Use OLS estimate as initial state
        try:
            ols_coef = np.linalg.lstsq(X_with_const, y, rcond=None)[0]
            initial_state_mean = ols_coef
        except Exception:
            pass

        initial_state_covariance = np.eye(n_state) * 1.0

        # Initialize Kalman Filter with time-varying observation matrices
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            self.kf = KalmanFilter(
                transition_matrices=transition_matrix,
                observation_matrices=observation_matrices,
                initial_state_mean=initial_state_mean,
                initial_state_covariance=initial_state_covariance,
                em_vars=['transition_covariance', 'observation_covariance'],
            )

            # Estimate covariances via EM
            try:
                self.kf = self.kf.em(observations, n_iter=self.n_em_iter)
            except Exception:
                # If EM fails, use fixed covariances
                self.kf = KalmanFilter(
                    transition_matrices=transition_matrix,
                    observation_matrices=observation_matrices,
                    initial_state_mean=initial_state_mean,
                    initial_state_covariance=initial_state_covariance,
                    transition_covariance=np.eye(n_state) * 0.01,
                    observation_covariance=np.array([[1.0]]),
                )

            # Run filter to get state estimates
            state_means, state_covs = self.kf.filter(observations)

        # Store final state (time-varying coefficients at end of sample)
        self._final_state = state_means[-1]
        self._final_cov = state_covs[-1]
        self._state_history = state_means  # Full history of coefficients

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions using final state coefficients.

        Args:
            X: Feature matrix.

        Returns:
            Predictions.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        X_sel = X[:, self.feature_indices]
        X_scaled = self.scaler.transform(X_sel)
        X_with_const = np.column_stack([np.ones(len(X_scaled)), X_scaled])

        # Use final state coefficients for prediction
        predictions = X_with_const @ self._final_state

        return predictions

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Return absolute coefficient values as importance."""
        if not self.is_fitted or self.feature_names is None:
            return None

        # Skip intercept (index 0)
        importance = np.abs(self._final_state[1:])
        selected_names = [self.feature_names[i] for i in self.feature_indices]
        return dict(zip(selected_names, importance))

    def get_coefficient_history(self) -> Optional[np.ndarray]:
        """Return history of time-varying coefficients.

        Returns:
            Array of shape (T, n_state) with coefficient estimates at each t.
        """
        if not self.is_fitted:
            return None
        return self._state_history.copy()

    def get_params(self):
        """Return parameters including estimated covariances."""
        params = super().get_params()
        if self.is_fitted and self.kf is not None:
            params["transition_covariance"] = self.kf.transition_covariance.tolist()
            params["observation_covariance"] = self.kf.observation_covariance.tolist()
        return params
