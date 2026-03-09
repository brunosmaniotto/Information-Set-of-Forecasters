"""Time-Varying Parameter Methods for Dynamics Analysis.

RollingOLS: Rolling window OLS to track coefficient evolution
KalmanTVP: Kalman filter-based TVP estimation

These methods analyze how the relationship between features and target
evolves over time.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.linear_model import Ridge

logger = logging.getLogger(__name__)


class RollingOLS:
    """Rolling Window OLS for time-varying coefficients.

    Estimates coefficients on rolling windows to track parameter evolution.

    Parameters
    ----------
    window_size : int
        Rolling window size
    min_periods : int
        Minimum observations required
    alpha : float
        Ridge regularization parameter
    """

    def __init__(
        self,
        window_size: int = 40,
        min_periods: int = 20,
        alpha: float = 0.01,
    ):
        self.window_size = window_size
        self.min_periods = min_periods
        self.alpha = alpha

        # Results
        self.coef_history_: Optional[pd.DataFrame] = None
        self.dates_: Optional[pd.Index] = None
        self.feature_names_: Optional[List[str]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dates: pd.Index = None,
        feature_names: List[str] = None,
    ) -> 'RollingOLS':
        """Estimate rolling coefficients.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (T, K)
        y : np.ndarray
            Target vector (T,)
        dates : pd.Index
            Date index
        feature_names : list
            Feature names

        Returns
        -------
        self
        """
        T, K = X.shape

        if dates is None:
            dates = pd.RangeIndex(T)
        if feature_names is None:
            feature_names = [f"x{i}" for i in range(K)]

        self.dates_ = dates
        self.feature_names_ = feature_names

        # Estimate coefficients on rolling windows
        coefs = np.full((T, K + 1), np.nan)  # +1 for intercept

        for t in range(self.min_periods, T):
            start = max(0, t - self.window_size)
            X_win = X[start:t, :]
            y_win = y[start:t]

            if len(y_win) >= self.min_periods:
                # Add intercept
                X_const = np.column_stack([np.ones(len(X_win)), X_win])

                # Ridge regression for stability
                try:
                    model = Ridge(alpha=self.alpha, fit_intercept=False)
                    model.fit(X_const, y_win)
                    coefs[t, :] = model.coef_
                except Exception:
                    pass

        # Store as DataFrame
        col_names = ['intercept'] + list(feature_names)
        self.coef_history_ = pd.DataFrame(
            coefs, index=dates, columns=col_names
        )

        return self

    def get_coefficient_path(self, feature: str = None) -> pd.DataFrame:
        """Get coefficient evolution over time.

        Parameters
        ----------
        feature : str
            Feature name (None for all)

        Returns
        -------
        pd.DataFrame
            Coefficient time series
        """
        if self.coef_history_ is None:
            raise ValueError("Must call fit() first")

        if feature is None:
            return self.coef_history_.dropna()
        return self.coef_history_[feature].dropna()

    def detect_changes(
        self,
        feature: str,
        threshold: float = 2.0
    ) -> pd.Series:
        """Detect significant changes in coefficient.

        Parameters
        ----------
        feature : str
            Feature name
        threshold : float
            Z-score threshold for change detection

        Returns
        -------
        pd.Series
            Boolean series indicating change points
        """
        coef = self.get_coefficient_path(feature)

        # Compute rolling z-score of changes
        diff = coef.diff()
        rolling_std = diff.rolling(self.window_size // 2).std()
        z_scores = diff / rolling_std

        return z_scores.abs() > threshold

    def summary(self) -> Dict:
        """Return summary statistics."""
        if self.coef_history_ is None:
            return {}

        coefs = self.coef_history_.dropna()
        return {
            'n_periods': len(coefs),
            'date_range': (coefs.index[0], coefs.index[-1]),
            'features': list(coefs.columns),
            'mean_coefs': coefs.mean().to_dict(),
            'std_coefs': coefs.std().to_dict(),
        }


class KalmanTVP:
    """Kalman Filter Time-Varying Parameter Estimation.

    Uses Kalman filter to estimate coefficients that evolve as random walks.

    Parameters
    ----------
    state_var : float
        State transition variance (coefficient evolution speed)
    obs_var : float
        Observation noise variance
    """

    def __init__(
        self,
        state_var: float = 0.01,
        obs_var: float = 1.0,
    ):
        self.state_var = state_var
        self.obs_var = obs_var

        # Results
        self.coef_history_: Optional[pd.DataFrame] = None
        self.coef_var_history_: Optional[np.ndarray] = None
        self.dates_: Optional[pd.Index] = None
        self.feature_names_: Optional[List[str]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dates: pd.Index = None,
        feature_names: List[str] = None,
    ) -> 'KalmanTVP':
        """Estimate time-varying coefficients via Kalman filter.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (T, K)
        y : np.ndarray
            Target vector (T,)
        dates : pd.Index
            Date index
        feature_names : list
            Feature names

        Returns
        -------
        self
        """
        T, K = X.shape

        if dates is None:
            dates = pd.RangeIndex(T)
        if feature_names is None:
            feature_names = [f"x{i}" for i in range(K)]

        self.dates_ = dates
        self.feature_names_ = feature_names

        # Add intercept
        X_const = np.column_stack([np.ones(T), X])
        n_states = K + 1

        # Initialize state (OLS on first 20 obs)
        init_n = min(20, T // 2)
        try:
            beta_0 = linalg.lstsq(X_const[:init_n], y[:init_n])[0]
        except Exception:
            beta_0 = np.zeros(n_states)

        P_0 = np.eye(n_states) * 1.0

        # State space matrices
        F = np.eye(n_states)  # State transition
        Q = np.eye(n_states) * self.state_var  # State covariance
        R = self.obs_var  # Observation variance

        # Storage
        beta_store = np.zeros((T, n_states))
        P_store = np.zeros((T, n_states, n_states))

        beta = beta_0.copy()
        P = P_0.copy()

        # Kalman filter
        for t in range(T):
            # Predict
            beta_pred = F @ beta
            P_pred = F @ P @ F.T + Q

            # Update (measurement is y_t, design is X_t)
            H_t = X_const[t:t+1, :]  # 1 x n_states
            y_pred = H_t @ beta_pred
            S = H_t @ P_pred @ H_t.T + R  # 1x1

            if S > 1e-10:
                K_gain = P_pred @ H_t.T / S  # n_states x 1
                innovation = y[t] - y_pred.item()
                beta = beta_pred + K_gain.flatten() * innovation
                P = (np.eye(n_states) - K_gain @ H_t) @ P_pred
            else:
                beta = beta_pred
                P = P_pred

            beta_store[t, :] = beta
            P_store[t, :, :] = P

        # Store results
        col_names = ['intercept'] + list(feature_names)
        self.coef_history_ = pd.DataFrame(
            beta_store, index=dates, columns=col_names
        )
        self.coef_var_history_ = P_store

        return self

    def get_coefficient_path(self, feature: str = None) -> pd.DataFrame:
        """Get coefficient evolution over time.

        Parameters
        ----------
        feature : str
            Feature name (None for all)

        Returns
        -------
        pd.DataFrame
            Coefficient time series
        """
        if self.coef_history_ is None:
            raise ValueError("Must call fit() first")

        if feature is None:
            return self.coef_history_
        return self.coef_history_[feature]

    def get_confidence_bands(
        self,
        feature: str,
        alpha: float = 0.05
    ) -> Tuple[pd.Series, pd.Series]:
        """Get confidence bands for coefficient.

        Parameters
        ----------
        feature : str
            Feature name
        alpha : float
            Significance level

        Returns
        -------
        Tuple[pd.Series, pd.Series]
            Lower and upper confidence bands
        """
        from scipy import stats

        if self.coef_history_ is None:
            raise ValueError("Must call fit() first")

        col_idx = list(self.coef_history_.columns).index(feature)
        coef = self.coef_history_[feature]

        # Extract variances
        variances = self.coef_var_history_[:, col_idx, col_idx]
        std = np.sqrt(variances)

        z = stats.norm.ppf(1 - alpha / 2)
        lower = coef - z * std
        upper = coef + z * std

        return lower, upper

    def summary(self) -> Dict:
        """Return summary statistics."""
        if self.coef_history_ is None:
            return {}

        return {
            'n_periods': len(self.coef_history_),
            'date_range': (
                self.coef_history_.index[0],
                self.coef_history_.index[-1]
            ),
            'features': list(self.coef_history_.columns),
            'mean_coefs': self.coef_history_.mean().to_dict(),
            'final_coefs': self.coef_history_.iloc[-1].to_dict(),
        }


def estimate_tvp_coefficients(
    X: np.ndarray,
    y: np.ndarray,
    method: str = 'rolling',
    dates: pd.Index = None,
    feature_names: List[str] = None,
    **kwargs
) -> pd.DataFrame:
    """Convenience function to estimate TVP coefficients.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    method : str
        'rolling' or 'kalman'
    dates : pd.Index
        Date index
    feature_names : list
        Feature names
    **kwargs
        Additional arguments for the estimator

    Returns
    -------
    pd.DataFrame
        Time-varying coefficients
    """
    if method == 'rolling':
        estimator = RollingOLS(**kwargs)
    elif method == 'kalman':
        estimator = KalmanTVP(**kwargs)
    else:
        raise ValueError(f"Unknown method: {method}")

    estimator.fit(X, y, dates=dates, feature_names=feature_names)
    return estimator.get_coefficient_path()
