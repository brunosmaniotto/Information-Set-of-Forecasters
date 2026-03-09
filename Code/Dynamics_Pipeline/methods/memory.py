"""Memory Analysis Methods.

DistributedLag: Analyze how past values of features affect current target
ImpulseResponse: Analyze dynamic response to shocks

These methods study the memory structure and propagation of effects over time.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.linear_model import Ridge

logger = logging.getLogger(__name__)


class DistributedLag:
    """Distributed Lag Model for memory analysis.

    Estimates effects of feature at different lags on the target.

    Parameters
    ----------
    max_lags : int
        Maximum number of lags to include
    alpha : float
        Ridge regularization parameter
    """

    def __init__(
        self,
        max_lags: int = 8,
        alpha: float = 0.01,
    ):
        self.max_lags = max_lags
        self.alpha = alpha

        # Results
        self.lag_coefs_: Optional[Dict[str, np.ndarray]] = None
        self.cumulative_effect_: Optional[Dict[str, float]] = None
        self.feature_names_: Optional[List[str]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str] = None,
    ) -> 'DistributedLag':
        """Estimate distributed lag coefficients.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (T, K)
        y : np.ndarray
            Target vector (T,)
        feature_names : list
            Feature names

        Returns
        -------
        self
        """
        T, K = X.shape

        if feature_names is None:
            feature_names = [f"x{i}" for i in range(K)]

        self.feature_names_ = feature_names

        # Create lagged features
        X_lagged = self._create_lags(X)
        valid_start = self.max_lags

        X_valid = X_lagged[valid_start:]
        y_valid = y[valid_start:]

        # Fit model
        model = Ridge(alpha=self.alpha, fit_intercept=True)
        model.fit(X_valid, y_valid)

        # Extract lag coefficients for each feature
        self.lag_coefs_ = {}
        self.cumulative_effect_ = {}

        for i, name in enumerate(feature_names):
            coefs = model.coef_[i * (self.max_lags + 1):(i + 1) * (self.max_lags + 1)]
            self.lag_coefs_[name] = coefs
            self.cumulative_effect_[name] = np.sum(coefs)

        return self

    def _create_lags(self, X: np.ndarray) -> np.ndarray:
        """Create lagged feature matrix."""
        T, K = X.shape
        n_cols = K * (self.max_lags + 1)
        X_lagged = np.zeros((T, n_cols))

        for lag in range(self.max_lags + 1):
            for k in range(K):
                col_idx = k * (self.max_lags + 1) + lag
                if lag == 0:
                    X_lagged[:, col_idx] = X[:, k]
                else:
                    X_lagged[lag:, col_idx] = X[:-lag, k]

        return X_lagged

    def get_lag_structure(self, feature: str) -> pd.Series:
        """Get lag coefficient structure for a feature.

        Parameters
        ----------
        feature : str
            Feature name

        Returns
        -------
        pd.Series
            Coefficients at each lag
        """
        if self.lag_coefs_ is None:
            raise ValueError("Must call fit() first")

        if feature not in self.lag_coefs_:
            raise ValueError(f"Feature '{feature}' not found")

        return pd.Series(
            self.lag_coefs_[feature],
            index=[f"lag_{i}" for i in range(self.max_lags + 1)],
            name=feature
        )

    def get_half_life(self, feature: str) -> float:
        """Estimate half-life of effect for a feature.

        Parameters
        ----------
        feature : str
            Feature name

        Returns
        -------
        float
            Estimated half-life in periods
        """
        coefs = self.lag_coefs_[feature]
        cumsum = np.cumsum(coefs)
        total = cumsum[-1]

        if abs(total) < 1e-10:
            return np.nan

        # Find lag where cumulative effect crosses 50%
        half = total / 2
        for lag, cum in enumerate(cumsum):
            if (total > 0 and cum >= half) or (total < 0 and cum <= half):
                return float(lag)

        return float(self.max_lags)

    def summary(self) -> Dict:
        """Return summary statistics."""
        if self.lag_coefs_ is None:
            return {}

        return {
            'max_lags': self.max_lags,
            'features': list(self.lag_coefs_.keys()),
            'cumulative_effects': self.cumulative_effect_,
            'half_lives': {
                f: self.get_half_life(f) for f in self.lag_coefs_.keys()
            },
        }


class ImpulseResponse:
    """Impulse Response Function Analysis.

    Estimates how shocks to features propagate to the target over time.

    Parameters
    ----------
    max_horizon : int
        Maximum horizon for IRF
    n_lags : int
        Number of lags in the VAR model
    """

    def __init__(
        self,
        max_horizon: int = 12,
        n_lags: int = 2,
    ):
        self.max_horizon = max_horizon
        self.n_lags = n_lags

        # Results
        self.irf_: Optional[Dict[str, np.ndarray]] = None
        self.var_coefs_: Optional[np.ndarray] = None
        self.feature_names_: Optional[List[str]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str] = None,
    ) -> 'ImpulseResponse':
        """Estimate impulse response functions.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (T, K)
        y : np.ndarray
            Target vector (T,)
        feature_names : list
            Feature names

        Returns
        -------
        self
        """
        T, K = X.shape

        if feature_names is None:
            feature_names = [f"x{i}" for i in range(K)]

        self.feature_names_ = feature_names

        # Create VAR data (target + features)
        data = np.column_stack([y, X])  # (T, K+1)
        n_vars = K + 1

        # Estimate VAR
        Y, X_lag = self._create_var_matrices(data)

        # OLS estimation
        coef = linalg.lstsq(X_lag, Y)[0]  # (n_lags * n_vars + 1, n_vars)
        self.var_coefs_ = coef

        # Compute IRFs for each feature shock to target
        self.irf_ = self._compute_irfs(coef, n_vars)

        return self

    def _create_var_matrices(
        self, data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Create VAR regression matrices."""
        T, K = data.shape
        n_obs = T - self.n_lags

        # Target matrix
        Y = data[self.n_lags:, :]

        # Lagged predictors + intercept
        X = np.ones((n_obs, 1 + self.n_lags * K))
        for lag in range(1, self.n_lags + 1):
            start_col = 1 + (lag - 1) * K
            X[:, start_col:start_col + K] = data[self.n_lags - lag:T - lag, :]

        return Y, X

    def _compute_irfs(
        self, coef: np.ndarray, n_vars: int
    ) -> Dict[str, np.ndarray]:
        """Compute impulse response functions."""
        # Extract coefficient matrices for each lag
        A_matrices = []
        for lag in range(self.n_lags):
            start = 1 + lag * n_vars
            A_lag = coef[start:start + n_vars, :].T  # n_vars x n_vars
            A_matrices.append(A_lag)

        # Compute IRFs via simulation
        irf_dict = {}

        for shock_var in range(1, n_vars):  # Skip target itself
            irf = np.zeros(self.max_horizon + 1)

            # Initial shock of 1 to feature
            state = np.zeros((self.n_lags, n_vars))
            state[0, shock_var] = 1.0

            for h in range(self.max_horizon + 1):
                # Record response of target
                irf[h] = state[0, 0]

                # Propagate
                new_state = np.zeros(n_vars)
                for lag, A in enumerate(A_matrices):
                    if lag < len(state):
                        new_state += A @ state[lag, :]

                # Shift states
                state = np.vstack([new_state, state[:-1]])

            irf_dict[self.feature_names_[shock_var - 1]] = irf

        return irf_dict

    def get_irf(self, feature: str) -> pd.Series:
        """Get IRF for a specific feature shock.

        Parameters
        ----------
        feature : str
            Feature name

        Returns
        -------
        pd.Series
            IRF at each horizon
        """
        if self.irf_ is None:
            raise ValueError("Must call fit() first")

        if feature not in self.irf_:
            raise ValueError(f"Feature '{feature}' not found")

        return pd.Series(
            self.irf_[feature],
            index=range(self.max_horizon + 1),
            name=f"IRF({feature}→target)"
        )

    def get_cumulative_irf(self, feature: str) -> pd.Series:
        """Get cumulative IRF for a feature shock.

        Parameters
        ----------
        feature : str
            Feature name

        Returns
        -------
        pd.Series
            Cumulative IRF at each horizon
        """
        irf = self.get_irf(feature)
        return irf.cumsum()

    def summary(self) -> Dict:
        """Return summary statistics."""
        if self.irf_ is None:
            return {}

        return {
            'max_horizon': self.max_horizon,
            'n_lags': self.n_lags,
            'features': list(self.irf_.keys()),
            'peak_responses': {
                f: np.max(np.abs(irf)) for f, irf in self.irf_.items()
            },
            'cumulative_effects': {
                f: np.sum(irf) for f, irf in self.irf_.items()
            },
        }


def analyze_memory_structure(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str] = None,
    max_lags: int = 8,
) -> Dict:
    """Convenience function for memory analysis.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    feature_names : list
        Feature names
    max_lags : int
        Maximum lags for distributed lag model

    Returns
    -------
    dict
        Memory analysis results
    """
    # Distributed lag
    dl = DistributedLag(max_lags=max_lags)
    dl.fit(X, y, feature_names=feature_names)

    # IRF
    irf = ImpulseResponse(max_horizon=max_lags)
    irf.fit(X, y, feature_names=feature_names)

    return {
        'distributed_lag': dl.summary(),
        'impulse_response': irf.summary(),
        'half_lives': {
            f: dl.get_half_life(f) for f in (feature_names or [])
        },
    }
