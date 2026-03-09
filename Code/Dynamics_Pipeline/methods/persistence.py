"""Persistence Analysis Methods.

ARPersistence: Analyze persistence of series using AR models with information
criteria for lag selection.

Persistence measures how shocks to a series decay over time.
"""

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class ARPersistence:
    """AR-based Persistence Analysis.

    Estimates AR models with automatic lag selection via information criteria.
    Computes half-life and other persistence measures.

    Parameters
    ----------
    max_lag : int
        Maximum AR lag to consider
    criterion : str
        Information criterion ('aic', 'bic', 'hqic')
    """

    def __init__(
        self,
        max_lag: int = 8,
        criterion: str = 'bic',
    ):
        self.max_lag = max_lag
        self.criterion = criterion.lower()

        # Results
        self.selected_lag_: Optional[int] = None
        self.ar_coefs_: Optional[np.ndarray] = None
        self.intercept_: Optional[float] = None
        self.persistence_: Optional[float] = None
        self.half_life_: Optional[float] = None
        self.ic_values_: Optional[Dict[int, float]] = None
        self.residual_var_: Optional[float] = None

    def fit(self, y: np.ndarray) -> 'ARPersistence':
        """Fit AR model with automatic lag selection.

        Parameters
        ----------
        y : np.ndarray
            Time series (T,)

        Returns
        -------
        self
        """
        T = len(y)

        # Evaluate IC for each lag order
        self.ic_values_ = {}
        best_ic = np.inf
        best_lag = 1

        for p in range(1, self.max_lag + 1):
            if T - p < 2 * p:
                break

            ic = self._compute_ic(y, p)
            self.ic_values_[p] = ic

            if ic < best_ic:
                best_ic = ic
                best_lag = p

        self.selected_lag_ = best_lag

        # Estimate selected model
        self._estimate_ar(y, best_lag)

        # Compute persistence measures
        self._compute_persistence()

        return self

    def _compute_ic(self, y: np.ndarray, p: int) -> float:
        """Compute information criterion for AR(p)."""
        T = len(y)

        # Create AR design matrix
        Y = y[p:]
        X = np.column_stack([
            y[p - lag:-lag if lag > 0 else None] for lag in range(1, p + 1)
        ])
        X = np.column_stack([np.ones(len(Y)), X])

        # OLS
        coef = np.linalg.lstsq(X, Y, rcond=None)[0]
        resid = Y - X @ coef
        ssr = np.sum(resid ** 2)
        n = len(Y)
        k = p + 1  # Including intercept

        # Log-likelihood
        sigma2 = ssr / n
        ll = -n / 2 * (np.log(2 * np.pi) + np.log(sigma2) + 1)

        # Information criteria
        if self.criterion == 'aic':
            return -2 * ll + 2 * k
        elif self.criterion == 'bic':
            return -2 * ll + k * np.log(n)
        elif self.criterion == 'hqic':
            return -2 * ll + 2 * k * np.log(np.log(n))
        else:
            raise ValueError(f"Unknown criterion: {self.criterion}")

    def _estimate_ar(self, y: np.ndarray, p: int):
        """Estimate AR(p) model."""
        T = len(y)
        Y = y[p:]
        X = np.column_stack([
            y[p - lag:-lag if lag > 0 else None] for lag in range(1, p + 1)
        ])
        X = np.column_stack([np.ones(len(Y)), X])

        # OLS
        coef = np.linalg.lstsq(X, Y, rcond=None)[0]
        self.intercept_ = coef[0]
        self.ar_coefs_ = coef[1:]

        # Residual variance
        resid = Y - X @ coef
        self.residual_var_ = np.var(resid)

    def _compute_persistence(self):
        """Compute persistence measures."""
        if self.ar_coefs_ is None:
            return

        # Sum of AR coefficients (persistence measure)
        self.persistence_ = np.sum(self.ar_coefs_)

        # Half-life: h = ln(0.5) / ln(persistence)
        # For unit root (persistence >= 1), half-life is undefined (shocks never decay)
        if 0 < self.persistence_ < 1:
            self.half_life_ = np.log(0.5) / np.log(self.persistence_)
        elif self.persistence_ >= 1:
            self.half_life_ = None  # Unit root: undefined, serializes to JSON null
        else:
            self.half_life_ = 0.0

    def get_impulse_response(self, horizon: int = 20) -> np.ndarray:
        """Compute impulse response function.

        Parameters
        ----------
        horizon : int
            IRF horizon

        Returns
        -------
        np.ndarray
            IRF values
        """
        if self.ar_coefs_ is None:
            raise ValueError("Must call fit() first")

        p = len(self.ar_coefs_)
        irf = np.zeros(horizon + 1)
        irf[0] = 1.0  # Unit shock

        for h in range(1, horizon + 1):
            for lag in range(1, min(h, p) + 1):
                irf[h] += self.ar_coefs_[lag - 1] * irf[h - lag]

        return irf

    def test_unit_root(self) -> Dict:
        """Test for unit root (persistence = 1).

        Returns
        -------
        dict
            Test results
        """
        if self.ar_coefs_ is None:
            raise ValueError("Must call fit() first")

        # Simple t-test for persistence = 1
        # This is a rough approximation - use proper ADF for formal testing
        return {
            'persistence': self.persistence_,
            'near_unit_root': self.persistence_ > 0.95,
            'stationary': self.persistence_ < 1.0,
        }

    def summary(self) -> Dict:
        """Return summary statistics."""
        if self.ar_coefs_ is None:
            return {}

        return {
            'selected_lag': self.selected_lag_,
            'criterion': self.criterion,
            'ar_coefficients': self.ar_coefs_.tolist(),
            'intercept': self.intercept_,
            'persistence': self.persistence_,
            'half_life': self.half_life_,
            'residual_variance': self.residual_var_,
            'ic_values': self.ic_values_,
        }


def estimate_persistence(
    series: np.ndarray,
    max_lag: int = 8,
    criterion: str = 'bic',
) -> Dict:
    """Convenience function for persistence analysis.

    Parameters
    ----------
    series : np.ndarray
        Time series
    max_lag : int
        Maximum AR lag
    criterion : str
        Information criterion

    Returns
    -------
    dict
        Persistence analysis results
    """
    ar = ARPersistence(max_lag=max_lag, criterion=criterion)
    ar.fit(series)

    irf = ar.get_impulse_response(horizon=20)
    unit_root = ar.test_unit_root()

    return {
        **ar.summary(),
        'irf': irf.tolist(),
        'unit_root_test': unit_root,
    }


def compare_persistence(
    series_dict: Dict[str, np.ndarray],
    max_lag: int = 8,
    criterion: str = 'bic',
) -> pd.DataFrame:
    """Compare persistence across multiple series.

    Parameters
    ----------
    series_dict : dict
        Dictionary of series name -> values
    max_lag : int
        Maximum AR lag
    criterion : str
        Information criterion

    Returns
    -------
    pd.DataFrame
        Comparison table
    """
    results = []

    for name, series in series_dict.items():
        ar = ARPersistence(max_lag=max_lag, criterion=criterion)
        ar.fit(series)

        results.append({
            'series': name,
            'selected_lag': ar.selected_lag_,
            'persistence': ar.persistence_,
            'half_life': ar.half_life_,
            'residual_var': ar.residual_var_,
        })

    return pd.DataFrame(results).set_index('series')
