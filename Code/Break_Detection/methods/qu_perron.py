"""Qu-Perron Structural Break Test.

Implementation of Qu and Perron (2007) test for structural breaks
in the variance and joint distribution of regression coefficients.

References:
- Qu, Z., & Perron, P. (2007). Estimating and testing structural changes
  in multivariate regressions. Econometrica, 75(2), 459-502.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import linalg, stats

logger = logging.getLogger(__name__)


class QuPerron:
    """Qu-Perron Structural Break Detection.

    Tests for breaks in the variance of residuals and in the joint
    distribution of coefficients (mean and variance).

    Parameters
    ----------
    max_breaks : int
        Maximum number of breaks to consider
    trim : float
        Trimming fraction from ends
    test_type : str
        'mean', 'variance', or 'joint'
    """

    def __init__(
        self,
        max_breaks: int = 3,
        trim: float = 0.15,
        test_type: str = 'joint',
    ):
        self.max_breaks = max_breaks
        self.trim = trim
        self.test_type = test_type.lower()

        # Results
        self.break_dates_: Optional[List[int]] = None
        self.n_breaks_: Optional[int] = None
        self.test_stat_: Optional[float] = None
        self.p_value_: Optional[float] = None
        self.regime_variances_: Optional[Dict[int, float]] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dates: pd.Index = None,
    ) -> 'QuPerron':
        """Test for structural breaks.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (T, K)
        y : np.ndarray
            Target vector (T,)
        dates : pd.Index
            Date index

        Returns
        -------
        self
        """
        T, K = X.shape
        h = max(int(T * self.trim), K + 2)

        # Add intercept
        X_const = np.column_stack([np.ones(T), X])

        if self.test_type == 'mean':
            # Test for breaks in regression coefficients only
            self._test_mean_breaks(X_const, y, h)
        elif self.test_type == 'variance':
            # Test for breaks in error variance only
            self._test_variance_breaks(X_const, y, h)
        else:  # joint
            # Test for breaks in both
            self._test_joint_breaks(X_const, y, h)

        return self

    def _test_mean_breaks(
        self,
        X: np.ndarray,
        y: np.ndarray,
        h: int,
    ):
        """Test for breaks in regression coefficients."""
        T, K = X.shape

        # Full sample estimation
        coef_full = linalg.lstsq(X, y)[0]
        resid_full = y - X @ coef_full
        ssr_full = np.sum(resid_full ** 2)

        # Search for break with largest reduction in SSR
        best_stat = 0
        best_break = h

        for t in range(h, T - h):
            # Estimate two regimes
            X1, y1 = X[:t], y[:t]
            X2, y2 = X[t:], y[t:]

            coef1 = linalg.lstsq(X1, y1)[0]
            coef2 = linalg.lstsq(X2, y2)[0]

            resid1 = y1 - X1 @ coef1
            resid2 = y2 - X2 @ coef2

            ssr_split = np.sum(resid1 ** 2) + np.sum(resid2 ** 2)

            # Wald-type statistic
            f_stat = ((ssr_full - ssr_split) / K) / (ssr_split / (T - 2 * K))

            if f_stat > best_stat:
                best_stat = f_stat
                best_break = t

        self.test_stat_ = best_stat
        self.break_dates_ = [best_break] if best_stat > self._get_critical_value(K) else []
        self.n_breaks_ = len(self.break_dates_)

        # Approximate p-value using F distribution
        if best_stat > 0:
            self.p_value_ = 1 - stats.f.cdf(best_stat, K, T - 2 * K)
        else:
            self.p_value_ = 1.0

    def _test_variance_breaks(
        self,
        X: np.ndarray,
        y: np.ndarray,
        h: int,
    ):
        """Test for breaks in error variance."""
        T, K = X.shape

        # Full sample estimation
        coef_full = linalg.lstsq(X, y)[0]
        resid = y - X @ coef_full
        var_full = np.var(resid)

        # CUSUM-SQ test for variance stability
        squared_resid = resid ** 2
        cumsum_sq = np.cumsum(squared_resid) / np.sum(squared_resid)

        # Expected path under null
        expected = np.arange(1, T + 1) / T

        # Maximum deviation
        max_dev = np.max(np.abs(cumsum_sq - expected))
        self.test_stat_ = max_dev * np.sqrt(T)

        # Find potential break point
        deviations = np.abs(cumsum_sq - expected)
        best_break = np.argmax(deviations)

        # Critical value (approximate, from Brownian bridge)
        critical = 1.36  # 5% level
        if max_dev > critical / np.sqrt(T):
            self.break_dates_ = [int(best_break)]
            self.n_breaks_ = 1
        else:
            self.break_dates_ = []
            self.n_breaks_ = 0

        # Estimate regime variances if break found
        if self.n_breaks_ > 0:
            self.regime_variances_ = {
                0: float(np.var(resid[:best_break])),
                1: float(np.var(resid[best_break:])),
            }
        else:
            self.regime_variances_ = {0: float(var_full)}

        # P-value approximation
        # Using asymptotic distribution of sup of Brownian bridge
        self.p_value_ = 2 * np.exp(-2 * self.test_stat_ ** 2)

    def _test_joint_breaks(
        self,
        X: np.ndarray,
        y: np.ndarray,
        h: int,
    ):
        """Test for breaks in both coefficients and variance."""
        T, K = X.shape

        # Compute LR-type statistic
        # Full sample
        coef_full = linalg.lstsq(X, y)[0]
        resid_full = y - X @ coef_full
        ll_full = self._log_likelihood(resid_full)

        # Search for optimal break
        best_stat = 0
        best_break = h

        for t in range(h, T - h):
            # Two-regime estimation
            X1, y1 = X[:t], y[:t]
            X2, y2 = X[t:], y[t:]

            coef1 = linalg.lstsq(X1, y1)[0]
            coef2 = linalg.lstsq(X2, y2)[0]

            resid1 = y1 - X1 @ coef1
            resid2 = y2 - X2 @ coef2

            ll_split = self._log_likelihood(resid1) + self._log_likelihood(resid2)

            # LR statistic
            lr_stat = 2 * (ll_split - ll_full)

            if lr_stat > best_stat:
                best_stat = lr_stat
                best_break = t

        self.test_stat_ = best_stat

        # Critical value for LR test with unknown break
        # Approximation from Andrews (1993)
        critical = self._get_lr_critical_value(K + 1)  # K coefs + variance

        if best_stat > critical:
            self.break_dates_ = [best_break]
            self.n_breaks_ = 1
        else:
            self.break_dates_ = []
            self.n_breaks_ = 0

        # P-value approximation using chi-squared
        df = K + 1
        self.p_value_ = 1 - stats.chi2.cdf(best_stat, df)

    def _log_likelihood(self, resid: np.ndarray) -> float:
        """Compute Gaussian log-likelihood."""
        n = len(resid)
        sigma2 = np.var(resid)
        if sigma2 <= 0:
            return -np.inf
        ll = -n / 2 * (np.log(2 * np.pi) + np.log(sigma2) + 1)
        return ll

    def _get_critical_value(self, K: int) -> float:
        """Get critical value for sup-F test."""
        # Approximate critical values at 5% level
        # From Andrews (1993) and Bai-Perron tables
        cv_table = {
            1: 8.85,
            2: 7.22,
            3: 5.96,
            4: 5.41,
            5: 4.99,
        }
        return cv_table.get(K, 4.5)

    def _get_lr_critical_value(self, df: int) -> float:
        """Get critical value for LR test with unknown break."""
        # Approximate, accounting for sup over break locations
        return stats.chi2.ppf(0.95, df) * 1.5  # Adjustment for supremum

    def get_break_dates(self, dates: pd.Index = None) -> List:
        """Get estimated break dates."""
        if self.break_dates_ is None:
            raise ValueError("Must call fit() first")

        if dates is not None:
            return [dates[b] for b in self.break_dates_]
        return self.break_dates_

    def summary(self) -> Dict:
        """Return summary statistics."""
        if self.break_dates_ is None:
            return {}

        return {
            'test_type': self.test_type,
            'n_breaks': self.n_breaks_,
            'break_dates': self.break_dates_,
            'test_statistic': self.test_stat_,
            'p_value': self.p_value_,
            'regime_variances': self.regime_variances_,
        }


def check_variance_stability(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.Index = None,
) -> Dict:
    """Check for breaks in error variance.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    dates : pd.Index
        Date index

    Returns
    -------
    dict
        Test results
    """
    qp = QuPerron(test_type='variance')
    qp.fit(X, y, dates=dates)

    return {
        'stable': qp.n_breaks_ == 0,
        'test_stat': qp.test_stat_,
        'p_value': qp.p_value_,
        'break_dates': qp.get_break_dates(dates),
        'regime_variances': qp.regime_variances_,
    }


def check_parameter_stability(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.Index = None,
) -> Dict:
    """Check for breaks in regression coefficients.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    dates : pd.Index
        Date index

    Returns
    -------
    dict
        Test results
    """
    qp = QuPerron(test_type='mean')
    qp.fit(X, y, dates=dates)

    return {
        'stable': qp.n_breaks_ == 0,
        'test_stat': qp.test_stat_,
        'p_value': qp.p_value_,
        'break_dates': qp.get_break_dates(dates),
    }
