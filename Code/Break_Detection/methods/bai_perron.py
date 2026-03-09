"""Bai-Perron Structural Break Test.

Implementation of Bai and Perron (1998, 2003) structural break detection
for multiple breaks in linear regression models.

References:
- Bai, J., & Perron, P. (1998). Estimating and testing linear models with
  multiple structural changes. Econometrica, 66(1), 47-78.
- Bai, J., & Perron, P. (2003). Computation and analysis of multiple
  structural change models. Journal of Applied Econometrics, 18(1), 1-22.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import linalg

logger = logging.getLogger(__name__)


class BaiPerron:
    """Bai-Perron Structural Break Detection.

    Detects multiple structural breaks in linear regression coefficients.

    Parameters
    ----------
    max_breaks : int
        Maximum number of breaks to consider
    min_segment : int
        Minimum segment length (as fraction of sample or absolute)
    trim : float
        Trimming fraction from ends
    significance : float
        Significance level for tests
    """

    def __init__(
        self,
        max_breaks: int = 5,
        min_segment: int = 15,
        trim: float = 0.15,
        significance: float = 0.05,
    ):
        self.max_breaks = max_breaks
        self.min_segment = min_segment
        self.trim = trim
        self.significance = significance

        # Results
        self.break_dates_: Optional[List[int]] = None
        self.n_breaks_: Optional[int] = None
        self.ssr_: Optional[float] = None
        self.regime_coefs_: Optional[Dict[int, np.ndarray]] = None
        self.sup_f_stats_: Optional[Dict[int, float]] = None
        self.dmax_stat_: Optional[float] = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dates: pd.Index = None,
    ) -> 'BaiPerron':
        """Detect structural breaks.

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

        # Compute minimum segment length
        h = max(self.min_segment, int(T * self.trim))

        # Add intercept
        X_const = np.column_stack([np.ones(T), X])
        n_params = K + 1

        # Compute sup-F statistics for 0 vs 1, 1 vs 2, etc.
        self.sup_f_stats_ = {}

        for m in range(1, self.max_breaks + 1):
            self.sup_f_stats_[m] = self._sup_f_test(X_const, y, m, h)

        # Use sequential procedure to determine number of breaks
        self.n_breaks_ = self._sequential_procedure(T)

        # Estimate break dates using dynamic programming
        if self.n_breaks_ > 0:
            self.break_dates_ = self._estimate_breaks(X_const, y, self.n_breaks_, h)
        else:
            self.break_dates_ = []

        # Estimate regime-specific coefficients
        self._estimate_regime_coefs(X_const, y)

        return self

    def _sup_f_test(
        self,
        X: np.ndarray,
        y: np.ndarray,
        m: int,
        h: int,
    ) -> float:
        """Compute sup-F statistic for m breaks vs m-1 breaks.

        Parameters
        ----------
        X : np.ndarray
            Design matrix with intercept
        y : np.ndarray
            Target vector
        m : int
            Number of breaks under alternative
        h : int
            Minimum segment length

        Returns
        -------
        float
            Sup-F statistic
        """
        T, K = X.shape

        # SSR under null (m-1 breaks)
        if m == 1:
            # Null is no breaks (single regime)
            ssr_0 = self._compute_ssr(X, y)
        else:
            # Null is m-1 breaks
            breaks_0 = self._estimate_breaks(X, y, m - 1, h)
            ssr_0 = self._compute_segmented_ssr(X, y, breaks_0)

        # Search for maximum F stat over all possible break configurations
        max_f = 0

        # Simplified: test single break at each position
        for t in range(h, T - h):
            # SSR with break at t
            ssr_1 = self._compute_segmented_ssr(X, y, [t])

            # F statistic
            if ssr_1 < ssr_0:
                f_stat = (ssr_0 - ssr_1) / m / (ssr_1 / (T - (m + 1) * K))
                max_f = max(max_f, f_stat)

        return max_f

    def _compute_ssr(self, X: np.ndarray, y: np.ndarray) -> float:
        """Compute SSR for single regime."""
        coef = linalg.lstsq(X, y)[0]
        resid = y - X @ coef
        return float(np.sum(resid ** 2))

    def _compute_segmented_ssr(
        self,
        X: np.ndarray,
        y: np.ndarray,
        breaks: List[int],
    ) -> float:
        """Compute total SSR across segments."""
        T = len(y)
        total_ssr = 0

        # Create segment boundaries
        boundaries = [0] + sorted(breaks) + [T]

        for i in range(len(boundaries) - 1):
            start, end = boundaries[i], boundaries[i + 1]
            if end - start >= X.shape[1]:  # Need enough obs
                X_seg = X[start:end]
                y_seg = y[start:end]
                total_ssr += self._compute_ssr(X_seg, y_seg)
            else:
                total_ssr += np.inf

        return total_ssr

    def _estimate_breaks(
        self,
        X: np.ndarray,
        y: np.ndarray,
        m: int,
        h: int,
    ) -> List[int]:
        """Estimate break dates via dynamic programming (simplified).

        For a full implementation, this would use Bai-Perron's
        efficient algorithm. This is a simplified grid search.
        """
        T = len(y)

        if m == 0:
            return []

        if m == 1:
            # Single break: find minimum SSR
            best_ssr = np.inf
            best_break = h

            for t in range(h, T - h):
                ssr = self._compute_segmented_ssr(X, y, [t])
                if ssr < best_ssr:
                    best_ssr = ssr
                    best_break = t

            return [best_break]

        # Multiple breaks: sequential estimation
        breaks = []
        remaining = list(range(h, T - h))

        for _ in range(m):
            best_ssr = np.inf
            best_break = None

            for t in remaining:
                # Check minimum segment constraint
                valid = True
                for b in breaks:
                    if abs(t - b) < h:
                        valid = False
                        break

                if valid:
                    test_breaks = sorted(breaks + [t])
                    ssr = self._compute_segmented_ssr(X, y, test_breaks)
                    if ssr < best_ssr:
                        best_ssr = ssr
                        best_break = t

            if best_break is not None:
                breaks.append(best_break)
                # Remove nearby points
                remaining = [r for r in remaining if abs(r - best_break) >= h]

        return sorted(breaks)

    def _sequential_procedure(self, T: int) -> int:
        """Determine number of breaks using sequential procedure."""
        # Use BIC-like criterion
        # Start with 0 breaks, accept more if significant improvement

        # Critical values (approximate, from Bai-Perron tables)
        # These are for sup-F(m|m-1) test at 5% level
        critical_values = {
            1: 8.58,   # 0 vs 1 break
            2: 10.13,  # 1 vs 2 breaks
            3: 11.14,  # 2 vs 3 breaks
            4: 11.83,  # 3 vs 4 breaks
            5: 12.25,  # 4 vs 5 breaks
        }

        n_breaks = 0
        for m in range(1, self.max_breaks + 1):
            if m in self.sup_f_stats_ and m in critical_values:
                if self.sup_f_stats_[m] > critical_values[m]:
                    n_breaks = m
                else:
                    break

        return n_breaks

    def _estimate_regime_coefs(self, X: np.ndarray, y: np.ndarray):
        """Estimate coefficients for each regime."""
        T = len(y)
        self.regime_coefs_ = {}

        boundaries = [0] + sorted(self.break_dates_) + [T]

        for i in range(len(boundaries) - 1):
            start, end = boundaries[i], boundaries[i + 1]
            X_seg = X[start:end]
            y_seg = y[start:end]

            if len(y_seg) >= X.shape[1]:
                coef = linalg.lstsq(X_seg, y_seg)[0]
                self.regime_coefs_[i] = coef
            else:
                self.regime_coefs_[i] = np.full(X.shape[1], np.nan)

    def get_break_dates(self, dates: pd.Index = None) -> List:
        """Get estimated break dates.

        Parameters
        ----------
        dates : pd.Index
            Date index

        Returns
        -------
        list
            Break dates (indices or actual dates)
        """
        if self.break_dates_ is None:
            raise ValueError("Must call fit() first")

        if dates is not None:
            return [dates[b] for b in self.break_dates_]
        return self.break_dates_

    def get_regime_coefficients(self) -> pd.DataFrame:
        """Get coefficients for each regime.

        Returns
        -------
        pd.DataFrame
            Coefficients by regime
        """
        if self.regime_coefs_ is None:
            raise ValueError("Must call fit() first")

        return pd.DataFrame(self.regime_coefs_).T

    def summary(self) -> Dict:
        """Return summary statistics."""
        if self.break_dates_ is None:
            return {}

        return {
            'n_breaks': self.n_breaks_,
            'break_dates': self.break_dates_,
            'sup_f_stats': self.sup_f_stats_,
            'regime_coefs': {
                k: v.tolist() if v is not None else None
                for k, v in self.regime_coefs_.items()
            },
        }


def detect_breaks(
    X: np.ndarray,
    y: np.ndarray,
    max_breaks: int = 5,
    dates: pd.Index = None,
) -> Dict:
    """Convenience function for break detection.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    max_breaks : int
        Maximum breaks to consider
    dates : pd.Index
        Date index

    Returns
    -------
    dict
        Break detection results
    """
    bp = BaiPerron(max_breaks=max_breaks)
    bp.fit(X, y, dates=dates)

    return {
        'n_breaks': bp.n_breaks_,
        'break_dates': bp.get_break_dates(dates),
        'regime_coefs': bp.get_regime_coefficients().to_dict(),
        'sup_f_stats': bp.sup_f_stats_,
    }
