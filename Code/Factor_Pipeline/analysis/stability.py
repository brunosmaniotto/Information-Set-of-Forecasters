"""Factor Stability Analysis.

Tests whether the factor structure is stable over time.
If loadings change significantly, the underlying macro structure
may have shifted (e.g., pre-2008 vs post-2008).
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..methods.pca import factor_analysis

logger = logging.getLogger(__name__)


@dataclass
class StabilityResult:
    """Result of factor stability analysis."""

    n_windows: int
    window_size: int

    # Factor structure stability
    n_factors_by_window: List[int]
    n_factors_stable: bool  # Same number of factors selected

    # Loading stability (correlation of loading vectors across windows)
    loading_correlations: List[float]  # Correlations between adjacent windows
    avg_loading_correlation: float
    min_loading_correlation: float

    # Variance explained stability
    variance_explained_by_window: List[float]
    variance_explained_stable: bool  # Variance stable within ±10%

    # Break detection
    structural_breaks: List[int]  # Window indices with breaks
    n_breaks: int

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "n_windows": self.n_windows,
            "window_size": self.window_size,
            "n_factors_by_window": self.n_factors_by_window,
            "n_factors_stable": self.n_factors_stable,
            "loading_correlations": self.loading_correlations,
            "avg_loading_correlation": self.avg_loading_correlation,
            "min_loading_correlation": self.min_loading_correlation,
            "variance_explained_by_window": self.variance_explained_by_window,
            "variance_explained_stable": self.variance_explained_stable,
            "structural_breaks": self.structural_breaks,
            "n_breaks": self.n_breaks,
        }


def compute_loading_correlation(
    loadings1: np.ndarray,
    loadings2: np.ndarray,
) -> float:
    """Compute correlation between loading matrices.

    Uses absolute correlation since sign is arbitrary for factors.

    Parameters
    ----------
    loadings1 : np.ndarray
        Loadings from first period (n_features, n_factors)
    loadings2 : np.ndarray
        Loadings from second period

    Returns
    -------
    float
        Average absolute correlation across factors
    """
    n_factors = min(loadings1.shape[1], loadings2.shape[1])

    correlations = []
    for i in range(n_factors):
        # Compute correlation for each factor
        corr = np.abs(np.corrcoef(loadings1[:, i], loadings2[:, i])[0, 1])
        correlations.append(corr)

    return float(np.mean(correlations))


def detect_structural_breaks(
    loading_correlations: List[float],
    threshold: float = 0.7,
) -> List[int]:
    """Detect structural breaks based on loading correlation drops.

    Parameters
    ----------
    loading_correlations : list
        Correlations between adjacent windows
    threshold : float
        Correlation below this indicates a break

    Returns
    -------
    list
        Window indices with structural breaks
    """
    breaks = []
    for i, corr in enumerate(loading_correlations):
        if corr < threshold:
            breaks.append(i + 1)  # Break is at start of window i+1
    return breaks


def analyze_factor_stability(
    X: np.ndarray,
    window_size: int = 60,
    step_size: int = 20,
    n_factors: Optional[int] = None,
    selection_criterion: str = "IC2",
) -> StabilityResult:
    """Analyze factor structure stability over rolling windows.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_samples, n_features)
    window_size : int
        Rolling window size
    step_size : int
        Step between windows
    n_factors : int, optional
        Fixed number of factors (None = use Bai-Ng each window)
    selection_criterion : str
        IC criterion for factor selection

    Returns
    -------
    StabilityResult
    """
    n_samples = X.shape[0]
    n_windows = (n_samples - window_size) // step_size + 1

    if n_windows < 2:
        raise ValueError("Not enough data for stability analysis")

    n_factors_list = []
    variance_explained_list = []
    loadings_list = []

    for i in range(n_windows):
        start = i * step_size
        end = start + window_size

        X_window = X[start:end]

        # Fit factor model
        result = factor_analysis(
            X_window,
            n_factors=n_factors,
            selection_criterion=selection_criterion,
            apply_varimax=False,  # Compare unrotated loadings
        )

        n_factors_list.append(result.n_factors)
        variance_explained_list.append(float(result.cumulative_variance[-1]))
        loadings_list.append(result.loadings)

    # Compute loading correlations between adjacent windows
    loading_correlations = []
    for i in range(len(loadings_list) - 1):
        corr = compute_loading_correlation(loadings_list[i], loadings_list[i + 1])
        loading_correlations.append(corr)

    # Stability checks
    n_factors_stable = len(set(n_factors_list)) == 1

    var_range = max(variance_explained_list) - min(variance_explained_list)
    var_mean = np.mean(variance_explained_list)
    variance_stable = var_range / var_mean < 0.2 if var_mean > 0 else True

    # Break detection
    breaks = detect_structural_breaks(loading_correlations)

    return StabilityResult(
        n_windows=n_windows,
        window_size=window_size,
        n_factors_by_window=n_factors_list,
        n_factors_stable=n_factors_stable,
        loading_correlations=loading_correlations,
        avg_loading_correlation=float(np.mean(loading_correlations)) if loading_correlations else 1.0,
        min_loading_correlation=float(np.min(loading_correlations)) if loading_correlations else 1.0,
        variance_explained_by_window=variance_explained_list,
        variance_explained_stable=variance_stable,
        structural_breaks=breaks,
        n_breaks=len(breaks),
    )


def compare_subperiod_factors(
    X: np.ndarray,
    split_idx: int,
    n_factors: Optional[int] = None,
    period_names: Tuple[str, str] = ("Period 1", "Period 2"),
) -> Dict:
    """Compare factor structure between two subperiods.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    split_idx : int
        Index to split data
    n_factors : int, optional
        Number of factors
    period_names : tuple
        Names for the two periods

    Returns
    -------
    dict
        Comparison results
    """
    X1 = X[:split_idx]
    X2 = X[split_idx:]

    # Fit factors for each period
    result1 = factor_analysis(X1, n_factors=n_factors, apply_varimax=False)
    result2 = factor_analysis(X2, n_factors=n_factors, apply_varimax=False)

    # Compute correlation
    loading_corr = compute_loading_correlation(result1.loadings, result2.loadings)

    return {
        "period_1": {
            "name": period_names[0],
            "n_samples": len(X1),
            "n_factors": result1.n_factors,
            "variance_explained": float(result1.cumulative_variance[-1]),
        },
        "period_2": {
            "name": period_names[1],
            "n_samples": len(X2),
            "n_factors": result2.n_factors,
            "variance_explained": float(result2.cumulative_variance[-1]),
        },
        "loading_correlation": loading_corr,
        "same_n_factors": result1.n_factors == result2.n_factors,
        "structure_stable": loading_corr > 0.8,
    }
