"""Factor Sufficiency Comparison Utilities.

Compare factor-only models vs full-feature models to test whether
a small number of factors captures sufficient information for prediction.

If factors perform nearly as well as full features, interpretation is:
"Forecasters respond to broad macroeconomic conditions (a 'state of the
economy' construct), not to specific indicators."
"""

import logging
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Any

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class SufficiencyComparison:
    """Result of factor sufficiency comparison for a single model."""

    model_name: str
    n_features: int
    n_factors: int

    # Performance metrics
    full_rmse: float
    factor_rmse: float
    full_r2: Optional[float] = None
    factor_r2: Optional[float] = None

    # Comparison metrics
    rmse_ratio: float = 0.0  # factor_rmse / full_rmse (lower = factors sufficient)
    rmse_increase_pct: float = 0.0  # (factor - full) / full * 100

    # Statistical test
    dm_statistic: Optional[float] = None  # Diebold-Mariano test
    dm_pvalue: Optional[float] = None

    # Interpretation
    is_sufficient: bool = False  # factors within threshold of full

    def __post_init__(self):
        """Compute derived metrics."""
        if self.full_rmse > 0:
            self.rmse_ratio = self.factor_rmse / self.full_rmse
            self.rmse_increase_pct = (self.factor_rmse - self.full_rmse) / self.full_rmse * 100

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "model_name": self.model_name,
            "n_features": self.n_features,
            "n_factors": self.n_factors,
            "full_rmse": self.full_rmse,
            "factor_rmse": self.factor_rmse,
            "full_r2": self.full_r2,
            "factor_r2": self.factor_r2,
            "rmse_ratio": self.rmse_ratio,
            "rmse_increase_pct": self.rmse_increase_pct,
            "dm_statistic": self.dm_statistic,
            "dm_pvalue": self.dm_pvalue,
            "is_sufficient": self.is_sufficient,
        }


def diebold_mariano_test(
    e1: np.ndarray,
    e2: np.ndarray,
    h: int = 1,
) -> Tuple[float, float]:
    """Diebold-Mariano test for equal predictive accuracy.

    Tests H0: E[d_t] = 0 where d_t = L(e1_t) - L(e2_t)
    Using squared loss: d_t = e1_t^2 - e2_t^2

    Args:
        e1: Errors from model 1.
        e2: Errors from model 2.
        h: Forecast horizon.

    Returns:
        Tuple of (DM statistic, p-value).
        Positive statistic means model 2 is better.
    """
    d = e1 ** 2 - e2 ** 2
    n = len(d)

    if n < 10:
        return np.nan, np.nan

    mean_d = np.mean(d)

    # HAC variance estimate (Newey-West style)
    gamma_0 = np.var(d, ddof=1)
    var_d = gamma_0

    for k in range(1, min(h, n - 1)):
        gamma_k = np.cov(d[:-k], d[k:])[0, 1] if len(d) > k else 0
        var_d += 2 * (1 - k / h) * gamma_k

    # DM statistic
    if var_d > 0:
        dm_stat = mean_d / np.sqrt(var_d / n)
    else:
        dm_stat = 0.0

    # Two-sided p-value (normal approximation)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    return float(dm_stat), float(p_value)


def create_comparison(
    model_name: str,
    factor_rmse: float,
    full_rmse: float,
    n_factors: int,
    n_features: int,
    factor_r2: Optional[float] = None,
    full_r2: Optional[float] = None,
    factor_errors: Optional[np.ndarray] = None,
    full_errors: Optional[np.ndarray] = None,
    threshold: float = 1.1,
) -> SufficiencyComparison:
    """Create a sufficiency comparison for a single model.

    Args:
        model_name: Name of the model.
        factor_rmse: RMSE using factors only.
        full_rmse: RMSE using all features.
        n_factors: Number of factors used.
        n_features: Number of original features.
        factor_r2: R² using factors (optional).
        full_r2: R² using all features (optional).
        factor_errors: Prediction errors from factor model (for DM test).
        full_errors: Prediction errors from full model (for DM test).
        threshold: RMSE ratio threshold for sufficiency (default 1.1 = within 10%).

    Returns:
        SufficiencyComparison object.
    """
    # Diebold-Mariano test if errors provided
    dm_stat, dm_pval = None, None
    if factor_errors is not None and full_errors is not None:
        dm_stat, dm_pval = diebold_mariano_test(full_errors, factor_errors)

    # Check sufficiency
    is_sufficient = (factor_rmse / full_rmse) < threshold if full_rmse > 0 else False

    return SufficiencyComparison(
        model_name=model_name,
        n_features=n_features,
        n_factors=n_factors,
        full_rmse=full_rmse,
        factor_rmse=factor_rmse,
        full_r2=full_r2,
        factor_r2=factor_r2,
        dm_statistic=dm_stat,
        dm_pvalue=dm_pval,
        is_sufficient=is_sufficient,
    )


def create_sufficiency_table(
    comparisons: Dict[str, SufficiencyComparison],
) -> pd.DataFrame:
    """Create summary table of sufficiency comparisons.

    Args:
        comparisons: Dict of model_name -> SufficiencyComparison.

    Returns:
        Summary DataFrame.
    """
    rows = [comp.to_dict() for comp in comparisons.values()]
    return pd.DataFrame(rows)


def summarize_comparisons(
    comparisons: Dict[str, SufficiencyComparison],
    threshold: float = 1.1,
) -> Dict[str, Any]:
    """Summarize sufficiency comparison results.

    Args:
        comparisons: Dict of model_name -> SufficiencyComparison.
        threshold: RMSE ratio threshold for sufficiency.

    Returns:
        Summary statistics dictionary.
    """
    if not comparisons:
        return {"status": "no_data", "n_models": 0}

    n_models = len(comparisons)
    n_sufficient = sum(1 for c in comparisons.values() if c.is_sufficient)

    ratios = [c.rmse_ratio for c in comparisons.values()]
    mean_ratio = np.mean(ratios)
    median_ratio = np.median(ratios)

    # Sort by ratio (best to worst)
    sorted_comps = sorted(comparisons.items(), key=lambda x: x[1].rmse_ratio)

    return {
        "n_models": n_models,
        "n_sufficient": n_sufficient,
        "pct_sufficient": n_sufficient / n_models if n_models > 0 else 0,
        "threshold": threshold,
        "mean_rmse_ratio": float(mean_ratio),
        "median_rmse_ratio": float(median_ratio),
        "min_rmse_ratio": float(min(ratios)),
        "max_rmse_ratio": float(max(ratios)),
        "best_model": sorted_comps[0][0] if sorted_comps else None,
        "best_ratio": sorted_comps[0][1].rmse_ratio if sorted_comps else None,
        "worst_model": sorted_comps[-1][0] if sorted_comps else None,
        "worst_ratio": sorted_comps[-1][1].rmse_ratio if sorted_comps else None,
        "conclusion": (
            "Factors appear sufficient for most models"
            if n_sufficient >= n_models * 0.5
            else "Full features outperform factors for most models"
        ),
    }


def compare_across_targets(
    target_results: Dict[str, Dict[str, SufficiencyComparison]],
) -> pd.DataFrame:
    """Create cross-target comparison table.

    Args:
        target_results: Dict of target_name -> model_name -> SufficiencyComparison.

    Returns:
        Wide-format DataFrame with targets as rows, models as columns.
    """
    rows = []
    for target, model_comps in target_results.items():
        row = {"target": target}
        for model_name, comp in model_comps.items():
            row[f"{model_name}_ratio"] = comp.rmse_ratio
            row[f"{model_name}_sufficient"] = comp.is_sufficient
        rows.append(row)

    return pd.DataFrame(rows)
