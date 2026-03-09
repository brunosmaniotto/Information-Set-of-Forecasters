"""Cross-Survey Factor Analysis.

Compare how Michigan (household) and SPF (professional) expectations
relate to common factors. Tests whether the same factors predict
both surveys, and whether the loadings differ.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from ..methods.pca import factor_analysis

logger = logging.getLogger(__name__)


@dataclass
class CrossSurveyFactorResult:
    """Result of cross-survey factor comparison."""

    # Common factors
    n_factors: int
    variance_explained: float

    # Michigan relationship
    michigan_r2: float
    michigan_factor_coefs: np.ndarray
    michigan_top_factors: List[int]  # Most predictive factors

    # SPF relationship
    spf_r2: float
    spf_factor_coefs: np.ndarray
    spf_top_factors: List[int]

    # Comparison
    coefficient_correlation: float  # Do they load similarly on factors?
    same_top_factor: bool
    r2_ratio: float  # michigan_r2 / spf_r2

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "n_factors": self.n_factors,
            "variance_explained": self.variance_explained,
            "michigan_r2": self.michigan_r2,
            "michigan_factor_coefs": self.michigan_factor_coefs.tolist(),
            "michigan_top_factors": self.michigan_top_factors,
            "spf_r2": self.spf_r2,
            "spf_factor_coefs": self.spf_factor_coefs.tolist(),
            "spf_top_factors": self.spf_top_factors,
            "coefficient_correlation": self.coefficient_correlation,
            "same_top_factor": self.same_top_factor,
            "r2_ratio": self.r2_ratio,
        }


def regress_on_factors(
    y: np.ndarray,
    factors: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Regress target on factors using OLS.

    Parameters
    ----------
    y : np.ndarray
        Target variable
    factors : np.ndarray
        Factor scores

    Returns
    -------
    tuple
        (R2, coefficients)
    """
    from sklearn.linear_model import LinearRegression

    # Remove NaNs
    mask = ~np.isnan(y)
    y_clean = y[mask]
    factors_clean = factors[mask]

    if len(y_clean) < 10:
        return 0.0, np.zeros(factors.shape[1])

    model = LinearRegression()
    model.fit(factors_clean, y_clean)

    y_pred = model.predict(factors_clean)
    ss_res = np.sum((y_clean - y_pred) ** 2)
    ss_tot = np.sum((y_clean - np.mean(y_clean)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return r2, model.coef_


def compare_survey_factor_loadings(
    X: np.ndarray,
    y_michigan: np.ndarray,
    y_spf: np.ndarray,
    n_factors: Optional[int] = None,
    feature_names: Optional[List[str]] = None,
) -> CrossSurveyFactorResult:
    """Compare how Michigan and SPF load on common factors.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y_michigan : np.ndarray
        Michigan expectations
    y_spf : np.ndarray
        SPF expectations
    n_factors : int, optional
        Number of factors
    feature_names : list, optional
        Feature names

    Returns
    -------
    CrossSurveyFactorResult
    """
    # Extract common factors
    pca_result = factor_analysis(
        X,
        n_factors=n_factors,
        apply_varimax=True,
        feature_names=feature_names,
    )

    factors = pca_result.factors
    n_factors_used = pca_result.n_factors
    var_explained = float(pca_result.cumulative_variance[-1])

    # Regress each survey on factors
    michigan_r2, michigan_coefs = regress_on_factors(y_michigan, factors)
    spf_r2, spf_coefs = regress_on_factors(y_spf, factors)

    # Top factors for each survey
    michigan_top = list(np.argsort(np.abs(michigan_coefs))[::-1][:3])
    spf_top = list(np.argsort(np.abs(spf_coefs))[::-1][:3])

    # Compare coefficients
    coef_corr = float(np.corrcoef(michigan_coefs, spf_coefs)[0, 1])
    same_top = michigan_top[0] == spf_top[0]
    r2_ratio = michigan_r2 / spf_r2 if spf_r2 > 0 else np.inf

    return CrossSurveyFactorResult(
        n_factors=n_factors_used,
        variance_explained=var_explained,
        michigan_r2=michigan_r2,
        michigan_factor_coefs=michigan_coefs,
        michigan_top_factors=michigan_top,
        spf_r2=spf_r2,
        spf_factor_coefs=spf_coefs,
        spf_top_factors=spf_top,
        coefficient_correlation=coef_corr,
        same_top_factor=same_top,
        r2_ratio=r2_ratio,
    )


def analyze_factor_gap_prediction(
    X: np.ndarray,
    y_gap: np.ndarray,
    n_factors: Optional[int] = None,
) -> Dict:
    """Analyze which factors predict the Michigan-SPF gap.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y_gap : np.ndarray
        Michigan - SPF gap
    n_factors : int, optional
        Number of factors

    Returns
    -------
    dict
        Analysis results
    """
    pca_result = factor_analysis(X, n_factors=n_factors, apply_varimax=True)
    factors = pca_result.factors

    r2, coefs = regress_on_factors(y_gap, factors)

    # Identify factors that predict the gap
    predictive_factors = []
    for i, coef in enumerate(coefs):
        # Simple t-test (approximate)
        se = np.std(factors[:, i]) * np.sqrt(1 - r2) / np.sqrt(len(factors))
        t_stat = coef / se if se > 0 else 0
        p_val = 2 * (1 - stats.t.cdf(abs(t_stat), len(factors) - len(coefs) - 1))

        predictive_factors.append({
            "factor": i,
            "coefficient": float(coef),
            "t_statistic": float(t_stat),
            "p_value": float(p_val),
            "significant": p_val < 0.05,
        })

    # Sort by absolute coefficient
    predictive_factors.sort(key=lambda x: abs(x["coefficient"]), reverse=True)

    return {
        "r2": r2,
        "n_factors": pca_result.n_factors,
        "predictive_factors": predictive_factors,
        "n_significant": sum(1 for f in predictive_factors if f["significant"]),
    }


def decompose_survey_difference(
    X: np.ndarray,
    y_michigan: np.ndarray,
    y_spf: np.ndarray,
    n_factors: Optional[int] = None,
) -> Dict:
    """Decompose difference between surveys using factor structure.

    Asks: Is the Michigan-SPF gap explained by different loadings
    on the same factors, or by different factor values?

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y_michigan : np.ndarray
        Michigan expectations
    y_spf : np.ndarray
        SPF expectations
    n_factors : int, optional
        Number of factors

    Returns
    -------
    dict
        Decomposition results
    """
    pca_result = factor_analysis(X, n_factors=n_factors, apply_varimax=True)
    factors = pca_result.factors

    # Get coefficients
    _, michigan_coefs = regress_on_factors(y_michigan, factors)
    _, spf_coefs = regress_on_factors(y_spf, factors)

    # Coefficient difference
    coef_diff = michigan_coefs - spf_coefs

    # Contribution of each factor to the gap
    # gap = sum_k (beta_michigan_k - beta_spf_k) * factor_k
    factor_contributions = []
    for k in range(len(coef_diff)):
        contribution = coef_diff[k] * factors[:, k]
        avg_contribution = float(np.mean(np.abs(contribution)))
        factor_contributions.append({
            "factor": k,
            "coefficient_diff": float(coef_diff[k]),
            "avg_abs_contribution": avg_contribution,
        })

    # Sort by contribution
    factor_contributions.sort(key=lambda x: x["avg_abs_contribution"], reverse=True)

    # Total explained gap
    predicted_gap = factors @ coef_diff
    actual_gap = y_michigan - y_spf

    # How much of the gap variance is explained by factor loading differences?
    mask = ~(np.isnan(actual_gap) | np.isnan(predicted_gap))
    if np.sum(mask) > 10:
        corr = np.corrcoef(actual_gap[mask], predicted_gap[mask])[0, 1]
        gap_r2 = corr ** 2
    else:
        gap_r2 = 0.0

    return {
        "n_factors": pca_result.n_factors,
        "factor_contributions": factor_contributions,
        "gap_r2_from_loading_diff": gap_r2,
        "avg_coefficient_diff": float(np.mean(np.abs(coef_diff))),
        "max_coefficient_diff": float(np.max(np.abs(coef_diff))),
    }
