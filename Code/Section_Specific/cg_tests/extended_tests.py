"""Extended Coibion-Gorodnichenko Tests.

Additional variants beyond the core CG tests:
- Asymmetric information rigidity (positive vs negative revisions)
- State-dependent rigidity (recession vs expansion)
- Rolling TVP estimates of rigidity
- GAM-based nonparametric tests
- Quantile regression tests
- Structural break robustness
- Cross-survey rigidity comparison

References:
    Coibion, O., & Gorodnichenko, Y. (2015). Information rigidity and the
    expectations formation process. American Economic Review, 105(8), 2644-78.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
from scipy import stats
import statsmodels.api as sm


@dataclass
class AsymmetricCGResult:
    """Result of asymmetric CG test."""

    beta_positive: float  # Rigidity for positive revisions
    beta_negative: float  # Rigidity for negative revisions
    se_positive: float
    se_negative: float
    p_value_positive: float
    p_value_negative: float
    p_value_difference: float  # Test for asymmetry
    n_positive: int
    n_negative: int
    interpretation: str


@dataclass
class StateDependentCGResult:
    """Result of state-dependent CG test."""

    beta_recession: float
    beta_expansion: float
    se_recession: float
    se_expansion: float
    p_value_recession: float
    p_value_expansion: float
    p_value_difference: float
    n_recession: int
    n_expansion: int
    interpretation: str


@dataclass
class RollingCGResult:
    """Result of rolling/TVP CG test."""

    betas: np.ndarray  # Time-varying rigidity estimates
    ses: np.ndarray  # Standard errors
    dates: Optional[np.ndarray]
    window_size: int
    mean_beta: float
    std_beta: float
    trend_coef: float  # Linear trend in beta
    trend_pvalue: float


@dataclass
class QuantileCGResult:
    """Result of quantile CG test."""

    quantiles: np.ndarray
    betas: np.ndarray  # Beta at each quantile
    ses: np.ndarray
    p_values: np.ndarray
    heterogeneity_test: float  # Test for quantile heterogeneity
    heterogeneity_pvalue: float


def asymmetric_cg_test(
    forecast_errors: np.ndarray,
    forecast_revisions: np.ndarray,
) -> AsymmetricCGResult:
    """Test for asymmetric information rigidity.

    Allows different rigidity for positive vs negative revisions:
        error_t = α + β⁺ * revision_t * I(revision > 0)
                    + β⁻ * revision_t * I(revision ≤ 0) + ε_t

    Args:
        forecast_errors: Forecast errors (actual - forecast).
        forecast_revisions: Forecast revisions (F_t - F_{t-1}).

    Returns:
        AsymmetricCGResult.
    """
    # Align arrays
    n = min(len(forecast_errors), len(forecast_revisions))
    errors = forecast_errors[-n:]
    revisions = forecast_revisions[-n:]

    # Remove NaN
    mask = ~(np.isnan(errors) | np.isnan(revisions))
    errors = errors[mask]
    revisions = revisions[mask]

    if len(errors) < 20:
        return AsymmetricCGResult(
            beta_positive=np.nan, beta_negative=np.nan,
            se_positive=np.nan, se_negative=np.nan,
            p_value_positive=np.nan, p_value_negative=np.nan,
            p_value_difference=np.nan,
            n_positive=0, n_negative=0,
            interpretation="Insufficient data"
        )

    # Create asymmetric regressors
    positive_mask = revisions > 0
    rev_positive = revisions * positive_mask
    rev_negative = revisions * (~positive_mask)

    # Regression
    X = np.column_stack([rev_positive, rev_negative])
    X = sm.add_constant(X)
    model = sm.OLS(errors, X)
    results = model.fit(cov_type='HC1')

    beta_pos = results.params[1]
    beta_neg = results.params[2]
    se_pos = results.bse[1]
    se_neg = results.bse[2]
    p_pos = results.pvalues[1]
    p_neg = results.pvalues[2]

    # Test for difference
    # H0: β⁺ = β⁻
    R = np.array([[0, 1, -1]])
    r = np.array([0])
    try:
        wald_test = results.wald_test((R, r))
        p_diff = float(wald_test.pvalue)
    except Exception:
        p_diff = np.nan

    # Interpretation
    if p_diff < 0.05:
        if beta_pos > beta_neg:
            interp = "Asymmetric rigidity: stronger under-reaction to positive news"
        else:
            interp = "Asymmetric rigidity: stronger under-reaction to negative news"
    else:
        interp = "No significant asymmetry in information rigidity"

    return AsymmetricCGResult(
        beta_positive=float(beta_pos),
        beta_negative=float(beta_neg),
        se_positive=float(se_pos),
        se_negative=float(se_neg),
        p_value_positive=float(p_pos),
        p_value_negative=float(p_neg),
        p_value_difference=p_diff,
        n_positive=int(np.sum(positive_mask)),
        n_negative=int(np.sum(~positive_mask)),
        interpretation=interp,
    )


def state_dependent_cg_test(
    forecast_errors: np.ndarray,
    forecast_revisions: np.ndarray,
    recession_indicator: np.ndarray,
) -> StateDependentCGResult:
    """Test for state-dependent information rigidity.

    Allows different rigidity in recession vs expansion:
        error_t = α + β_R * revision_t * I(recession)
                    + β_E * revision_t * I(expansion) + ε_t

    Args:
        forecast_errors: Forecast errors.
        forecast_revisions: Forecast revisions.
        recession_indicator: Binary indicator (1 = recession).

    Returns:
        StateDependentCGResult.
    """
    # Align arrays
    n = min(len(forecast_errors), len(forecast_revisions), len(recession_indicator))
    errors = forecast_errors[-n:]
    revisions = forecast_revisions[-n:]
    recession = recession_indicator[-n:].astype(bool)

    # Remove NaN
    mask = ~(np.isnan(errors) | np.isnan(revisions))
    errors = errors[mask]
    revisions = revisions[mask]
    recession = recession[mask]

    if len(errors) < 20:
        return StateDependentCGResult(
            beta_recession=np.nan, beta_expansion=np.nan,
            se_recession=np.nan, se_expansion=np.nan,
            p_value_recession=np.nan, p_value_expansion=np.nan,
            p_value_difference=np.nan,
            n_recession=0, n_expansion=0,
            interpretation="Insufficient data"
        )

    # Create state-dependent regressors
    rev_recession = revisions * recession
    rev_expansion = revisions * (~recession)

    # Regression
    X = np.column_stack([rev_recession, rev_expansion])
    X = sm.add_constant(X)
    model = sm.OLS(errors, X)
    results = model.fit(cov_type='HC1')

    beta_rec = results.params[1]
    beta_exp = results.params[2]
    se_rec = results.bse[1]
    se_exp = results.bse[2]
    p_rec = results.pvalues[1]
    p_exp = results.pvalues[2]

    # Test for difference
    R = np.array([[0, 1, -1]])
    r = np.array([0])
    try:
        wald_test = results.wald_test((R, r))
        p_diff = float(wald_test.pvalue)
    except Exception:
        p_diff = np.nan

    # Interpretation
    if p_diff < 0.05:
        if beta_rec > beta_exp:
            interp = "Higher rigidity during recessions"
        else:
            interp = "Higher rigidity during expansions"
    else:
        interp = "No significant state-dependence in rigidity"

    return StateDependentCGResult(
        beta_recession=float(beta_rec),
        beta_expansion=float(beta_exp),
        se_recession=float(se_rec),
        se_expansion=float(se_exp),
        p_value_recession=float(p_rec),
        p_value_expansion=float(p_exp),
        p_value_difference=p_diff,
        n_recession=int(np.sum(recession)),
        n_expansion=int(np.sum(~recession)),
        interpretation=interp,
    )


def rolling_cg_test(
    forecast_errors: np.ndarray,
    forecast_revisions: np.ndarray,
    window_size: int = 40,
    dates: Optional[np.ndarray] = None,
) -> RollingCGResult:
    """Compute rolling/time-varying CG rigidity estimates.

    Args:
        forecast_errors: Forecast errors.
        forecast_revisions: Forecast revisions.
        window_size: Rolling window size.
        dates: Optional date array for output.

    Returns:
        RollingCGResult with time-varying estimates.
    """
    # Align arrays
    n = min(len(forecast_errors), len(forecast_revisions))
    errors = forecast_errors[-n:]
    revisions = forecast_revisions[-n:]

    if dates is not None:
        dates = dates[-n:]

    n_windows = n - window_size + 1
    if n_windows < 5:
        return RollingCGResult(
            betas=np.array([]),
            ses=np.array([]),
            dates=None,
            window_size=window_size,
            mean_beta=np.nan,
            std_beta=np.nan,
            trend_coef=np.nan,
            trend_pvalue=np.nan,
        )

    betas = np.zeros(n_windows)
    ses = np.zeros(n_windows)
    out_dates = []

    for i in range(n_windows):
        err_window = errors[i:i + window_size]
        rev_window = revisions[i:i + window_size]

        # Remove NaN within window
        mask = ~(np.isnan(err_window) | np.isnan(rev_window))
        err_clean = err_window[mask]
        rev_clean = rev_window[mask]

        if len(err_clean) < 10:
            betas[i] = np.nan
            ses[i] = np.nan
        else:
            X = sm.add_constant(rev_clean)
            try:
                model = sm.OLS(err_clean, X)
                results = model.fit()
                betas[i] = results.params[1]
                ses[i] = results.bse[1]
            except Exception:
                betas[i] = np.nan
                ses[i] = np.nan

        if dates is not None:
            out_dates.append(dates[i + window_size - 1])

    # Summary statistics
    valid_betas = betas[~np.isnan(betas)]
    mean_beta = float(np.mean(valid_betas)) if len(valid_betas) > 0 else np.nan
    std_beta = float(np.std(valid_betas)) if len(valid_betas) > 0 else np.nan

    # Test for trend
    if len(valid_betas) >= 10:
        t = np.arange(len(betas))
        mask = ~np.isnan(betas)
        try:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                t[mask], betas[mask]
            )
            trend_coef = float(slope)
            trend_pvalue = float(p_value)
        except Exception:
            trend_coef = np.nan
            trend_pvalue = np.nan
    else:
        trend_coef = np.nan
        trend_pvalue = np.nan

    return RollingCGResult(
        betas=betas,
        ses=ses,
        dates=np.array(out_dates) if out_dates else None,
        window_size=window_size,
        mean_beta=mean_beta,
        std_beta=std_beta,
        trend_coef=trend_coef,
        trend_pvalue=trend_pvalue,
    )


def quantile_cg_test(
    forecast_errors: np.ndarray,
    forecast_revisions: np.ndarray,
    quantiles: Optional[List[float]] = None,
) -> QuantileCGResult:
    """Test CG relationship at different quantiles.

    Allows rigidity to vary across the distribution of errors.

    Args:
        forecast_errors: Forecast errors.
        forecast_revisions: Forecast revisions.
        quantiles: Quantiles to estimate (default: [0.1, 0.25, 0.5, 0.75, 0.9]).

    Returns:
        QuantileCGResult.
    """
    if quantiles is None:
        quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

    # Align arrays
    n = min(len(forecast_errors), len(forecast_revisions))
    errors = forecast_errors[-n:]
    revisions = forecast_revisions[-n:]

    # Remove NaN
    mask = ~(np.isnan(errors) | np.isnan(revisions))
    errors = errors[mask]
    revisions = revisions[mask]

    if len(errors) < 30:
        return QuantileCGResult(
            quantiles=np.array(quantiles),
            betas=np.full(len(quantiles), np.nan),
            ses=np.full(len(quantiles), np.nan),
            p_values=np.full(len(quantiles), np.nan),
            heterogeneity_test=np.nan,
            heterogeneity_pvalue=np.nan,
        )

    X = sm.add_constant(revisions)
    betas = []
    ses = []
    p_values = []

    for q in quantiles:
        try:
            model = sm.QuantReg(errors, X)
            results = model.fit(q=q)
            betas.append(results.params[1])
            ses.append(results.bse[1])
            p_values.append(results.pvalues[1])
        except Exception:
            betas.append(np.nan)
            ses.append(np.nan)
            p_values.append(np.nan)

    betas = np.array(betas)
    ses = np.array(ses)
    p_values = np.array(p_values)

    # Test for heterogeneity across quantiles
    valid_betas = betas[~np.isnan(betas)]
    if len(valid_betas) >= 3:
        # Simple F-like test based on variance
        var_betas = np.var(valid_betas, ddof=1)
        mean_se = np.nanmean(ses)
        if mean_se > 0:
            het_test = var_betas / (mean_se ** 2)
            # Approximate chi-squared
            het_pvalue = 1 - stats.chi2.cdf(het_test, len(valid_betas) - 1)
        else:
            het_test = np.nan
            het_pvalue = np.nan
    else:
        het_test = np.nan
        het_pvalue = np.nan

    return QuantileCGResult(
        quantiles=np.array(quantiles),
        betas=betas,
        ses=ses,
        p_values=p_values,
        heterogeneity_test=float(het_test) if not np.isnan(het_test) else np.nan,
        heterogeneity_pvalue=float(het_pvalue) if not np.isnan(het_pvalue) else np.nan,
    )


def cross_survey_rigidity_comparison(
    spf_errors: np.ndarray,
    spf_revisions: np.ndarray,
    michigan_errors: np.ndarray,
    michigan_revisions: np.ndarray,
) -> Dict:
    """Compare information rigidity across SPF and Michigan surveys.

    Args:
        spf_errors: SPF forecast errors.
        spf_revisions: SPF revisions.
        michigan_errors: Michigan forecast errors.
        michigan_revisions: Michigan revisions.

    Returns:
        Dictionary with comparison results.
    """
    from .run_cg import information_rigidity_test

    # Run CG test on each
    spf_result = information_rigidity_test(spf_errors, spf_revisions)
    mich_result = information_rigidity_test(michigan_errors, michigan_revisions)

    # Compare
    result = {
        "spf": spf_result,
        "michigan": mich_result,
    }

    if spf_result.get("status") == "success" and mich_result.get("status") == "success":
        beta_spf = spf_result["beta"]
        beta_mich = mich_result["beta"]
        se_spf = spf_result["se"]
        se_mich = mich_result["se"]

        # Test for difference (assuming independence)
        diff = beta_spf - beta_mich
        se_diff = np.sqrt(se_spf ** 2 + se_mich ** 2)
        z_stat = diff / se_diff if se_diff > 0 else 0
        p_diff = 2 * (1 - stats.norm.cdf(abs(z_stat)))

        result["comparison"] = {
            "beta_difference": float(diff),
            "se_difference": float(se_diff),
            "z_statistic": float(z_stat),
            "p_value": float(p_diff),
            "spf_more_rigid": beta_spf > beta_mich,
            "significant_difference": p_diff < 0.05,
        }

        if p_diff < 0.05:
            if beta_spf > beta_mich:
                result["interpretation"] = "SPF shows higher information rigidity than Michigan"
            else:
                result["interpretation"] = "Michigan shows higher information rigidity than SPF"
        else:
            result["interpretation"] = "No significant difference in rigidity between surveys"

    return result


def extended_cg_summary(results: Dict) -> Dict:
    """Summarize extended CG test results.

    Args:
        results: Dictionary of test results.

    Returns:
        Summary dictionary.
    """
    summary = {"tests_run": []}

    if "asymmetric" in results:
        r = results["asymmetric"]
        summary["tests_run"].append("asymmetric")
        summary["asymmetric"] = {
            "beta_positive": r.beta_positive,
            "beta_negative": r.beta_negative,
            "p_value_difference": r.p_value_difference,
            "interpretation": r.interpretation,
        }

    if "state_dependent" in results:
        r = results["state_dependent"]
        summary["tests_run"].append("state_dependent")
        summary["state_dependent"] = {
            "beta_recession": r.beta_recession,
            "beta_expansion": r.beta_expansion,
            "p_value_difference": r.p_value_difference,
            "interpretation": r.interpretation,
        }

    if "rolling" in results:
        r = results["rolling"]
        summary["tests_run"].append("rolling")
        summary["rolling"] = {
            "mean_beta": r.mean_beta,
            "std_beta": r.std_beta,
            "trend_coefficient": r.trend_coef,
            "trend_pvalue": r.trend_pvalue,
        }

    if "quantile" in results:
        r = results["quantile"]
        summary["tests_run"].append("quantile")
        summary["quantile"] = {
            "quantiles": r.quantiles.tolist(),
            "betas": r.betas.tolist(),
            "heterogeneity_pvalue": r.heterogeneity_pvalue,
        }

    return summary
