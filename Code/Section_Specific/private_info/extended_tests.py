"""Extended Private Information Tests for Section 4 (Gaps).

Additional tests beyond core gap predictability:
- HLN Encompassing Test (Harvey-Leybourne-Newbold)
- Constrained Forecast Combination (weights sum to 1)
- Orthogonalized Regression (private info orthogonal to public)
- Cross-Survey Information Ranking

References:
    Harvey, D., Leybourne, S., & Newbold, P. (1998). Tests for forecast
    encompassing. Journal of Business & Economic Statistics, 16(2), 254-259.
"""

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy import stats
from scipy.optimize import minimize
import statsmodels.api as sm


@dataclass
class HLNEncompassingResult:
    """Result of Harvey-Leybourne-Newbold encompassing test."""

    # Does forecast A encompass B?
    a_encompasses_b: bool
    a_encompasses_b_stat: float
    a_encompasses_b_pvalue: float

    # Does forecast B encompass A?
    b_encompasses_a: bool
    b_encompasses_a_stat: float
    b_encompasses_a_pvalue: float

    # Modified Diebold-Mariano statistic
    dm_statistic: float
    dm_pvalue: float

    interpretation: str


@dataclass
class ConstrainedCombinationResult:
    """Result of constrained forecast combination."""

    # Unconstrained weights
    unconstrained_weights: Dict[str, float]
    unconstrained_r_squared: float

    # Constrained weights (sum to 1)
    constrained_weights: Dict[str, float]
    constrained_r_squared: float

    # Test: does constraint significantly reduce fit?
    constraint_f_stat: float
    constraint_pvalue: float

    # Optimal forecast
    optimal_is_constrained: bool
    interpretation: str


@dataclass
class OrthogonalizedResult:
    """Result of orthogonalized private info regression."""

    # Coefficient on orthogonalized gap
    gamma: float
    gamma_se: float
    gamma_pvalue: float

    # R-squared of orthogonalization
    orthog_r_squared: float

    # Incremental R-squared from private info
    incremental_r_squared: float

    has_private_info: bool
    interpretation: str


def hln_encompassing_test(
    realized: np.ndarray,
    forecast_a: np.ndarray,
    forecast_b: np.ndarray,
    name_a: str = "A",
    name_b: str = "B",
) -> HLNEncompassingResult:
    """Harvey-Leybourne-Newbold encompassing test.

    Tests whether one forecast encompasses another using a modified
    Diebold-Mariano approach that accounts for nested models.

    Args:
        realized: Realized values.
        forecast_a: First forecast.
        forecast_b: Second forecast.
        name_a: Name of first forecast.
        name_b: Name of second forecast.

    Returns:
        HLNEncompassingResult.
    """
    # Align arrays
    n = min(len(realized), len(forecast_a), len(forecast_b))
    y = realized[-n:]
    f_a = forecast_a[-n:]
    f_b = forecast_b[-n:]

    # Remove NaN
    mask = ~(np.isnan(y) | np.isnan(f_a) | np.isnan(f_b))
    y, f_a, f_b = y[mask], f_a[mask], f_b[mask]

    if len(y) < 20:
        return HLNEncompassingResult(
            a_encompasses_b=False, a_encompasses_b_stat=np.nan, a_encompasses_b_pvalue=np.nan,
            b_encompasses_a=False, b_encompasses_a_stat=np.nan, b_encompasses_a_pvalue=np.nan,
            dm_statistic=np.nan, dm_pvalue=np.nan,
            interpretation="Insufficient data"
        )

    # Forecast errors
    e_a = y - f_a
    e_b = y - f_b

    # HLN test: A encompasses B if E[e_a * (e_a - e_b)] = 0
    # Under H0 (A encompasses B), e_a * (e_a - e_b) has mean zero
    d_ab = e_a * (e_a - e_b)
    d_ba = e_b * (e_b - e_a)

    # t-statistics
    t_ab = np.mean(d_ab) / (np.std(d_ab, ddof=1) / np.sqrt(len(d_ab)))
    t_ba = np.mean(d_ba) / (np.std(d_ba, ddof=1) / np.sqrt(len(d_ba)))

    # Two-sided p-values
    p_ab = 2 * (1 - stats.t.cdf(abs(t_ab), len(d_ab) - 1))
    p_ba = 2 * (1 - stats.t.cdf(abs(t_ba), len(d_ba) - 1))

    # A encompasses B if we cannot reject H0
    a_encompasses_b = p_ab > 0.05
    b_encompasses_a = p_ba > 0.05

    # Standard DM test for comparison
    d = e_a ** 2 - e_b ** 2
    dm_stat = np.mean(d) / (np.std(d, ddof=1) / np.sqrt(len(d)))
    dm_pvalue = 2 * (1 - stats.t.cdf(abs(dm_stat), len(d) - 1))

    # Interpretation
    if a_encompasses_b and not b_encompasses_a:
        interp = f"{name_a} encompasses {name_b}: {name_b} adds no information"
    elif b_encompasses_a and not a_encompasses_b:
        interp = f"{name_b} encompasses {name_a}: {name_a} adds no information"
    elif a_encompasses_b and b_encompasses_a:
        interp = "Mutual encompassing: forecasts are equivalent"
    else:
        interp = "Neither forecast encompasses the other: both contain unique information"

    return HLNEncompassingResult(
        a_encompasses_b=a_encompasses_b,
        a_encompasses_b_stat=float(t_ab),
        a_encompasses_b_pvalue=float(p_ab),
        b_encompasses_a=b_encompasses_a,
        b_encompasses_a_stat=float(t_ba),
        b_encompasses_a_pvalue=float(p_ba),
        dm_statistic=float(dm_stat),
        dm_pvalue=float(dm_pvalue),
        interpretation=interp,
    )


def constrained_forecast_combination(
    realized: np.ndarray,
    forecasts: Dict[str, np.ndarray],
    constraint: str = "sum_to_one",
) -> ConstrainedCombinationResult:
    """Estimate optimal forecast combination with constraints.

    Unconstrained: y = Σ w_i * f_i + ε
    Constrained: y = Σ w_i * f_i + ε, where Σ w_i = 1

    Args:
        realized: Realized values.
        forecasts: Dictionary of forecast_name -> forecast array.
        constraint: Type of constraint ("sum_to_one", "positive", "both").

    Returns:
        ConstrainedCombinationResult.
    """
    names = list(forecasts.keys())
    n_forecasts = len(names)

    # Align arrays
    n = min(len(realized), *[len(f) for f in forecasts.values()])
    y = realized[-n:]
    F = np.column_stack([forecasts[name][-n:] for name in names])

    # Remove NaN
    mask = ~np.isnan(y)
    for j in range(n_forecasts):
        mask &= ~np.isnan(F[:, j])
    y, F = y[mask], F[mask]

    if len(y) < 20:
        return ConstrainedCombinationResult(
            unconstrained_weights={}, unconstrained_r_squared=np.nan,
            constrained_weights={}, constrained_r_squared=np.nan,
            constraint_f_stat=np.nan, constraint_pvalue=np.nan,
            optimal_is_constrained=False,
            interpretation="Insufficient data"
        )

    # Unconstrained OLS
    model_unc = sm.OLS(y, F)
    results_unc = model_unc.fit()
    w_unc = results_unc.params
    r2_unc = results_unc.rsquared

    unconstrained_weights = {name: float(w) for name, w in zip(names, w_unc)}

    # Constrained estimation
    def objective(w):
        pred = F @ w
        return np.sum((y - pred) ** 2)

    # Constraints
    constraints = []
    if constraint in ("sum_to_one", "both"):
        constraints.append({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})

    bounds = None
    if constraint in ("positive", "both"):
        bounds = [(0, None) for _ in range(n_forecasts)]

    # Optimize
    w0 = np.ones(n_forecasts) / n_forecasts
    result = minimize(objective, w0, method='SLSQP', bounds=bounds, constraints=constraints)
    w_con = result.x

    # Constrained R-squared
    ss_res_con = result.fun
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2_con = 1 - ss_res_con / ss_tot

    constrained_weights = {name: float(w) for name, w in zip(names, w_con)}

    # F-test for constraint
    ss_res_unc = np.sum(results_unc.resid ** 2)
    df1 = 1  # One constraint
    df2 = len(y) - n_forecasts
    f_stat = ((ss_res_con - ss_res_unc) / df1) / (ss_res_unc / df2)
    f_pvalue = 1 - stats.f.cdf(f_stat, df1, df2)

    # Interpretation
    if f_pvalue > 0.05:
        interp = "Constraint does not significantly reduce fit - constrained combination is valid"
        optimal = True
    else:
        interp = "Constraint significantly reduces fit - unconstrained weights preferred"
        optimal = False

    return ConstrainedCombinationResult(
        unconstrained_weights=unconstrained_weights,
        unconstrained_r_squared=float(r2_unc),
        constrained_weights=constrained_weights,
        constrained_r_squared=float(r2_con),
        constraint_f_stat=float(f_stat),
        constraint_pvalue=float(f_pvalue),
        optimal_is_constrained=optimal,
        interpretation=interp,
    )


def orthogonalized_private_info_test(
    realized: np.ndarray,
    survey_forecast: np.ndarray,
    benchmark_forecast: np.ndarray,
    public_features: np.ndarray,
) -> OrthogonalizedResult:
    """Test for private information using orthogonalized gaps.

    Step 1: Orthogonalize gap w.r.t. public features
        gap_t = X_t * β + ν_t  →  gap_orthog = ν̂_t

    Step 2: Test if orthogonalized gap predicts realized
        y_t = α + γ * gap_orthog_t + ε_t

    If γ ≠ 0, gap contains info beyond public features (private info).

    Args:
        realized: Realized inflation.
        survey_forecast: Survey forecast.
        benchmark_forecast: Benchmark forecast.
        public_features: Public information feature matrix.

    Returns:
        OrthogonalizedResult.
    """
    # Compute gap
    n = min(len(realized), len(survey_forecast), len(benchmark_forecast), len(public_features))
    y = realized[-n:]
    gap = (survey_forecast - benchmark_forecast)[-n:]
    X = public_features[-n:]

    # Remove NaN
    mask = ~np.isnan(y) & ~np.isnan(gap)
    for j in range(X.shape[1]):
        mask &= ~np.isnan(X[:, j])
    y, gap, X = y[mask], gap[mask], X[mask]

    if len(y) < 30:
        return OrthogonalizedResult(
            gamma=np.nan, gamma_se=np.nan, gamma_pvalue=np.nan,
            orthog_r_squared=np.nan, incremental_r_squared=np.nan,
            has_private_info=False,
            interpretation="Insufficient data"
        )

    # Step 1: Orthogonalize gap
    X_const = sm.add_constant(X)
    model_orthog = sm.OLS(gap, X_const)
    results_orthog = model_orthog.fit()
    gap_orthog = results_orthog.resid  # Orthogonalized gap
    orthog_r2 = results_orthog.rsquared

    # Step 2: Test orthogonalized gap
    gap_orthog_const = sm.add_constant(gap_orthog)
    model_test = sm.OLS(y, gap_orthog_const)
    results_test = model_test.fit(cov_type='HC1')

    gamma = results_test.params[1]
    gamma_se = results_test.bse[1]
    gamma_pvalue = results_test.pvalues[1]

    # Incremental R-squared
    # Compare: y ~ X vs y ~ X + gap_orthog
    model_base = sm.OLS(y, X_const)
    results_base = model_base.fit()
    r2_base = results_base.rsquared

    X_with_gap = np.column_stack([X_const, gap_orthog])
    model_full = sm.OLS(y, X_with_gap)
    results_full = model_full.fit()
    r2_full = results_full.rsquared

    incremental_r2 = r2_full - r2_base

    # Interpretation
    has_private = gamma_pvalue < 0.05
    if has_private:
        if gamma > 0:
            interp = "Gap contains positive private information beyond public features"
        else:
            interp = "Gap contains negative private information (noise or contrarian)"
    else:
        interp = "No significant private information in gap after orthogonalization"

    return OrthogonalizedResult(
        gamma=float(gamma),
        gamma_se=float(gamma_se),
        gamma_pvalue=float(gamma_pvalue),
        orthog_r_squared=float(orthog_r2),
        incremental_r_squared=float(incremental_r2),
        has_private_info=has_private,
        interpretation=interp,
    )


def cross_survey_information_ranking(
    realized: np.ndarray,
    survey_forecasts: Dict[str, np.ndarray],
    benchmark_forecast: np.ndarray,
) -> Dict:
    """Rank surveys by private information content.

    For each survey, compute marginal information beyond benchmark,
    then rank by information content.

    Args:
        realized: Realized values.
        survey_forecasts: Dict of survey_name -> forecast array.
        benchmark_forecast: Benchmark forecast.

    Returns:
        Ranking results.
    """
    from .run_private_info import marginal_information_test

    results = {}
    rankings = []

    for name, forecast in survey_forecasts.items():
        try:
            mi_result = marginal_information_test(realized, benchmark_forecast, forecast)
            results[name] = mi_result

            if mi_result.get("status") == "success":
                rankings.append({
                    "survey": name,
                    "beta_survey": mi_result.get("beta_survey", 0),
                    "p_value": mi_result.get("beta_survey_pvalue", 1),
                    "has_info": mi_result.get("has_marginal_info", False),
                })
        except Exception as e:
            results[name] = {"status": "failed", "error": str(e)}

    # Sort by beta_survey (higher = more private info)
    rankings.sort(key=lambda x: x["beta_survey"], reverse=True)

    return {
        "individual_results": results,
        "ranking": rankings,
        "top_survey": rankings[0]["survey"] if rankings else None,
        "surveys_with_private_info": [r["survey"] for r in rankings if r["has_info"]],
    }


def extended_private_info_summary(results: Dict) -> Dict:
    """Summarize extended private info test results.

    Args:
        results: Dictionary of test results.

    Returns:
        Summary dictionary.
    """
    summary = {"tests_run": []}

    if "hln_encompassing" in results:
        r = results["hln_encompassing"]
        summary["tests_run"].append("hln_encompassing")
        summary["hln_encompassing"] = {
            "a_encompasses_b": r.a_encompasses_b,
            "b_encompasses_a": r.b_encompasses_a,
            "interpretation": r.interpretation,
        }

    if "constrained_combination" in results:
        r = results["constrained_combination"]
        summary["tests_run"].append("constrained_combination")
        summary["constrained_combination"] = {
            "constrained_weights": r.constrained_weights,
            "constraint_pvalue": r.constraint_pvalue,
            "interpretation": r.interpretation,
        }

    if "orthogonalized" in results:
        r = results["orthogonalized"]
        summary["tests_run"].append("orthogonalized")
        summary["orthogonalized"] = {
            "gamma": r.gamma,
            "gamma_pvalue": r.gamma_pvalue,
            "incremental_r_squared": r.incremental_r_squared,
            "has_private_info": r.has_private_info,
            "interpretation": r.interpretation,
        }

    if "cross_survey_ranking" in results:
        r = results["cross_survey_ranking"]
        summary["tests_run"].append("cross_survey_ranking")
        summary["cross_survey_ranking"] = {
            "ranking": r.get("ranking", []),
            "top_survey": r.get("top_survey"),
            "surveys_with_private_info": r.get("surveys_with_private_info", []),
        }

    return summary
