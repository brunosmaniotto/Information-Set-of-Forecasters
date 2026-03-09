"""Private Information Tests for Section 4 (Gaps).

Tests whether forecast gaps (survey - benchmark) contain:
- Private information not captured in public features
- Marginal predictive content beyond ML-based forecasts
- Cross-forecaster information asymmetries

Methodology:
1. Gap Predictability: If gaps are fully predictable from public info,
   they contain no private information.
2. Marginal Information (Mincer-Zarnowitz): If gaps add predictive content
   beyond benchmark forecasts, they contain useful private information.
3. Cross-Forecaster: Compare information content across SPF vs Michigan.

Usage:
    python -m Code.Section_Specific.private_info.run_private_info --all
    python -m Code.Section_Specific.private_info.run_private_info --target michigan_1yr_pcbma_gap
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ...Utils.results import load_target_data
from ...Utils.io import save_json, load_json
from ...Utils.logging import setup_logger

logger = logging.getLogger(__name__)


def gap_predictability_test(
    gap: np.ndarray,
    X: np.ndarray,
    feature_names: List[str],
    n_features: int = 10,
) -> Dict:
    """Test whether gaps are predictable from public information.

    If gaps are fully explained by public features, they contain no
    private information - forecasters are just using available data.

    Args:
        gap: Forecast gap (survey - benchmark).
        X: Feature matrix (public information).
        feature_names: Names of features.
        n_features: Number of top features to test.

    Returns:
        Test results including R-squared and F-test.
    """
    # Select top features by correlation with gap
    n_feat = min(n_features, X.shape[1])
    correlations = np.array([
        abs(np.corrcoef(X[:, i], gap)[0, 1])
        if np.std(X[:, i]) > 1e-10 and not np.any(np.isnan(X[:, i]))
        else 0
        for i in range(X.shape[1])
    ])
    top_idx = np.argsort(correlations)[-n_feat:]
    X_sel = X[:, top_idx]
    feat_sel = [feature_names[i] for i in top_idx]

    # Remove NaN
    mask = ~np.isnan(gap)
    for j in range(X_sel.shape[1]):
        mask &= ~np.isnan(X_sel[:, j])

    X_sel = X_sel[mask]
    gap_clean = gap[mask]

    if len(gap_clean) < 20:
        return {"status": "insufficient_data", "n_obs": len(gap_clean)}

    # Regression: gap = alpha + beta * X + epsilon
    X_const = sm.add_constant(X_sel)
    model = sm.OLS(gap_clean, X_const)
    results = model.fit()

    # F-test for all coefficients
    f_stat = results.fvalue
    f_pvalue = results.f_pvalue

    # Individual feature significance
    significant_features = []
    for i, feat in enumerate(feat_sel):
        if results.pvalues[i + 1] < 0.05:  # +1 for constant
            significant_features.append({
                "feature": feat,
                "coef": float(results.params[i + 1]),
                "p_value": float(results.pvalues[i + 1]),
            })

    # Interpretation: High R^2 means gaps are predictable (no private info)
    r_squared = results.rsquared
    if r_squared > 0.5:
        interpretation = "Gaps highly predictable - limited private information"
    elif r_squared > 0.2:
        interpretation = "Gaps partially predictable - some private information"
    else:
        interpretation = "Gaps not well explained by public info - private information likely"

    return {
        "status": "success",
        "test": "gap_predictability",
        "r_squared": float(r_squared),
        "adj_r_squared": float(results.rsquared_adj),
        "f_stat": float(f_stat) if not np.isnan(f_stat) else None,
        "f_pvalue": float(f_pvalue) if not np.isnan(f_pvalue) else None,
        "n_obs": len(gap_clean),
        "n_features_tested": n_feat,
        "significant_predictors": significant_features,
        "private_info_likely": r_squared < 0.3,
        "interpretation": interpretation,
    }


def marginal_information_test(
    realized: np.ndarray,
    benchmark_forecast: np.ndarray,
    survey_forecast: np.ndarray,
) -> Dict:
    """Test whether survey forecasts add information beyond benchmarks.

    Uses Mincer-Zarnowitz-style regression:
        realized = alpha + beta1 * benchmark + beta2 * survey + epsilon

    If beta2 is significant, survey adds marginal information.
    If beta1 + beta2 = 1 and alpha = 0, forecasts are efficient.

    Args:
        realized: Realized inflation values.
        benchmark_forecast: Benchmark forecast (PC-BMA, BVAR, or ML Oracle).
        survey_forecast: Survey forecast (Michigan, SPF).

    Returns:
        Test results.
    """
    # Align arrays
    n = min(len(realized), len(benchmark_forecast), len(survey_forecast))
    realized = realized[-n:]
    benchmark = benchmark_forecast[-n:]
    survey = survey_forecast[-n:]

    # Remove NaN
    mask = ~(np.isnan(realized) | np.isnan(benchmark) | np.isnan(survey))
    realized = realized[mask]
    benchmark = benchmark[mask]
    survey = survey[mask]

    if len(realized) < 20:
        return {"status": "insufficient_data", "n_obs": len(realized)}

    # Regression: realized = alpha + beta1*benchmark + beta2*survey + epsilon
    X = np.column_stack([benchmark, survey])
    X_const = sm.add_constant(X)
    model = sm.OLS(realized, X_const)
    results = model.fit(cov_type='HC1')

    alpha = results.params[0]
    beta_benchmark = results.params[1]
    beta_survey = results.params[2]

    # Test: beta_survey = 0 (no marginal information)
    survey_t = results.tvalues[2]
    survey_p = results.pvalues[2]

    # Test: beta_benchmark + beta_survey = 1 (efficiency)
    beta_sum = beta_benchmark + beta_survey
    # Wald test for beta1 + beta2 = 1
    R = np.array([[0, 1, 1]])
    r = np.array([1])
    try:
        wald_test = results.wald_test((R, r))
        efficiency_f = float(wald_test.statistic)
        efficiency_p = float(wald_test.pvalue)
    except Exception:
        efficiency_f = None
        efficiency_p = None

    # Test: alpha = 0 (unbiased)
    alpha_t = results.tvalues[0]
    alpha_p = results.pvalues[0]

    # Interpretation
    if survey_p < 0.05:
        if beta_survey > 0:
            interpretation = "Survey adds positive marginal information"
        else:
            interpretation = "Survey adds negative marginal information (noisy)"
    else:
        interpretation = "Survey provides no marginal information beyond benchmark"

    return {
        "status": "success",
        "test": "marginal_information",
        "alpha": float(alpha),
        "alpha_pvalue": float(alpha_p),
        "beta_benchmark": float(beta_benchmark),
        "beta_benchmark_pvalue": float(results.pvalues[1]),
        "beta_survey": float(beta_survey),
        "beta_survey_pvalue": float(survey_p),
        "beta_sum": float(beta_sum),
        "efficiency_f_stat": efficiency_f,
        "efficiency_pvalue": efficiency_p,
        "r_squared": float(results.rsquared),
        "n_obs": len(realized),
        "has_marginal_info": survey_p < 0.05 and beta_survey > 0,
        "is_unbiased": alpha_p > 0.05,
        "is_efficient": efficiency_p > 0.05 if efficiency_p else None,
        "interpretation": interpretation,
    }


def encompassing_test(
    realized: np.ndarray,
    forecast_A: np.ndarray,
    forecast_B: np.ndarray,
    name_A: str = "A",
    name_B: str = "B",
) -> Dict:
    """Test whether one forecast encompasses another (Fair-Shiller test).

    If A encompasses B, then B adds no information beyond A.

    Args:
        realized: Realized values.
        forecast_A: First forecast.
        forecast_B: Second forecast.
        name_A: Name of first forecast.
        name_B: Name of second forecast.

    Returns:
        Encompassing test results.
    """
    # Align
    n = min(len(realized), len(forecast_A), len(forecast_B))
    r = realized[-n:]
    A = forecast_A[-n:]
    B = forecast_B[-n:]

    # Remove NaN
    mask = ~(np.isnan(r) | np.isnan(A) | np.isnan(B))
    r, A, B = r[mask], A[mask], B[mask]

    if len(r) < 20:
        return {"status": "insufficient_data"}

    # Regression: r = alpha + beta*A + gamma*B + epsilon
    X = np.column_stack([A, B])
    X_const = sm.add_constant(X)
    model = sm.OLS(r, X_const)
    results = model.fit(cov_type='HC1')

    beta_A = results.params[1]
    beta_B = results.params[2]
    p_A = results.pvalues[1]
    p_B = results.pvalues[2]

    # A encompasses B if beta_B = 0
    A_encompasses_B = p_B > 0.05
    # B encompasses A if beta_A = 0
    B_encompasses_A = p_A > 0.05

    if A_encompasses_B and not B_encompasses_A:
        interpretation = f"{name_A} encompasses {name_B}"
    elif B_encompasses_A and not A_encompasses_B:
        interpretation = f"{name_B} encompasses {name_A}"
    elif not A_encompasses_B and not B_encompasses_A:
        interpretation = "Neither forecast encompasses the other"
    else:
        interpretation = "Both forecasts encompass each other (equivalent)"

    return {
        "status": "success",
        "test": "encompassing",
        f"beta_{name_A}": float(beta_A),
        f"beta_{name_A}_pvalue": float(p_A),
        f"beta_{name_B}": float(beta_B),
        f"beta_{name_B}_pvalue": float(p_B),
        f"{name_A}_encompasses_{name_B}": A_encompasses_B,
        f"{name_B}_encompasses_{name_A}": B_encompasses_A,
        "n_obs": len(r),
        "interpretation": interpretation,
    }


def cross_forecaster_comparison(
    realized: np.ndarray,
    spf_forecast: np.ndarray,
    michigan_forecast: np.ndarray,
    benchmark_forecast: np.ndarray,
) -> Dict:
    """Compare information content across forecaster types.

    Tests whether professional (SPF) and household (Michigan) forecasters
    have different private information.

    Args:
        realized: Realized inflation.
        spf_forecast: SPF median forecast.
        michigan_forecast: Michigan median forecast.
        benchmark_forecast: Benchmark forecast.

    Returns:
        Cross-forecaster comparison results.
    """
    results = {}

    # Encompassing test: SPF vs Michigan
    results["spf_vs_michigan"] = encompassing_test(
        realized, spf_forecast, michigan_forecast,
        name_A="spf", name_B="michigan"
    )

    # Marginal info test for each
    results["spf_marginal"] = marginal_information_test(
        realized, benchmark_forecast, spf_forecast
    )
    results["michigan_marginal"] = marginal_information_test(
        realized, benchmark_forecast, michigan_forecast
    )

    # Overall comparison
    spf_has_info = results["spf_marginal"].get("has_marginal_info", False)
    mich_has_info = results["michigan_marginal"].get("has_marginal_info", False)

    if spf_has_info and mich_has_info:
        conclusion = "Both SPF and Michigan contain private information"
    elif spf_has_info:
        conclusion = "Only SPF contains significant private information"
    elif mich_has_info:
        conclusion = "Only Michigan contains significant private information"
    else:
        conclusion = "Neither forecaster shows significant private information"

    results["conclusion"] = conclusion

    return results


def run_private_info_for_target(
    target_name: str,
    data_dir: Path,
    output_dir: Path,
    benchmarks_dir: Path = None,
) -> Dict:
    """Run private information tests for a gap target.

    Args:
        target_name: Name of gap target (e.g., michigan_1yr_pcbma_gap).
        data_dir: Path to Input/Data/processed.
        output_dir: Path to Output/SectionSpecific/private_info.
        benchmarks_dir: Path to benchmark forecasts.

    Returns:
        Summary of private info test results.
    """
    logger.info(f"Running private info tests for {target_name}")

    # Parse target name to identify survey and benchmark
    # Format: {survey}_{horizon}_{benchmark}_gap
    parts = target_name.replace("_gap", "").split("_")

    # Load gap data
    try:
        X, gap, feature_names = load_target_data(target_name, data_dir)
    except Exception as e:
        logger.error(f"Failed to load gap data for {target_name}: {e}")
        return {"status": "failed", "error": str(e)}

    summary = {
        "target": target_name,
        "n_obs": len(gap),
    }

    target_output = output_dir / target_name
    target_output.mkdir(parents=True, exist_ok=True)

    # 1. Gap Predictability Test
    logger.info("  Running gap predictability test...")
    summary["gap_predictability"] = gap_predictability_test(
        gap, X, feature_names
    )

    # 2. Try to load component forecasts for marginal information test
    # This requires the survey forecast, benchmark, and realized
    try:
        # Load realized inflation
        realized_path = data_dir / "realized_inflation.csv"
        if realized_path.exists():
            realized_df = pd.read_csv(realized_path, index_col=0)
            realized = realized_df.iloc[:, 0].values

            # Try to infer survey and benchmark from target name
            # and load their forecasts
            # This is a simplified version - full implementation would
            # need proper forecast alignment

            summary["marginal_information"] = {
                "status": "skipped",
                "reason": "Component forecasts not loaded - needs implementation"
            }
        else:
            summary["marginal_information"] = {
                "status": "skipped",
                "reason": "Realized inflation not found"
            }
    except Exception as e:
        summary["marginal_information"] = {
            "status": "failed",
            "error": str(e)
        }

    # Overall assessment
    gap_pred = summary.get("gap_predictability", {})
    has_private_info = gap_pred.get("private_info_likely", False)

    summary["has_private_info"] = has_private_info
    summary["conclusion"] = (
        "Evidence of private information in forecast gaps"
        if has_private_info else
        "Gaps appear predictable from public information"
    )

    # Save results
    save_json(summary, target_output / "summary.json")
    logger.info(f"  Completed {target_name}: private info {'likely' if has_private_info else 'unlikely'}")

    return summary


def aggregate_results(output_dir: Path) -> pd.DataFrame:
    """Aggregate private info test results across targets.

    Args:
        output_dir: Path to Output/SectionSpecific/private_info.

    Returns:
        Summary DataFrame.
    """
    rows = []

    for target_dir in output_dir.iterdir():
        if not target_dir.is_dir():
            continue

        summary_path = target_dir / "summary.json"
        if not summary_path.exists():
            continue

        try:
            summary = load_json(summary_path)

            row = {
                "target": summary.get("target"),
                "has_private_info": summary.get("has_private_info", False),
                "n_obs": summary.get("n_obs"),
            }

            # Gap predictability
            gp = summary.get("gap_predictability", {})
            if gp.get("status") == "success":
                row["gap_r_squared"] = gp.get("r_squared")
                row["gap_f_pvalue"] = gp.get("f_pvalue")
                row["n_significant_predictors"] = len(gp.get("significant_predictors", []))

            # Marginal information
            mi = summary.get("marginal_information", {})
            if mi.get("status") == "success":
                row["beta_survey"] = mi.get("beta_survey")
                row["marginal_info_pvalue"] = mi.get("beta_survey_pvalue")
                row["has_marginal_info"] = mi.get("has_marginal_info", False)

            rows.append(row)

        except Exception as e:
            logger.warning(f"Failed to load summary for {target_dir.name}: {e}")

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Run private information tests"
    )
    parser.add_argument("--target", type=str, help="Single gap target")
    parser.add_argument("--all", action="store_true", help="Run on all Section 4 gap targets")
    parser.add_argument("--aggregate", action="store_true", help="Only aggregate")
    parser.add_argument("--data-dir", type=str, default="Input/Data/processed")
    parser.add_argument("--results-dir", type=str, default="Output/Forecasting")
    parser.add_argument("--output-dir", type=str,
                        default="Output/SectionSpecific/private_info")
    args = parser.parse_args()

    setup_logger("private_info")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Aggregation only
    if args.aggregate:
        logger.info("Running aggregation only...")
        agg = aggregate_results(output_dir)
        if not agg.empty:
            agg.to_csv(output_dir / "summary.csv", index=False)
            n_with_info = agg["has_private_info"].sum()
            logger.info(f"Private info found in {n_with_info}/{len(agg)} targets")
        return

    # Determine targets (Section 4 gap targets)
    data_dir = Path(args.data_dir)

    if args.all:
        from ...Utils.results import get_completed_targets
        completed = get_completed_targets(Path(args.results_dir))
        targets = [t for t in completed if "_gap" in t and "disagreement" not in t]
    elif args.target:
        targets = [args.target]
    else:
        parser.print_help()
        return

    if not targets:
        logger.error("No gap targets found")
        return

    logger.info(f"Running private info tests on {len(targets)} targets")

    for target in targets:
        run_private_info_for_target(target, data_dir, output_dir)

    # Aggregate
    logger.info("Aggregating results...")
    agg = aggregate_results(output_dir)
    if not agg.empty:
        agg.to_csv(output_dir / "summary.csv", index=False)
        n_with_info = agg["has_private_info"].sum()
        logger.info(f"Private info found in {n_with_info}/{len(agg)} targets")

    logger.info("Private info tests complete")


if __name__ == "__main__":
    main()
