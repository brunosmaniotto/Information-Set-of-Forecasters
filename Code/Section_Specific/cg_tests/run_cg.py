"""Coibion-Gorodnichenko Rational Expectations Tests.

Tests for Section 3 (Errors) based on:
- Coibion, O., & Gorodnichenko, Y. (2015). Information rigidity and the
  expectations formation process: A simple framework and new facts.
  American Economic Review, 105(8), 2644-78.

Tests:
1. Information Rigidity: Do forecast revisions predict forecast errors?
   E[error_t | revision_t] != 0 implies incomplete information updating

2. Full-Information Efficiency: Are errors predictable by public info?
   E[error_t | X_{t-1}] = 0 under FIRE (Full Information Rational Expectations)

3. Sticky Information Test: Do lagged revisions predict errors?
   Tests Mankiw-Reis sticky information model

Usage:
    python -m Code.Section_Specific.cg_tests.run_cg --all
    python -m Code.Section_Specific.cg_tests.run_cg --target michigan_1yr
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


def information_rigidity_test(
    forecast_errors: np.ndarray,
    forecast_revisions: np.ndarray,
) -> Dict:
    """Test for information rigidity via revision-error correlation.

    Under rational expectations with full information updating:
        E[error_t | revision_t] = 0

    Coibion-Gorodnichenko (2015) show that with noisy information:
        error_t = alpha + beta * revision_t + epsilon_t

    where beta reflects information rigidity (0 = full updating, 1 = no updating).

    Args:
        forecast_errors: Forecast errors (actual - forecast).
        forecast_revisions: Forecast revisions (F_t - F_{t-1}).

    Returns:
        Test results including coefficient, t-stat, and p-value.
    """
    # Align arrays (revisions are one period shorter)
    n = min(len(forecast_errors), len(forecast_revisions))
    errors = forecast_errors[-n:]
    revisions = forecast_revisions[-n:]

    # Remove NaN
    mask = ~(np.isnan(errors) | np.isnan(revisions))
    errors = errors[mask]
    revisions = revisions[mask]

    if len(errors) < 10:
        return {"status": "insufficient_data", "n_obs": len(errors)}

    # Regression: error_t = alpha + beta * revision_t + epsilon_t
    X = sm.add_constant(revisions)
    model = sm.OLS(errors, X)
    results = model.fit(cov_type='HC1')  # Heteroskedasticity-robust

    beta = results.params[1]
    se = results.bse[1]
    t_stat = results.tvalues[1]
    p_value = results.pvalues[1]

    # Interpretation
    if p_value < 0.05:
        if beta > 0:
            interpretation = "Information rigidity: revisions predict errors (under-reaction)"
        else:
            interpretation = "Over-reaction: negative revision-error correlation"
    else:
        interpretation = "No significant information rigidity"

    return {
        "status": "success",
        "test": "information_rigidity",
        "beta": float(beta),
        "se": float(se),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "r_squared": float(results.rsquared),
        "n_obs": len(errors),
        "reject_fire": p_value < 0.05,
        "interpretation": interpretation,
    }


def full_information_efficiency_test(
    forecast_errors: np.ndarray,
    X: np.ndarray,
    feature_names: List[str],
    n_features: int = 10,
) -> Dict:
    """Test whether forecast errors are predictable by public information.

    Under FIRE (Full Information Rational Expectations):
        E[error_t | X_{t-1}] = 0

    If lagged public information predicts errors, forecasters are not
    using all available information.

    Args:
        forecast_errors: Forecast errors.
        X: Feature matrix (public information).
        feature_names: Names of features.
        n_features: Number of top features to test.

    Returns:
        Test results.
    """
    # Select top features by correlation with errors
    n_feat = min(n_features, X.shape[1])
    correlations = np.array([
        abs(np.corrcoef(X[:, i], forecast_errors)[0, 1])
        if np.std(X[:, i]) > 1e-10 and not np.any(np.isnan(X[:, i]))
        else 0
        for i in range(X.shape[1])
    ])
    top_idx = np.argsort(correlations)[-n_feat:]
    X_sel = X[:, top_idx]
    feat_sel = [feature_names[i] for i in top_idx]

    # Lag features by one period
    X_lagged = X_sel[:-1]
    errors = forecast_errors[1:]

    # Remove NaN
    mask = ~np.isnan(errors)
    for j in range(X_lagged.shape[1]):
        mask &= ~np.isnan(X_lagged[:, j])

    X_lagged = X_lagged[mask]
    errors = errors[mask]

    if len(errors) < 20:
        return {"status": "insufficient_data", "n_obs": len(errors)}

    # Joint F-test: can lagged features predict errors?
    X_const = sm.add_constant(X_lagged)
    model = sm.OLS(errors, X_const)
    results = model.fit()

    # F-test for all coefficients (excluding constant)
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

    return {
        "status": "success",
        "test": "full_information_efficiency",
        "f_stat": float(f_stat) if not np.isnan(f_stat) else None,
        "f_pvalue": float(f_pvalue) if not np.isnan(f_pvalue) else None,
        "r_squared": float(results.rsquared),
        "n_obs": len(errors),
        "n_features_tested": n_feat,
        "reject_fire": f_pvalue < 0.05 if not np.isnan(f_pvalue) else False,
        "significant_predictors": significant_features,
        "interpretation": (
            "Errors predictable by public info (FIRE rejected)"
            if f_pvalue < 0.05 else "Errors not predictable (FIRE not rejected)"
        ) if not np.isnan(f_pvalue) else "Test inconclusive",
    }


def sticky_information_test(
    forecast_errors: np.ndarray,
    forecast_revisions: np.ndarray,
    max_lags: int = 4,
) -> Dict:
    """Test for sticky information using lagged revisions.

    Mankiw-Reis (2002) sticky information model predicts that
    lagged revisions should predict current errors if information
    updates arrive infrequently.

    Args:
        forecast_errors: Forecast errors.
        forecast_revisions: Forecast revisions.
        max_lags: Maximum lags of revisions to include.

    Returns:
        Test results.
    """
    # Align arrays to handle different lengths
    n = min(len(forecast_errors), len(forecast_revisions))
    errors_aligned = forecast_errors[-n:]
    revisions_aligned = forecast_revisions[-n:]

    # Build lagged revision matrix
    X_lags = []
    for lag in range(1, max_lags + 1):
        if lag < n:
            lagged = np.full(n, np.nan)
            lagged[lag:] = revisions_aligned[:-lag]
            X_lags.append(lagged)

    if not X_lags:
        return {"status": "insufficient_data"}

    X = np.column_stack(X_lags)

    # Remove NaN
    mask = ~np.isnan(errors_aligned)
    for j in range(X.shape[1]):
        mask &= ~np.isnan(X[:, j])

    X = X[mask]
    errors = errors_aligned[mask]

    if len(errors) < 15:
        return {"status": "insufficient_data", "n_obs": len(errors)}

    # Regression
    X_const = sm.add_constant(X)
    model = sm.OLS(errors, X_const)
    results = model.fit(cov_type='HC1')

    # Joint test on lagged revisions
    f_stat = results.fvalue
    f_pvalue = results.f_pvalue

    # Individual lag significance
    lag_results = []
    for i in range(max_lags):
        if i + 1 < len(results.params):
            lag_results.append({
                "lag": i + 1,
                "coef": float(results.params[i + 1]),
                "p_value": float(results.pvalues[i + 1]),
                "significant": results.pvalues[i + 1] < 0.05,
            })

    return {
        "status": "success",
        "test": "sticky_information",
        "f_stat": float(f_stat) if not np.isnan(f_stat) else None,
        "f_pvalue": float(f_pvalue) if not np.isnan(f_pvalue) else None,
        "r_squared": float(results.rsquared),
        "n_obs": len(errors),
        "max_lags": max_lags,
        "lag_results": lag_results,
        "reject_fire": f_pvalue < 0.05 if not np.isnan(f_pvalue) else False,
        "interpretation": (
            "Sticky information: lagged revisions predict errors"
            if f_pvalue < 0.05 else "No evidence of sticky information"
        ) if not np.isnan(f_pvalue) else "Test inconclusive",
    }


def run_cg_tests_for_target(
    target_name: str,
    data_dir: Path,
    output_dir: Path,
) -> Dict:
    """Run all CG tests for a Section 3 (error) target.

    Args:
        target_name: Name of error target (e.g., michigan_1yr_error).
        data_dir: Path to Input/Data/processed.
        output_dir: Path to Output/SectionSpecific/cg_tests.

    Returns:
        Summary of CG test results.
    """
    logger.info(f"Running CG tests for {target_name}")

    # Load error data
    try:
        X, errors, feature_names = load_target_data(target_name, data_dir)
    except Exception as e:
        logger.error(f"Failed to load data for {target_name}: {e}")
        return {"status": "failed", "error": str(e)}

    # For revision test, we need the level forecasts to compute revisions
    # Try to load the corresponding level target
    level_target = target_name.replace("_error", "")
    try:
        _, levels, _ = load_target_data(level_target, data_dir)
        # Compute revisions as changes in forecast
        revisions = np.diff(levels)
    except Exception:
        logger.warning(f"Could not load level data for revisions")
        revisions = None

    summary = {
        "target": target_name,
        "n_obs": len(errors),
    }

    target_output = output_dir / target_name
    target_output.mkdir(parents=True, exist_ok=True)

    # 1. Information Rigidity Test
    if revisions is not None and len(revisions) > 10:
        logger.info("  Running information rigidity test...")
        summary["information_rigidity"] = information_rigidity_test(errors, revisions)
    else:
        summary["information_rigidity"] = {"status": "skipped", "reason": "No revision data"}

    # 2. Full Information Efficiency Test
    logger.info("  Running full information efficiency test...")
    summary["full_information_efficiency"] = full_information_efficiency_test(
        errors, X, feature_names
    )

    # 3. Sticky Information Test
    if revisions is not None and len(revisions) > 10:
        logger.info("  Running sticky information test...")
        summary["sticky_information"] = sticky_information_test(errors, revisions)
    else:
        summary["sticky_information"] = {"status": "skipped", "reason": "No revision data"}

    # Overall assessment
    fire_rejected = False
    for test in ["information_rigidity", "full_information_efficiency", "sticky_information"]:
        if summary.get(test, {}).get("reject_fire", False):
            fire_rejected = True
            break

    summary["fire_rejected"] = fire_rejected
    summary["conclusion"] = (
        "Evidence against Full Information Rational Expectations"
        if fire_rejected else
        "No evidence against FIRE"
    )

    # Save results
    save_json(summary, target_output / "summary.json")
    logger.info(f"  Completed {target_name}: FIRE {'rejected' if fire_rejected else 'not rejected'}")

    return summary


def aggregate_results(output_dir: Path) -> pd.DataFrame:
    """Aggregate CG test results across targets.

    Args:
        output_dir: Path to Output/SectionSpecific/cg_tests.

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
                "fire_rejected": summary.get("fire_rejected", False),
            }

            # Information rigidity
            ir = summary.get("information_rigidity", {})
            if ir.get("status") == "success":
                row["ir_beta"] = ir.get("beta")
                row["ir_pvalue"] = ir.get("p_value")
                row["ir_significant"] = ir.get("reject_fire", False)

            # Full information efficiency
            fie = summary.get("full_information_efficiency", {})
            if fie.get("status") == "success":
                row["fie_f_pvalue"] = fie.get("f_pvalue")
                row["fie_significant"] = fie.get("reject_fire", False)

            # Sticky information
            si = summary.get("sticky_information", {})
            if si.get("status") == "success":
                row["si_f_pvalue"] = si.get("f_pvalue")
                row["si_significant"] = si.get("reject_fire", False)

            rows.append(row)

        except Exception as e:
            logger.warning(f"Failed to load summary for {target_dir.name}: {e}")

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Run Coibion-Gorodnichenko tests"
    )
    parser.add_argument("--target", type=str, help="Single error target")
    parser.add_argument("--all", action="store_true", help="Run on all Section 3 targets")
    parser.add_argument("--aggregate", action="store_true", help="Only aggregate")
    parser.add_argument("--data-dir", type=str, default="Input/Data/processed")
    parser.add_argument("--results-dir", type=str, default="Output/Forecasting")
    parser.add_argument("--output-dir", type=str,
                        default="Output/SectionSpecific/cg_tests")
    args = parser.parse_args()

    setup_logger("cg_tests")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Aggregation only
    if args.aggregate:
        logger.info("Running aggregation only...")
        agg = aggregate_results(output_dir)
        if not agg.empty:
            agg.to_csv(output_dir / "summary.csv", index=False)
            n_rejected = agg["fire_rejected"].sum()
            logger.info(f"FIRE rejected for {n_rejected}/{len(agg)} targets")
        return

    # Determine targets (Section 3 error targets)
    data_dir = Path(args.data_dir)

    if args.all:
        from ...Utils.results import get_completed_targets
        completed = get_completed_targets(Path(args.results_dir))
        targets = [t for t in completed if "_error" in t and "iqr" not in t and "std" not in t]
    elif args.target:
        targets = [args.target]
    else:
        parser.print_help()
        return

    if not targets:
        logger.error("No error targets found")
        return

    logger.info(f"Running CG tests on {len(targets)} targets")

    for target in targets:
        run_cg_tests_for_target(target, data_dir, output_dir)

    # Aggregate
    logger.info("Aggregating results...")
    agg = aggregate_results(output_dir)
    if not agg.empty:
        agg.to_csv(output_dir / "summary.csv", index=False)
        n_rejected = agg["fire_rejected"].sum()
        logger.info(f"FIRE rejected for {n_rejected}/{len(agg)} targets")

    logger.info("CG tests complete")


if __name__ == "__main__":
    main()
