"""Run Pipeline-Based Private Information Tests (Wave 4).

Tests whether survey forecasts contain private information using the full
forecasting pipeline + interpretability approach.

This is Wave 4 of the orchestration pipeline:
- Wave 1: Benchmarks (ML Oracle, PC-BMA, BVAR) - handled by Rationality_Benchmarks
- Wave 2: Main forecasting pipeline (125 targets)
- Wave 3: Post-forecasting analysis (interp, stat, dynamics, breaks)
- Wave 4: Private information tests (28 tests) - THIS MODULE

Usage:
    python -m Code.Section_Specific.private_info.run_pipeline_tests --all
    python -m Code.Section_Specific.private_info.run_pipeline_tests --survey michigan_1yr
    python -m Code.Section_Specific.private_info.run_pipeline_tests --cross-survey
    python -m Code.Section_Specific.private_info.run_pipeline_tests --target private_info_value_michigan_1yr_oracle
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .pipeline_tests import (
    survey_value_test,
    orthogonalized_test,
    cross_survey_test,
    summarize_private_info_results,
    PrivateInfoTestResult,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Survey configurations
SURVEYS = {
    "michigan_1yr": {"horizon": "4q", "benchmark_col": "michigan_1yr"},
    "michigan_5yr": {"horizon": "20q", "benchmark_col": "michigan_5yr"},
    "spf_1yr": {"horizon": "4q", "benchmark_col": "spf_1yr"},
    "spf_10yr": {"horizon": "40q", "benchmark_col": "spf_10yr"},
}

# Benchmarks for gap computation
BENCHMARKS = ["oracle", "pcbma", "bvar"]


def load_data(data_dir: Path) -> Dict:
    """Load features, survey forecasts, and realized inflation.

    Args:
        data_dir: Path to Input/Data/processed.

    Returns:
        Dictionary with features, surveys, realized, and benchmarks.
    """
    logger.info("Loading data...")

    # Features
    features_path = data_dir / "features_imputed.csv"
    features_df = pd.read_csv(features_path, parse_dates=["date"])
    features_df = features_df.set_index(features_df["date"].dt.to_period("Q"))

    # Survey levels
    surveys_path = data_dir / "survey_levels.csv"
    surveys_df = pd.read_csv(surveys_path, parse_dates=["date"])
    surveys_df = surveys_df.set_index(surveys_df["date"].dt.to_period("Q"))

    # Realized inflation
    actuals_path = data_dir.parent / "raw" / "actuals" / "realized_inflation.csv"
    if actuals_path.exists():
        realized_df = pd.read_csv(actuals_path, parse_dates=["date"])
        realized_df = realized_df.set_index(realized_df["date"].dt.to_period("Q"))
    else:
        # Try alternative location
        realized_df = None
        logger.warning("Realized inflation file not found")

    # Benchmarks — each file has multiple horizons (long format).
    # Pivot to wide format: one "forecast_{h}q" column per horizon,
    # indexed by unique quarter Period.
    benchmarks_dir = data_dir.parent / "benchmarks"
    benchmarks = {}
    for name in ["ml_oracle", "pcbma", "bvar"]:
        path = benchmarks_dir / f"{name}_forecasts.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)

        # Normalise date column
        if "forecast_origin" in df.columns:
            df["date"] = pd.to_datetime(df["forecast_origin"])
        elif "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        else:
            logger.warning(f"  {name}: no date column found, skipping")
            continue

        # Normalise forecast column
        if "forecast_mean" in df.columns:
            df["forecast"] = df["forecast_mean"]
        if "forecast" not in df.columns:
            logger.warning(f"  {name}: no forecast column found, skipping")
            continue

        # Pivot horizons from rows to columns
        df["quarter"] = df["date"].dt.to_period("Q")
        if "horizon" in df.columns:
            wide = df.pivot_table(
                index="quarter", columns="horizon", values="forecast", aggfunc="first"
            )
            wide.columns = [f"forecast_{int(h)}q" for h in wide.columns]
        else:
            wide = df.set_index("quarter")[["forecast"]].copy()
            wide = wide[~wide.index.duplicated(keep="first")]

        benchmarks[name] = wide

    logger.info(f"  Features: {features_df.shape}")
    logger.info(f"  Surveys: {surveys_df.shape}")
    logger.info(f"  Benchmarks loaded: {list(benchmarks.keys())}")

    return {
        "features": features_df,
        "surveys": surveys_df,
        "realized": realized_df,
        "benchmarks": benchmarks,
    }


def prepare_test_data(
    data: Dict,
    survey_name: str,
    benchmark_name: str = "oracle",
) -> Dict:
    """Prepare data for a specific survey/benchmark combination.

    Aligns features, surveys, and benchmarks to a common index (the
    intersection of quarters where all three are available) before
    converting to arrays.

    Args:
        data: Output from load_data().
        survey_name: Survey name (michigan_1yr, spf_1yr, etc.).
        benchmark_name: Benchmark name (oracle, pcbma, bvar).

    Returns:
        Dictionary with X, y_realized, survey_forecast, gap, feature_names.
    """
    config = SURVEYS[survey_name]
    horizon = config["horizon"]
    horizon_q = int(horizon.rstrip("q"))  # parse "4q" -> 4

    features_df = data["features"]
    surveys_df = data["surveys"]

    if survey_name not in surveys_df.columns:
        raise ValueError(f"Survey {survey_name} not found")

    # Common index: quarters present in both features and surveys (non-null)
    survey_valid = surveys_df[survey_name].dropna().index
    common_idx = features_df.index.intersection(survey_valid)

    # Realized inflation at horizon h: y_t = pi_{t+h}.
    # Priority: pre-computed realized_{h}q column, else shift cpi_headline_yoy
    # forward by h quarters. In either case we also DROP cpi_headline_yoy and
    # its lags from X, because y_t correlates mechanically with contemporaneous
    # cpi_headline_yoy and (more importantly) some lagged columns are literally
    # equal to y_t for some shifts (e.g., cpi_headline_yoy_L4Q == y_{t-4}).
    # Without this guard Wave 4 degenerates into predicting a feature with
    # itself; see Local/Sandbox/tvp_leakage_probe.py.
    realized_df = data["realized"]
    if realized_df is not None and f"realized_{horizon}" in realized_df.columns:
        y_realized = realized_df[f"realized_{horizon}"].reindex(common_idx).values
    elif "cpi_headline_yoy" in features_df.columns:
        y_shifted = features_df["cpi_headline_yoy"].shift(-horizon_q)
        y_realized = y_shifted.reindex(common_idx).values
    else:
        y_realized = None

    # Drop cpi_headline_yoy family from X to prevent self-leakage.
    feature_cols = [
        c for c in features_df.columns
        if c != "date" and not c.startswith("cpi_headline_yoy")
    ]
    X = features_df.loc[common_idx, feature_cols].values
    feature_names = feature_cols
    survey_forecast = surveys_df.loc[common_idx, survey_name].values

    # Guard: detect if y_realized accidentally matches any column of X to
    # float tolerance. This is what tripped TVP's RMSE to 5.3e-16 before the
    # fix -- a silent regression here would make the whole Wave 4 analysis
    # meaningless, so we prefer a loud failure.
    if y_realized is not None:
        y_finite = np.isfinite(y_realized)
        for j, fname in enumerate(feature_names):
            col = X[:, j]
            mask = y_finite & np.isfinite(col)
            if mask.sum() >= 10 and np.allclose(
                y_realized[mask], col[mask], atol=1e-8, rtol=1e-6
            ):
                raise ValueError(
                    f"Self-leakage in {survey_name}/{benchmark_name}: target "
                    f"matches feature '{fname}' to float tolerance. Check "
                    f"y_realized construction in prepare_test_data."
                )

    # Benchmark forecast for gap
    benchmark_key = "ml_oracle" if benchmark_name == "oracle" else benchmark_name
    gap = None
    if benchmark_key in data["benchmarks"]:
        bench_df = data["benchmarks"][benchmark_key]
        horizon_col = f"forecast_{horizon}"
        if horizon_col not in bench_df.columns:
            horizon_col = "forecast" if "forecast" in bench_df.columns else None
        if horizon_col:
            benchmark_forecast = bench_df[horizon_col].reindex(common_idx).values
            gap = survey_forecast - benchmark_forecast

    n = len(common_idx)

    return {
        "X": X[:n],
        "y_realized": y_realized[:n] if y_realized is not None else None,
        "survey_forecast": survey_forecast[:n],
        "gap": gap[:n] if gap is not None else None,
        "feature_names": feature_names,
        "index": common_idx,
    }


def run_all_tests(
    data_dir: Path,
    output_dir: Path,
    surveys: Optional[List[str]] = None,
    benchmarks: Optional[List[str]] = None,
    models: Optional[List[str]] = None,
) -> Dict[str, PrivateInfoTestResult]:
    """Run all private info tests.

    Args:
        data_dir: Path to Input/Data/processed.
        output_dir: Path to save results.
        surveys: List of surveys to test (default: all).
        benchmarks: List of benchmarks (default: all).
        models: List of models to use (default: all 18).

    Returns:
        Dictionary of all test results.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    data = load_data(data_dir)

    surveys_to_test = surveys or list(SURVEYS.keys())
    benchmarks_to_test = benchmarks or BENCHMARKS

    all_results = {}

    for survey_name in surveys_to_test:
        logger.info(f"\n{'='*60}")
        logger.info(f"Testing {survey_name}")
        logger.info("=" * 60)

        for benchmark_name in benchmarks_to_test:
            logger.info(f"\n--- Benchmark: {benchmark_name} ---")

            try:
                test_data = prepare_test_data(data, survey_name, benchmark_name)

                if test_data["y_realized"] is None:
                    logger.warning(f"  Skipping: no realized inflation data")
                    continue

                # Parse horizon string (e.g. "4q" -> 4) for HAC bandwidth
                h_quarters = int(SURVEYS[survey_name]["horizon"].rstrip("q"))

                # Test 1: Survey Value Test
                logger.info("\n[Test 1: Survey Value Test]")
                result_key = f"{survey_name}_{benchmark_name}_value"
                all_results[result_key] = survey_value_test(
                    X=test_data["X"],
                    y_realized=test_data["y_realized"],
                    survey_forecast=test_data["survey_forecast"],
                    feature_names=test_data["feature_names"],
                    survey_name=survey_name,
                    models=models,
                    h_quarters=h_quarters,
                )
                logger.info(f"  Conclusion: {all_results[result_key].conclusion}")

                # Test 2: Orthogonalized Test
                if test_data["gap"] is not None:
                    logger.info("\n[Test 2: Orthogonalized Test]")
                    result_key = f"{survey_name}_{benchmark_name}_orthog"
                    all_results[result_key] = orthogonalized_test(
                        X=test_data["X"],
                        y_realized=test_data["y_realized"],
                        gap=test_data["gap"],
                        feature_names=test_data["feature_names"],
                        survey_name=f"{survey_name}_gap_{benchmark_name}",
                        models=models,
                        h_quarters=h_quarters,
                    )
                    logger.info(f"  Conclusion: {all_results[result_key].conclusion}")

            except Exception as e:
                logger.error(f"  Error testing {survey_name}/{benchmark_name}: {e}")

    # Save results
    logger.info("\n" + "=" * 60)
    logger.info("Saving results...")

    # Summary table
    summary_df = summarize_private_info_results(all_results)
    summary_df.to_csv(output_dir / "private_info_summary.csv", index=False)

    # Detailed results as JSON
    detailed = {
        name: result.to_dict()
        for name, result in all_results.items()
    }
    with open(output_dir / "private_info_detailed.json", "w") as f:
        json.dump(detailed, f, indent=2, default=str)

    logger.info(f"Results saved to {output_dir}")

    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    print(summary_df.to_string(index=False))

    return all_results


def run_cross_survey(
    data_dir: Path,
    output_dir: Path,
    models: Optional[List[str]] = None,
) -> Dict:
    """Run cross-survey private info tests.

    Tests whether SPF and Michigan have different/complementary private info.

    Args:
        data_dir: Path to Input/Data/processed.
        output_dir: Path to save results.
        models: List of models to use.

    Returns:
        Cross-survey test results.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(data_dir)

    logger.info("\n" + "=" * 60)
    logger.info("Cross-Survey Private Information Test")
    logger.info("=" * 60)

    # Prepare data for 1-year horizon (both SPF and Michigan available)
    features_df = data["features"]
    surveys_df = data["surveys"]

    if "spf_1yr" not in surveys_df.columns or "michigan_1yr" not in surveys_df.columns:
        logger.error("Missing required survey columns for cross-survey test")
        return {}

    # Align all data to common index (features=177 rows, surveys=132 rows)
    spf_valid = surveys_df["spf_1yr"].dropna().index
    mich_valid = surveys_df["michigan_1yr"].dropna().index
    common_idx = features_df.index.intersection(spf_valid).intersection(mich_valid)

    # Drop cpi_headline_yoy family from features (see prepare_test_data for
    # rationale: it's mechanically related to the forward-shifted target).
    feature_cols = [
        c for c in features_df.columns
        if c != "date" and not c.startswith("cpi_headline_yoy")
    ]
    X = features_df.loc[common_idx, feature_cols].values

    spf_forecast = surveys_df.loc[common_idx, "spf_1yr"].values
    michigan_forecast = surveys_df.loc[common_idx, "michigan_1yr"].values

    # Get realized inflation (h=4 quarters ahead for the 1-year horizon)
    if data["realized"] is not None and "realized_4q" in data["realized"].columns:
        y_realized = data["realized"]["realized_4q"].reindex(common_idx).values
    elif "cpi_headline_yoy" in features_df.columns:
        y_shifted = features_df["cpi_headline_yoy"].shift(-4)
        y_realized = y_shifted.reindex(common_idx).values
    else:
        y_realized = None

    if y_realized is None:
        logger.error("Missing realized inflation for cross-survey test")
        return {}

    # Cross-survey test is run on the 1-year horizon (4 quarters), so pass
    # h_quarters=4 to the Diebold-Mariano HAC correction.
    results = cross_survey_test(
        X=X,
        y_realized=y_realized,
        survey1_forecast=spf_forecast,
        survey2_forecast=michigan_forecast,
        feature_names=feature_cols,
        survey1_name="spf_1yr",
        survey2_name="michigan_1yr",
        models=models,
        h_quarters=4,
    )

    # Save results
    summary_df = summarize_private_info_results(results)
    summary_df.to_csv(output_dir / "cross_survey_summary.csv", index=False)

    detailed = {
        name: result.to_dict()
        for name, result in results.items()
    }
    with open(output_dir / "cross_survey_detailed.json", "w") as f:
        json.dump(detailed, f, indent=2, default=str)

    logger.info(f"\nResults saved to {output_dir}")

    # Print summary
    logger.info("\nSUMMARY")
    print(summary_df.to_string(index=False))

    return results


def run_single_target(
    target_name: str,
    data_dir: Path,
    output_dir: Path,
    models: Optional[List[str]] = None,
) -> Optional[PrivateInfoTestResult]:
    """Run a single Wave 4 target by name.

    Args:
        target_name: Name of the target (e.g., "private_info_value_michigan_1yr_oracle").
        data_dir: Path to Input/Data/processed.
        output_dir: Path to save results.
        models: List of models to use.

    Returns:
        PrivateInfoTestResult or None if target not found.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(data_dir)

    # Parse target name to determine test type and parameters
    if target_name.startswith("private_info_value_"):
        # Survey value test
        parts = target_name.replace("private_info_value_", "").split("_")
        # e.g., "michigan_1yr_oracle" -> survey="michigan_1yr", benchmark="oracle"
        benchmark = parts[-1]
        survey = "_".join(parts[:-1])

        if survey not in SURVEYS:
            logger.error(f"Unknown survey: {survey}")
            return None

        test_data = prepare_test_data(data, survey, benchmark)
        if test_data["y_realized"] is None:
            logger.warning(f"No realized inflation data for {survey}")
            return None

        h_quarters = int(SURVEYS[survey]["horizon"].rstrip("q"))
        result = survey_value_test(
            X=test_data["X"],
            y_realized=test_data["y_realized"],
            survey_forecast=test_data["survey_forecast"],
            feature_names=test_data["feature_names"],
            survey_name=survey,
            models=models,
            h_quarters=h_quarters,
        )

    elif target_name.startswith("private_info_orthog_"):
        # Orthogonalized test
        parts = target_name.replace("private_info_orthog_", "").split("_")
        benchmark = parts[-1]
        survey = "_".join(parts[:-1])

        if survey not in SURVEYS:
            logger.error(f"Unknown survey: {survey}")
            return None

        test_data = prepare_test_data(data, survey, benchmark)
        if test_data["y_realized"] is None or test_data["gap"] is None:
            logger.warning(f"Missing data for orthogonalized test: {survey}/{benchmark}")
            return None

        h_quarters = int(SURVEYS[survey]["horizon"].rstrip("q"))
        result = orthogonalized_test(
            X=test_data["X"],
            y_realized=test_data["y_realized"],
            gap=test_data["gap"],
            feature_names=test_data["feature_names"],
            survey_name=f"{survey}_gap_{benchmark}",
            models=models,
            h_quarters=h_quarters,
        )

    elif target_name.startswith("private_info_cross_"):
        # Cross-survey test - run full cross-survey and extract relevant result
        results = run_cross_survey(data_dir, output_dir, models=models)
        # Map target name to result key
        if "spf_value" in target_name:
            result = results.get("spf_1yr_value")
        elif "michigan_value" in target_name:
            result = results.get("michigan_1yr_value")
        elif "spf_beyond_michigan" in target_name:
            result = results.get("spf_1yr_beyond_michigan_1yr")
        elif "michigan_beyond_spf" in target_name:
            result = results.get("michigan_1yr_beyond_spf_1yr")
        else:
            logger.error(f"Unknown cross-survey target: {target_name}")
            return None

    else:
        logger.error(f"Unknown target format: {target_name}")
        return None

    # Save individual result
    if result:
        result_path = output_dir / f"{target_name}_result.json"
        with open(result_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2, default=str)
        logger.info(f"Result saved to {result_path}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run pipeline-based private information tests (Wave 4)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all tests for all surveys",
    )
    parser.add_argument(
        "--survey",
        type=str,
        choices=list(SURVEYS.keys()),
        help="Run tests for a specific survey",
    )
    parser.add_argument(
        "--cross-survey",
        action="store_true",
        help="Run cross-survey comparison (SPF vs Michigan)",
    )
    parser.add_argument(
        "--target",
        type=str,
        help="Run a specific Wave 4 target by name",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="Input/Data/processed",
        help="Path to data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="Output/SectionSpecific/private_info_pipeline",
        help="Path to output directory",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        help="Specific models to run (default: all 18)",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    if args.target:
        # Run single target (for SLURM array jobs)
        run_single_target(args.target, data_dir, output_dir, models=args.models)
    elif args.cross_survey:
        run_cross_survey(data_dir, output_dir, models=args.models)
    elif args.survey:
        run_all_tests(
            data_dir, output_dir,
            surveys=[args.survey],
            models=args.models,
        )
    elif args.all:
        run_all_tests(data_dir, output_dir, models=args.models)
        # Also run cross-survey
        run_cross_survey(data_dir, output_dir, models=args.models)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
