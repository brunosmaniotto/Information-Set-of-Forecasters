"""Run Factor Sufficiency Tests (Wave 5).

Tests whether k factors (extracted via PCA) can predict survey expectations
as well as the full 200+ feature set. Uses all 18 models for fair comparison.

Key Question: Do forecasters respond to broad macro factors or specific indicators?

This is Wave 5 of the orchestration pipeline:
- Wave 1: Benchmarks (ML Oracle, PC-BMA, BVAR)
- Wave 2: Main forecasting pipeline (125 targets, full features)
- Wave 3: Post-forecasting analysis (interp, stat, dynamics, breaks)
- Wave 4: Private information tests (28 tests)
- Wave 5: Factor sufficiency tests (THIS MODULE)

Usage:
    python -m Code.Factor_Pipeline.run_factors --all
    python -m Code.Factor_Pipeline.run_factors --target factor_sufficiency_michigan_1yr
    python -m Code.Factor_Pipeline.run_factors --survey michigan_1yr
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import pickle

import numpy as np
import pandas as pd

from .sufficiency.factor_only_models import (
    run_sufficiency_test,
    compare_factor_vs_full,
    summarize_sufficiency,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Surveys to test factor sufficiency on
FACTOR_SUFFICIENCY_SURVEYS = [
    "michigan_1yr",
    "michigan_5yr",
    "spf_1yr",
    "spf_10yr",
]

# Also test on errors (optional)
FACTOR_SUFFICIENCY_ERRORS = [
    "michigan_1yr_error",
    "michigan_5yr_error",
    "spf_1yr_error",
    "spf_10yr_error",
]


def load_wave2_results(
    target: str,
    results_dir: Path,
) -> Optional[Dict[str, float]]:
    """Load Wave 2 forecasting results for comparison.

    Args:
        target: Target name (e.g., "michigan_1yr").
        results_dir: Path to Output/Forecasting.

    Returns:
        Dict of model_name -> RMSE, or None if not found.
    """
    # Try to load checkpoint
    checkpoint_path = results_dir / target / f"{target}_checkpoint.pkl"
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "rb") as f:
                checkpoint = pickle.load(f)

            # Extract RMSE for each model from TargetCheckpoint dataclass
            full_rmse = {}
            models = getattr(checkpoint, "completed_models", None)
            if models is None and isinstance(checkpoint, dict):
                models = checkpoint.get("model_results", checkpoint.get("completed_models"))
            if models:
                for model_name, result in models.items():
                    # ModelResult stores metrics in eval_metrics dict
                    if hasattr(result, "eval_metrics") and isinstance(result.eval_metrics, dict):
                        rmse = result.eval_metrics.get("rmse")
                        if rmse is not None:
                            full_rmse[model_name] = rmse
                            continue
                    # Fallback: direct attribute or dict access
                    if isinstance(result, dict) and "rmse" in result:
                        full_rmse[model_name] = result["rmse"]
                    elif hasattr(result, "rmse"):
                        full_rmse[model_name] = result.rmse

            if full_rmse:
                logger.info(f"Loaded {len(full_rmse)} model results from Wave 2")
                return full_rmse
            else:
                logger.warning(f"Checkpoint found but no RMSE values extracted")
        except Exception as e:
            logger.warning(f"Failed to load checkpoint: {e}")

    # Try to load from CSV summary
    summary_path = results_dir / target / f"{target}_model_summary.csv"
    if summary_path.exists():
        try:
            df = pd.read_csv(summary_path)
            if "model" in df.columns and "rmse" in df.columns:
                full_rmse = dict(zip(df["model"], df["rmse"]))
                logger.info(f"Loaded {len(full_rmse)} model results from summary CSV")
                return full_rmse
        except Exception as e:
            logger.warning(f"Failed to load summary CSV: {e}")

    logger.warning(f"No Wave 2 results found for {target}")
    return None


def load_data(data_dir: Path) -> Dict:
    """Load features and survey data.

    Args:
        data_dir: Path to Input/Data/processed.

    Returns:
        Dictionary with features and surveys DataFrames.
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

    # Survey errors
    errors_path = data_dir / "survey_errors.csv"
    if errors_path.exists():
        errors_df = pd.read_csv(errors_path, parse_dates=["date"])
        errors_df = errors_df.set_index(errors_df["date"].dt.to_period("Q"))
    else:
        errors_df = None

    logger.info(f"  Features: {features_df.shape}")
    logger.info(f"  Surveys: {surveys_df.shape}")

    return {
        "features": features_df,
        "surveys": surveys_df,
        "errors": errors_df,
    }


def prepare_data_for_target(
    data: Dict,
    target: str,
    train_ratio: float = 0.7,
) -> Optional[Dict]:
    """Prepare train/test data for a target.

    Args:
        data: Output from load_data().
        target: Target name.
        train_ratio: Train/test split ratio.

    Returns:
        Dict with X_train, X_test, y_train, y_test, feature_names.
    """
    features_df = data["features"]

    # Get target column
    if "_error" in target:
        if data["errors"] is None:
            return None
        if target not in data["errors"].columns:
            return None
        target_df = data["errors"]
        y_col = target
    else:
        if target not in data["surveys"].columns:
            return None
        target_df = data["surveys"]
        y_col = target

    # Align indices
    common_idx = features_df.index.intersection(target_df.index)

    # Get feature matrix
    feature_cols = [c for c in features_df.columns if c != "date"]
    X = features_df.loc[common_idx, feature_cols].values
    y = target_df.loc[common_idx, y_col].values

    # Remove NaN
    mask = ~np.isnan(y)
    for j in range(X.shape[1]):
        mask &= ~np.isnan(X[:, j])

    X = X[mask]
    y = y[mask]

    if len(y) < 50:
        logger.warning(f"Insufficient data for {target}: {len(y)} observations")
        return None

    # Train/test split
    n = len(y)
    n_train = int(n * train_ratio)

    return {
        "X_train": X[:n_train],
        "X_test": X[n_train:],
        "y_train": y[:n_train],
        "y_test": y[n_train:],
        "feature_names": feature_cols,
        "n_obs": n,
    }


def run_factor_sufficiency_for_target(
    target: str,
    data_dir: Path,
    results_dir: Path,
    output_dir: Path,
    n_factors: Optional[int] = None,
    selection_criterion: str = "IC2",
    models: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run factor sufficiency test for a single target.

    Args:
        target: Target name (e.g., "michigan_1yr").
        data_dir: Path to Input/Data/processed.
        results_dir: Path to Output/Forecasting (Wave 2 results).
        output_dir: Path to save results.
        n_factors: Number of factors (None = Bai-Ng selection).
        selection_criterion: Bai-Ng criterion.
        models: List of models to run.

    Returns:
        Dictionary with sufficiency test results.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"\n{'='*60}")
    logger.info(f"Factor Sufficiency Test: {target}")
    logger.info("=" * 60)

    # Load data
    data = load_data(data_dir)

    # Prepare data for target
    test_data = prepare_data_for_target(data, target)
    if test_data is None:
        logger.error(f"Could not prepare data for {target}")
        return {"status": "failed", "error": "data_preparation_failed"}

    logger.info(f"Data: {test_data['n_obs']} observations")
    logger.info(f"Features: {len(test_data['feature_names'])}")

    # Load Wave 2 results for comparison
    full_rmse = load_wave2_results(target, results_dir)

    # Run sufficiency test on factors
    logger.info("\nRunning factor sufficiency test...")
    factor_results = run_sufficiency_test(
        X_train=test_data["X_train"],
        y_train=test_data["y_train"],
        X_test=test_data["X_test"],
        y_test=test_data["y_test"],
        n_factors=n_factors,
        selection_criterion=selection_criterion,
        feature_names=test_data["feature_names"],
        models=models,
    )

    logger.info(f"\nFactors extracted: {factor_results['n_factors']}")
    logger.info(f"Explained variance: {factor_results['explained_variance']:.1%}")

    # Compare to full-feature results
    comparison = {}
    summary = {}
    if full_rmse:
        logger.info("\nComparing to Wave 2 (full-feature) results...")
        comparison = compare_factor_vs_full(
            factor_results["model_results"],
            full_rmse,
        )
        summary = summarize_sufficiency(comparison)

        logger.info(f"  Models compared: {summary.get('n_models', 0)}")
        logger.info(f"  Factors sufficient: {summary.get('n_sufficient', 0)}/{summary.get('n_models', 0)}")
        logger.info(f"  Mean RMSE ratio: {summary.get('mean_rmse_ratio', 0):.3f}")
        logger.info(f"  Conclusion: {summary.get('conclusion', 'N/A')}")
    else:
        logger.warning("No Wave 2 results for comparison")

    # Compile results
    results = {
        "target": target,
        "n_obs": test_data["n_obs"],
        "n_features": len(test_data["feature_names"]),
        "n_factors": factor_results["n_factors"],
        "explained_variance": factor_results["explained_variance"],
        "selection_method": factor_results["selection_method"],
        "n_models_succeeded": factor_results["n_models_succeeded"],
        "n_models_failed": factor_results["n_models_failed"],
        "factor_model_results": {
            name: result.to_dict()
            for name, result in factor_results["model_results"].items()
        },
        "comparison": comparison,
        "summary": summary,
        "status": "success",
    }

    # Save results
    result_path = output_dir / f"factor_sufficiency_{target}.json"
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"\nResults saved to {result_path}")

    return results


def run_all_factor_tests(
    data_dir: Path,
    results_dir: Path,
    output_dir: Path,
    targets: Optional[List[str]] = None,
    n_factors: Optional[int] = None,
    models: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run factor sufficiency tests for all targets.

    Args:
        data_dir: Path to Input/Data/processed.
        results_dir: Path to Output/Forecasting.
        output_dir: Path to save results.
        targets: List of targets (default: all survey levels).
        n_factors: Number of factors.
        models: List of models to run.

    Returns:
        Dictionary with all test results.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    targets_to_run = targets or FACTOR_SUFFICIENCY_SURVEYS
    all_results = {}

    for target in targets_to_run:
        try:
            result = run_factor_sufficiency_for_target(
                target=target,
                data_dir=data_dir,
                results_dir=results_dir,
                output_dir=output_dir,
                n_factors=n_factors,
                models=models,
            )
            all_results[target] = result
        except Exception as e:
            logger.error(f"Error testing {target}: {e}")
            all_results[target] = {"status": "failed", "error": str(e)}

    # Create summary table
    summary_rows = []
    for target, result in all_results.items():
        if result.get("status") == "success":
            summary_rows.append({
                "target": target,
                "n_factors": result.get("n_factors"),
                "explained_var": result.get("explained_variance"),
                "n_sufficient": result.get("summary", {}).get("n_sufficient"),
                "n_models": result.get("summary", {}).get("n_models"),
                "mean_rmse_ratio": result.get("summary", {}).get("mean_rmse_ratio"),
                "conclusion": result.get("summary", {}).get("conclusion"),
            })

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(output_dir / "factor_sufficiency_summary.csv", index=False)
        logger.info(f"\nSummary saved to {output_dir / 'factor_sufficiency_summary.csv'}")
        print("\n" + summary_df.to_string(index=False))

    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="Run factor sufficiency tests (Wave 5)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run tests for all survey levels",
    )
    parser.add_argument(
        "--survey",
        type=str,
        choices=FACTOR_SUFFICIENCY_SURVEYS,
        help="Run test for a specific survey",
    )
    parser.add_argument(
        "--target",
        type=str,
        help="Run a specific Wave 5 target by name",
    )
    parser.add_argument(
        "--include-errors",
        action="store_true",
        help="Also test on error targets",
    )
    parser.add_argument(
        "--n-factors",
        type=int,
        default=None,
        help="Number of factors (default: Bai-Ng selection)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="Input/Data/processed",
        help="Path to data directory",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="Output/Forecasting",
        help="Path to Wave 2 results directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="Output/Factor_Pipeline",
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
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)

    if args.target:
        # Run single target (for SLURM array jobs)
        # Parse target name: "factor_sufficiency_michigan_1yr" -> "michigan_1yr"
        survey = args.target.replace("factor_sufficiency_", "")
        run_factor_sufficiency_for_target(
            target=survey,
            data_dir=data_dir,
            results_dir=results_dir,
            output_dir=output_dir,
            n_factors=args.n_factors,
            models=args.models,
        )
    elif args.survey:
        run_factor_sufficiency_for_target(
            target=args.survey,
            data_dir=data_dir,
            results_dir=results_dir,
            output_dir=output_dir,
            n_factors=args.n_factors,
            models=args.models,
        )
    elif args.all:
        targets = FACTOR_SUFFICIENCY_SURVEYS.copy()
        if args.include_errors:
            targets.extend(FACTOR_SUFFICIENCY_ERRORS)
        run_all_factor_tests(
            data_dir=data_dir,
            results_dir=results_dir,
            output_dir=output_dir,
            targets=targets,
            n_factors=args.n_factors,
            models=args.models,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
