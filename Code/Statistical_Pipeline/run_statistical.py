"""Run statistical tests on forecasting results.

Runs pairwise model comparison tests (Diebold-Mariano, Giacomini-White)
and model set selection tests (MCS, SPA).

Usage:
    python -m Code.Statistical_Pipeline.run_statistical --target michigan_1yr
    python -m Code.Statistical_Pipeline.run_statistical --all
    python -m Code.Statistical_Pipeline.run_statistical --section 2
"""

import argparse
import logging
from pathlib import Path
from typing import List, Optional, Dict

import numpy as np
import pandas as pd

from ..Utils.results import (
    get_completed_targets,
    get_targets_by_section,
    load_target_results,
)
from ..Utils.io import save_json, load_json
from ..Utils.logging import setup_logger

from .tests_stat.diebold_mariano import dm_test
from .tests_stat.giacomini_white import gw_test_simple
from .tests_stat.mcs import mcs_test
from .tests_stat.spa import spa_test

logger = logging.getLogger(__name__)


def compute_dm_matrix(
    predictions: Dict[str, np.ndarray],
    y_true: np.ndarray,
    model_names: List[str],
    horizon: int = 1,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """Compute pairwise Diebold-Mariano test matrix.

    Args:
        predictions: Dictionary of model_name -> predictions.
        y_true: True target values.
        model_names: List of model names to compare.
        horizon: Forecast horizon for HAC correction.
        alternative: "two-sided", "less", or "greater".

    Returns:
        DataFrame with DM test p-values (row model vs column model).
    """
    n_models = len(model_names)
    pvalues = np.ones((n_models, n_models))

    for i, model_i in enumerate(model_names):
        for j, model_j in enumerate(model_names):
            if i == j:
                continue

            pred_i = predictions.get(model_i)
            pred_j = predictions.get(model_j)

            if pred_i is None or pred_j is None:
                continue

            try:
                result = dm_test(
                    y_true=y_true,
                    pred1=pred_i,
                    pred2=pred_j,
                    h=horizon,
                    alternative=alternative,
                )
                pvalues[i, j] = result.p_value
            except Exception as e:
                logger.warning(f"DM test failed for {model_i} vs {model_j}: {e}")

    return pd.DataFrame(
        pvalues,
        index=model_names,
        columns=model_names,
    )


def run_target_statistical(
    target_name: str,
    results_dir: Path,
    output_dir: Path,
    models: Optional[List[str]] = None,
    skip_dm: bool = False,
    skip_gw: bool = False,
    skip_mcs: bool = False,
    skip_spa: bool = False,
) -> dict:
    """Run statistical tests for one target.

    Args:
        target_name: Name of target.
        results_dir: Path to Output/Forecasting.
        output_dir: Path to Output/Statistical.
        models: Specific models to test. If None, uses all.
        skip_dm: Skip Diebold-Mariano tests.
        skip_gw: Skip Giacomini-White tests.
        skip_mcs: Skip Model Confidence Set.
        skip_spa: Skip Superior Predictive Ability.

    Returns:
        Summary dictionary of test results.
    """
    logger.info(f"Running statistical tests for {target_name}")

    # Load results
    try:
        results = load_target_results(target_name, results_dir)
    except Exception as e:
        logger.error(f"Failed to load results for {target_name}: {e}")
        return {"status": "failed", "error": str(e)}

    # Get predictions and true values
    predictions = results.predictions

    # Filter to specified models if provided
    if models is not None:
        predictions = {m: p for m, p in predictions.items() if m in models}

    # Exclude ensemble models for pairwise tests (they're derived)
    base_models = [m for m in predictions.keys() if not m.startswith("ensemble_")]

    if len(base_models) < 2:
        logger.warning(f"Not enough models for comparison in {target_name}")
        return {"status": "insufficient_models", "n_models": len(base_models)}

    # Get true values from checkpoint (eval period)
    # Note: We need to reconstruct y_eval from the checkpoint
    checkpoint = results.checkpoint
    first_model = list(checkpoint.completed_models.values())[0]
    n_eval = len(first_model.eval_predictions)

    # We don't have y_eval directly, so compute errors
    # For DM test, we need forecast errors: e_i = y - pred_i
    # But we can work with predictions directly if we have y

    summary = {
        "target": target_name,
        "n_models": len(base_models),
        "models": base_models,
    }

    target_output = output_dir / target_name
    target_output.mkdir(parents=True, exist_ok=True)

    # Load y_eval (needed by DM, GW, MCS, SPA tests)
    y_eval = None
    try:
        from ..Utils.results import load_target_data
        from ..Orchestration.run_all import TUNING_END_RATIO

        X, y, _ = load_target_data(target_name, Path("Input/Data/processed"))
        n_tune = int(len(y) * TUNING_END_RATIO)
        y_eval = y[n_tune:]
    except Exception as e:
        logger.error(f"  Failed to load y_eval for {target_name}: {e}")
        return {"status": "failed", "error": f"y_eval load failed: {e}"}

    # Diebold-Mariano pairwise tests
    if not skip_dm and len(base_models) >= 2:
        logger.info(f"  Computing DM test matrix ({len(base_models)} models)...")

        try:
            dm_matrix = compute_dm_matrix(
                predictions=predictions,
                y_true=y_eval,
                model_names=base_models,
            )

            dm_matrix.to_csv(target_output / "dm_matrix.csv")
            summary["dm_test"] = {
                "status": "success",
                "n_significant_5pct": int((dm_matrix < 0.05).sum().sum() / 2),
            }
            logger.info(f"    Saved DM matrix")

        except Exception as e:
            logger.error(f"  DM test failed: {e}")
            summary["dm_test"] = {"status": "failed", "error": str(e)}

    # Giacomini-White pairwise tests (conditional predictive ability)
    if not skip_gw and len(base_models) >= 2:
        logger.info(f"  Computing GW test matrix ({len(base_models)} models)...")
        try:
            n_models = len(base_models)
            gw_pvalues = np.ones((n_models, n_models))

            for i, model_i in enumerate(base_models):
                for j, model_j in enumerate(base_models):
                    if i >= j:  # Skip diagonal and lower triangle
                        continue

                    pred_i = predictions.get(model_i)
                    pred_j = predictions.get(model_j)

                    if pred_i is None or pred_j is None:
                        continue

                    try:
                        result = gw_test_simple(
                            y_true=y_eval,
                            pred1=pred_i,
                            pred2=pred_j,
                            model1_name=model_i,
                            model2_name=model_j,
                        )
                        gw_pvalues[i, j] = result.p_value
                        gw_pvalues[j, i] = result.p_value  # Symmetric
                    except Exception as e:
                        logger.warning(f"GW test failed for {model_i} vs {model_j}: {e}")

            gw_matrix = pd.DataFrame(gw_pvalues, index=base_models, columns=base_models)
            gw_matrix.to_csv(target_output / "gw_matrix.csv")
            summary["gw_test"] = {
                "status": "success",
                "n_significant_5pct": int((gw_matrix < 0.05).sum().sum() / 2),
            }
            logger.info(f"    Saved GW matrix")

        except Exception as e:
            logger.error(f"  GW test failed: {e}")
            summary["gw_test"] = {"status": "failed", "error": str(e)}

    # Model Confidence Set
    if not skip_mcs and len(base_models) >= 3:
        logger.info(f"  Computing Model Confidence Set...")
        try:
            # Get predictions for base models only
            base_preds = {m: predictions[m] for m in base_models if m in predictions}

            if len(base_preds) >= 3:
                mcs_result = mcs_test(
                    y_true=y_eval,
                    predictions=base_preds,
                    alpha=0.1,
                )

                summary["mcs"] = {
                    "status": "success",
                    "superior_set": mcs_result.mcs_models,
                    "n_in_set": len(mcs_result.mcs_models),
                }

                # Convert to dict for JSON serialization
                mcs_dict = {
                    "superior_set": mcs_result.mcs_models,
                    "elimination_order": mcs_result.elimination_order,
                    "p_values": mcs_result.p_values,
                }
                save_json(mcs_dict, target_output / "mcs_result.json")
                logger.info(f"    MCS contains {summary['mcs']['n_in_set']} models")

        except Exception as e:
            logger.error(f"  MCS test failed: {e}")
            summary["mcs"] = {"status": "failed", "error": str(e)}

    # Superior Predictive Ability (SPA) test
    if not skip_spa and len(base_models) >= 2:
        logger.info(f"  Computing SPA test...")
        try:
            # Use the best model (by eval RMSE) as benchmark
            best_model = results.best_model
            if best_model and best_model in predictions:
                benchmark_pred = predictions[best_model]
                other_preds = {m: predictions[m] for m in base_models
                               if m != best_model and m in predictions}

                if len(other_preds) >= 1:
                    spa_result = spa_test(
                        y_true=y_eval,
                        benchmark_pred=benchmark_pred,
                        other_predictions=other_preds,
                        benchmark_name=best_model,
                        alpha=0.05,
                    )

                    summary["spa"] = {
                        "status": "success",
                        "benchmark": best_model,
                        "p_value": spa_result.p_value,
                        "reject_null": spa_result.significant,
                        "better_models": spa_result.superior_models,
                    }

                    spa_dict = {
                        "benchmark": best_model,
                        "p_value": spa_result.p_value,
                        "reject_null": spa_result.significant,
                        "better_models": spa_result.superior_models,
                        "model_stats": spa_result.all_t_stats,
                    }
                    save_json(spa_dict, target_output / "spa_result.json")
                    logger.info(f"    SPA: benchmark={best_model}, reject={spa_result.significant}")

        except Exception as e:
            logger.error(f"  SPA test failed: {e}")
            summary["spa"] = {"status": "failed", "error": str(e)}

    # Save summary
    save_json(summary, target_output / "summary.json")
    logger.info(f"  Completed {target_name}")

    return summary


def aggregate_results(output_dir: Path) -> pd.DataFrame:
    """Aggregate statistical test results across targets.

    Args:
        output_dir: Path to Output/Statistical.

    Returns:
        DataFrame summarizing test results.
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
                "n_models": summary.get("n_models"),
            }

            if "dm_test" in summary:
                row["dm_n_significant"] = summary["dm_test"].get("n_significant_5pct")

            if "gw_test" in summary:
                row["gw_n_significant"] = summary["gw_test"].get("n_significant_5pct")

            if "mcs" in summary:
                row["mcs_size"] = summary["mcs"].get("n_in_set")
                row["mcs_models"] = ", ".join(summary["mcs"].get("superior_set", [])[:3])

            if "spa" in summary:
                row["spa_benchmark"] = summary["spa"].get("benchmark")
                row["spa_reject"] = summary["spa"].get("reject_null")
                row["spa_better_models"] = len(summary["spa"].get("better_models", []))

            rows.append(row)

        except Exception as e:
            logger.warning(f"Failed to load summary for {target_dir.name}: {e}")

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Run statistical tests on forecasting results"
    )
    parser.add_argument("--target", type=str, help="Single target to analyze")
    parser.add_argument("--all", action="store_true", help="Analyze all completed targets")
    parser.add_argument("--section", type=int, choices=[2, 3, 4, 5],
                        help="Analyze all targets in a section")
    parser.add_argument("--models", type=str, nargs="+",
                        help="Specific models to test")
    parser.add_argument("--skip-dm", action="store_true", help="Skip DM tests")
    parser.add_argument("--skip-gw", action="store_true", help="Skip GW tests")
    parser.add_argument("--skip-mcs", action="store_true", help="Skip MCS")
    parser.add_argument("--skip-spa", action="store_true", help="Skip SPA")
    parser.add_argument("--aggregate", action="store_true",
                        help="Only run aggregation (no new tests)")
    parser.add_argument("--results-dir", type=str, default="Output/Forecasting",
                        help="Path to forecasting results")
    parser.add_argument("--output-dir", type=str, default="Output/Statistical",
                        help="Path to save statistical results")
    args = parser.parse_args()

    # Setup logging
    setup_logger("statistical")

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Aggregation only mode
    if args.aggregate:
        logger.info("Running aggregation only...")
        agg = aggregate_results(output_dir)
        if not agg.empty:
            agg.to_csv(output_dir / "summary.csv", index=False)
            logger.info(f"Saved aggregation to {output_dir / 'summary.csv'}")
        return

    # Determine targets
    if args.all:
        targets = get_completed_targets(results_dir)
    elif args.section:
        targets = get_targets_by_section(results_dir, args.section)
    elif args.target:
        targets = [args.target]
    else:
        parser.print_help()
        return

    if not targets:
        logger.error("No targets to analyze")
        return

    logger.info(f"Running statistical tests on {len(targets)} targets")

    # Run tests
    for target in targets:
        run_target_statistical(
            target_name=target,
            results_dir=results_dir,
            output_dir=output_dir,
            models=args.models,
            skip_dm=args.skip_dm,
            skip_gw=args.skip_gw,
            skip_mcs=args.skip_mcs,
            skip_spa=args.skip_spa,
        )

    # Aggregate
    logger.info("Aggregating results...")
    agg = aggregate_results(output_dir)
    if not agg.empty:
        agg.to_csv(output_dir / "summary.csv", index=False)

    logger.info("Statistical tests complete")


if __name__ == "__main__":
    main()
