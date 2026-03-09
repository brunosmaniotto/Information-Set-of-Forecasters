"""Run structural break detection on forecasting results.

Detects breaks in:
- Regression coefficients (Bai-Perron)
- Error variance (Qu-Perron)
- Time-varying coefficients from TVP models

Usage:
    python -m Code.Break_Detection.run_breaks --target michigan_1yr
    python -m Code.Break_Detection.run_breaks --all
    python -m Code.Break_Detection.run_breaks --section 2
"""

import argparse
import logging
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd

from ..Utils.results import (
    get_completed_targets,
    get_targets_by_section,
    load_target_data,
)
from ..Utils.io import save_json
from ..Utils.logging import setup_logger

from .methods.bai_perron import BaiPerron
from .methods.qu_perron import QuPerron, check_variance_stability, check_parameter_stability

logger = logging.getLogger(__name__)


def run_coefficient_breaks(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    max_breaks: int = 3,
) -> Dict:
    """Run Bai-Perron test for coefficient breaks.

    Args:
        X: Feature matrix.
        y: Target vector.
        feature_names: Feature names.
        max_breaks: Maximum breaks to detect.

    Returns:
        Break detection results.
    """
    logger.info("  Running Bai-Perron coefficient break test...")

    try:
        # Select top features to avoid dimensionality issues
        n_features = min(5, X.shape[1])
        correlations = np.array([
            abs(np.corrcoef(X[:, i], y)[0, 1]) if np.std(X[:, i]) > 1e-10 else 0
            for i in range(X.shape[1])
        ])
        top_idx = np.argsort(correlations)[-n_features:]
        X_sel = X[:, top_idx]
        feat_sel = [feature_names[i] for i in top_idx]

        bp = BaiPerron(max_breaks=max_breaks)
        bp.fit(X_sel, y)

        result = {
            "status": "success",
            "n_breaks": bp.n_breaks_,
            "break_indices": bp.break_dates_,
            "sup_f_stats": bp.sup_f_stats_,
            "features_tested": feat_sel,
        }

        if bp.n_breaks_ > 0:
            result["regime_coefs"] = {
                k: v.tolist() for k, v in bp.regime_coefs_.items()
            }
            logger.info(f"    Found {bp.n_breaks_} break(s) at indices {bp.break_dates_}")
        else:
            logger.info("    No significant breaks detected")

        return result

    except Exception as e:
        logger.error(f"    Bai-Perron test failed: {e}")
        return {"status": "failed", "error": str(e)}


def run_variance_breaks(
    X: np.ndarray,
    y: np.ndarray,
) -> Dict:
    """Run Qu-Perron test for variance breaks.

    Args:
        X: Feature matrix.
        y: Target vector.

    Returns:
        Variance stability results.
    """
    logger.info("  Running Qu-Perron variance stability test...")

    try:
        result = check_variance_stability(X, y)

        if result["stable"]:
            logger.info("    Variance is stable (no breaks)")
        else:
            logger.info(f"    Variance break at index {result['break_dates']}")
            logger.info(f"    Regime variances: {result['regime_variances']}")

        return {
            "status": "success",
            "stable": result["stable"],
            "test_stat": result["test_stat"],
            "p_value": result["p_value"],
            "break_indices": result["break_dates"],
            "regime_variances": result["regime_variances"],
        }

    except Exception as e:
        logger.error(f"    Qu-Perron test failed: {e}")
        return {"status": "failed", "error": str(e)}


def run_parameter_breaks(
    X: np.ndarray,
    y: np.ndarray,
) -> Dict:
    """Run Qu-Perron test for parameter breaks.

    Args:
        X: Feature matrix.
        y: Target vector.

    Returns:
        Parameter stability results.
    """
    logger.info("  Running Qu-Perron parameter stability test...")

    try:
        # Select top features
        n_features = min(5, X.shape[1])
        correlations = np.array([
            abs(np.corrcoef(X[:, i], y)[0, 1]) if np.std(X[:, i]) > 1e-10 else 0
            for i in range(X.shape[1])
        ])
        top_idx = np.argsort(correlations)[-n_features:]
        X_sel = X[:, top_idx]

        result = check_parameter_stability(X_sel, y)

        if result["stable"]:
            logger.info("    Parameters are stable (no breaks)")
        else:
            logger.info(f"    Parameter break at index {result['break_dates']}")

        return {
            "status": "success",
            "stable": result["stable"],
            "test_stat": result["test_stat"],
            "p_value": result["p_value"],
            "break_indices": result["break_dates"],
        }

    except Exception as e:
        logger.error(f"    Qu-Perron parameter test failed: {e}")
        return {"status": "failed", "error": str(e)}


def run_tvp_breaks(
    dynamics_dir: Path,
    target_name: str,
) -> Dict:
    """Detect breaks in time-varying coefficients from TVP analysis.

    Args:
        dynamics_dir: Path to Output/Dynamics.
        target_name: Target name.

    Returns:
        TVP break detection results.
    """
    logger.info("  Checking for breaks in TVP coefficients...")

    tvp_path = dynamics_dir / target_name / "tvp" / "kalman_coefs.csv"

    if not tvp_path.exists():
        logger.warning(f"    TVP coefficients not found at {tvp_path}")
        return {"status": "skipped", "reason": "TVP results not available"}

    try:
        coefs = pd.read_csv(tvp_path, index_col=0)

        results = {}
        for col in coefs.columns:
            series = coefs[col].dropna().values

            if len(series) < 20:
                continue

            # Use Qu-Perron on the coefficient series
            # Treat it as y with time index as X
            T = len(series)
            X = np.arange(T).reshape(-1, 1)

            qp = QuPerron(test_type='mean')
            qp.fit(X, series)

            results[col] = {
                "n_breaks": qp.n_breaks_,
                "break_indices": qp.break_dates_,
                "p_value": qp.p_value_,
            }

            if qp.n_breaks_ > 0:
                logger.info(f"    {col}: break at {qp.break_dates_}")

        return {
            "status": "success",
            "coefficient_breaks": results,
            "n_features_with_breaks": sum(
                1 for r in results.values() if r["n_breaks"] > 0
            ),
        }

    except Exception as e:
        logger.error(f"    TVP break detection failed: {e}")
        return {"status": "failed", "error": str(e)}


def run_target_breaks(
    target_name: str,
    data_dir: Path,
    output_dir: Path,
    dynamics_dir: Path = None,
    skip_bai_perron: bool = False,
    skip_qu_perron: bool = False,
    skip_tvp: bool = False,
) -> Dict:
    """Run all break detection for one target.

    Args:
        target_name: Name of target.
        data_dir: Path to Input/Data/processed.
        output_dir: Path to Output/Breaks.
        dynamics_dir: Path to Output/Dynamics (for TVP breaks).
        skip_bai_perron: Skip Bai-Perron test.
        skip_qu_perron: Skip Qu-Perron tests.
        skip_tvp: Skip TVP coefficient breaks.

    Returns:
        Summary of break detection results.
    """
    logger.info(f"Running break detection for {target_name}")

    # Load data
    try:
        X, y, feature_names = load_target_data(target_name, data_dir)
    except Exception as e:
        logger.error(f"Failed to load data for {target_name}: {e}")
        return {"status": "failed", "error": str(e)}

    summary = {
        "target": target_name,
        "n_obs": len(y),
        "n_features": X.shape[1],
    }

    target_output = output_dir / target_name
    target_output.mkdir(parents=True, exist_ok=True)

    # Bai-Perron coefficient breaks
    if not skip_bai_perron:
        summary["bai_perron"] = run_coefficient_breaks(X, y, feature_names)

    # Qu-Perron variance breaks
    if not skip_qu_perron:
        summary["variance_stability"] = run_variance_breaks(X, y)
        summary["parameter_stability"] = run_parameter_breaks(X, y)

    # TVP coefficient breaks
    if not skip_tvp and dynamics_dir:
        summary["tvp_breaks"] = run_tvp_breaks(dynamics_dir, target_name)

    # Overall summary
    n_breaks = 0
    if "bai_perron" in summary and summary["bai_perron"].get("status") == "success":
        n_breaks += summary["bai_perron"].get("n_breaks", 0)
    if "variance_stability" in summary and not summary["variance_stability"].get("stable", True):
        n_breaks += 1
    if "parameter_stability" in summary and not summary["parameter_stability"].get("stable", True):
        n_breaks += 1

    summary["total_breaks_detected"] = n_breaks
    summary["has_structural_change"] = n_breaks > 0

    # Save results
    save_json(summary, target_output / "summary.json")
    logger.info(f"  Completed {target_name}: {n_breaks} breaks detected")

    return summary


def aggregate_results(output_dir: Path) -> pd.DataFrame:
    """Aggregate break detection results across targets.

    Args:
        output_dir: Path to Output/Breaks.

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
            from ..Utils.io import load_json
            summary = load_json(summary_path)

            row = {
                "target": summary.get("target"),
                "has_structural_change": summary.get("has_structural_change", False),
                "total_breaks": summary.get("total_breaks_detected", 0),
            }

            # Bai-Perron
            bp = summary.get("bai_perron", {})
            if bp.get("status") == "success":
                row["bp_n_breaks"] = bp.get("n_breaks", 0)

            # Variance stability
            vs = summary.get("variance_stability", {})
            if vs.get("status") == "success":
                row["variance_stable"] = vs.get("stable", True)

            # Parameter stability
            ps = summary.get("parameter_stability", {})
            if ps.get("status") == "success":
                row["params_stable"] = ps.get("stable", True)

            rows.append(row)

        except Exception as e:
            logger.warning(f"Failed to load summary for {target_dir.name}: {e}")

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Run structural break detection"
    )
    parser.add_argument("--target", type=str, help="Single target")
    parser.add_argument("--all", action="store_true", help="All completed targets")
    parser.add_argument("--section", type=int, choices=[2, 3, 4, 5])
    parser.add_argument("--skip-bai-perron", action="store_true")
    parser.add_argument("--skip-qu-perron", action="store_true")
    parser.add_argument("--skip-tvp", action="store_true")
    parser.add_argument("--aggregate", action="store_true",
                        help="Only run aggregation")
    parser.add_argument("--results-dir", type=str, default="Output/Forecasting")
    parser.add_argument("--data-dir", type=str, default="Input/Data/processed")
    parser.add_argument("--dynamics-dir", type=str, default="Output/Dynamics")
    parser.add_argument("--output-dir", type=str, default="Output/Breaks")
    args = parser.parse_args()

    setup_logger("breaks")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Aggregation only
    if args.aggregate:
        logger.info("Running aggregation only...")
        agg = aggregate_results(output_dir)
        if not agg.empty:
            agg.to_csv(output_dir / "summary.csv", index=False)
            logger.info(f"Saved aggregation to {output_dir / 'summary.csv'}")

            # Print summary
            n_with_breaks = agg["has_structural_change"].sum()
            logger.info(f"Targets with structural change: {n_with_breaks}/{len(agg)}")
        return

    # Determine targets
    results_dir = Path(args.results_dir)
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

    logger.info(f"Running break detection on {len(targets)} targets")

    data_dir = Path(args.data_dir)
    dynamics_dir = Path(args.dynamics_dir) if not args.skip_tvp else None

    for target in targets:
        run_target_breaks(
            target_name=target,
            data_dir=data_dir,
            output_dir=output_dir,
            dynamics_dir=dynamics_dir,
            skip_bai_perron=args.skip_bai_perron,
            skip_qu_perron=args.skip_qu_perron,
            skip_tvp=args.skip_tvp,
        )

    # Aggregate
    logger.info("Aggregating results...")
    agg = aggregate_results(output_dir)
    if not agg.empty:
        agg.to_csv(output_dir / "summary.csv", index=False)

    logger.info("Break detection complete")


if __name__ == "__main__":
    main()
