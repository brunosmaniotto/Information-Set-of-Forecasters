"""Run dynamics analysis pipeline.

Analyzes time-varying relationships and persistence in forecasting.

Usage:
    # On forecasting results
    python -m Code.Dynamics_Pipeline.run_dynamics --target michigan_1yr
    python -m Code.Dynamics_Pipeline.run_dynamics --all-targets
    python -m Code.Dynamics_Pipeline.run_dynamics --section 2

    # Standalone with data file
    python -m Code.Dynamics_Pipeline.run_dynamics --data mydata.csv --all

    # Analysis types
    python -m Code.Dynamics_Pipeline.run_dynamics --target michigan_1yr --tvp
    python -m Code.Dynamics_Pipeline.run_dynamics --target michigan_1yr --memory
    python -m Code.Dynamics_Pipeline.run_dynamics --target michigan_1yr --persistence
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .methods.tvp import RollingOLS, KalmanTVP
from .methods.memory import DistributedLag, ImpulseResponse
from .methods.persistence import ARPersistence, compare_persistence

from ..Utils.io import save_pickle, save_json
from ..Utils.logging import setup_logger

logger = logging.getLogger(__name__)


def run_tvp_analysis(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.Index = None,
    feature_names: List[str] = None,
    output_dir: Path = None,
) -> Dict:
    """Run TVP analysis.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    dates : pd.Index
        Date index
    feature_names : list
        Feature names
    output_dir : Path
        Output directory

    Returns
    -------
    dict
        TVP analysis results
    """
    logger.info("=" * 60)
    logger.info("TVP ANALYSIS")
    logger.info("=" * 60)

    results = {}

    # Rolling OLS
    logger.info("\nRolling OLS:")
    rolling = RollingOLS(window_size=40)
    rolling.fit(X, y, dates=dates, feature_names=feature_names)
    results['rolling_ols'] = rolling.summary()
    logger.info(f"  Periods: {results['rolling_ols']['n_periods']}")

    # Kalman TVP
    logger.info("\nKalman TVP:")
    kalman = KalmanTVP(state_var=0.01)
    kalman.fit(X, y, dates=dates, feature_names=feature_names)
    results['kalman_tvp'] = kalman.summary()
    logger.info(f"  Final coefficients: {results['kalman_tvp']['final_coefs']}")

    # Save if output_dir provided
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_pickle(rolling, output_dir / "rolling_ols.pkl")
        save_pickle(kalman, output_dir / "kalman_tvp.pkl")
        rolling.coef_history_.to_csv(output_dir / "rolling_coefs.csv")
        kalman.coef_history_.to_csv(output_dir / "kalman_coefs.csv")

    return results


def run_memory_analysis(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str] = None,
    output_dir: Path = None,
) -> Dict:
    """Run memory analysis.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    y : np.ndarray
        Target vector
    feature_names : list
        Feature names
    output_dir : Path
        Output directory

    Returns
    -------
    dict
        Memory analysis results
    """
    logger.info("=" * 60)
    logger.info("MEMORY ANALYSIS")
    logger.info("=" * 60)

    # Distributed Lag
    logger.info("\nDistributed Lag Model:")
    dl = DistributedLag(max_lags=8)
    dl.fit(X, y, feature_names=feature_names)
    dl_summary = dl.summary()
    logger.info(f"  Cumulative effects: {dl_summary['cumulative_effects']}")
    logger.info(f"  Half-lives: {dl_summary['half_lives']}")

    # IRF
    logger.info("\nImpulse Response Functions:")
    irf = ImpulseResponse(max_horizon=12)
    irf.fit(X, y, feature_names=feature_names)
    irf_summary = irf.summary()
    logger.info(f"  Peak responses: {irf_summary['peak_responses']}")

    results = {
        'distributed_lag': dl_summary,
        'impulse_response': irf_summary,
    }

    # Save if output_dir provided
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_pickle(dl, output_dir / "distributed_lag.pkl")
        save_pickle(irf, output_dir / "impulse_response.pkl")

        # Save lag structures
        for feat in (feature_names or []):
            try:
                dl.get_lag_structure(feat).to_csv(
                    output_dir / f"lag_structure_{feat}.csv"
                )
                irf.get_irf(feat).to_csv(
                    output_dir / f"irf_{feat}.csv"
                )
            except Exception:
                pass

    return results


def run_persistence_analysis(
    series_dict: Dict[str, np.ndarray],
    output_dir: Path = None,
) -> Dict:
    """Run persistence analysis.

    Parameters
    ----------
    series_dict : dict
        Dictionary of series name -> values
    output_dir : Path
        Output directory

    Returns
    -------
    dict
        Persistence analysis results
    """
    logger.info("=" * 60)
    logger.info("PERSISTENCE ANALYSIS")
    logger.info("=" * 60)

    results = {}

    for name, series in series_dict.items():
        logger.info(f"\n{name}:")
        ar = ARPersistence(max_lag=8, criterion='bic')
        ar.fit(series)
        summary = ar.summary()
        results[name] = summary
        logger.info(f"  Selected lag: {summary['selected_lag']}")
        logger.info(f"  Persistence: {summary['persistence']:.4f}")
        logger.info(f"  Half-life: {summary['half_life']:.2f} periods")

    # Comparison table
    comparison = compare_persistence(series_dict)
    logger.info("\nComparison:")
    logger.info(comparison.to_string())

    results['comparison'] = comparison.to_dict()

    # Save if output_dir provided
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(output_dir / "persistence_comparison.csv")
        save_json(results, output_dir / "persistence_results.json")

    return results


def create_sample_data() -> tuple:
    """Create sample data for testing."""
    np.random.seed(42)
    T = 120

    # Features
    X = np.random.randn(T, 5)

    # Target with some persistence
    y = np.zeros(T)
    y[0] = np.random.randn()
    for t in range(1, T):
        y[t] = 0.7 * y[t-1] + 0.5 * X[t, 0] + 0.3 * X[t, 1] + np.random.randn() * 0.5

    dates = pd.date_range('2000-01-01', periods=T, freq='QS')
    feature_names = [f"feat_{i}" for i in range(5)]

    return X, y, dates, feature_names


def run_target_dynamics(
    target_name: str,
    results_dir: Path,
    data_dir: Path,
    output_dir: Path,
    run_tvp: bool = True,
    run_memory: bool = True,
    run_persistence: bool = True,
) -> dict:
    """Run dynamics analysis for a forecasting target.

    Args:
        target_name: Name of target from forecasting results.
        results_dir: Path to Output/Forecasting.
        data_dir: Path to Input/Data/processed.
        output_dir: Path to Output/Dynamics.
        run_tvp: Whether to run TVP analysis.
        run_memory: Whether to run memory analysis.
        run_persistence: Whether to run persistence analysis.

    Returns:
        Summary of dynamics results.
    """
    from ..Utils.results import load_target_data

    logger.info(f"Running dynamics analysis for {target_name}")

    # Load data
    try:
        X, y, feature_names = load_target_data(target_name, data_dir)
        dates = pd.date_range('1990-01-01', periods=len(y), freq='QS')  # Approximate
    except Exception as e:
        logger.error(f"Failed to load data for {target_name}: {e}")
        return {"status": "failed", "error": str(e)}

    # Select top features for analysis (too many causes issues)
    n_features = min(10, len(feature_names))
    # Use correlation to select
    correlations = np.array([
        abs(np.corrcoef(X[:, i], y)[0, 1]) if np.std(X[:, i]) > 1e-10 else 0
        for i in range(X.shape[1])
    ])
    top_idx = np.argsort(correlations)[-n_features:]
    X_sel = X[:, top_idx]
    feature_names_sel = [feature_names[i] for i in top_idx]

    target_output = output_dir / target_name
    results = {"target": target_name}

    if run_tvp:
        try:
            results['tvp'] = run_tvp_analysis(
                X_sel, y, dates=dates, feature_names=feature_names_sel,
                output_dir=target_output / "tvp"
            )
        except Exception as e:
            logger.error(f"TVP analysis failed: {e}")
            results['tvp'] = {"status": "failed", "error": str(e)}

    if run_memory:
        try:
            results['memory'] = run_memory_analysis(
                X_sel, y, feature_names=feature_names_sel,
                output_dir=target_output / "memory"
            )
        except Exception as e:
            logger.error(f"Memory analysis failed: {e}")
            results['memory'] = {"status": "failed", "error": str(e)}

    if run_persistence:
        try:
            # Persistence on target and top features
            series_dict = {'target': y}
            for i, name in enumerate(feature_names_sel[:5]):  # Limit to 5
                series_dict[name] = X_sel[:, i]

            results['persistence'] = run_persistence_analysis(
                series_dict,
                output_dir=target_output / "persistence"
            )
        except Exception as e:
            logger.error(f"Persistence analysis failed: {e}")
            results['persistence'] = {"status": "failed", "error": str(e)}

    # Save summary
    save_json(results, target_output / "summary.json")
    logger.info(f"  Completed {target_name}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run dynamics analysis")

    # Target selection (for Wave 3 integration)
    parser.add_argument("--target", type=str, help="Single target from forecasting")
    parser.add_argument("--all-targets", action="store_true",
                        help="Run on all completed forecasting targets")
    parser.add_argument("--section", type=int, choices=[2, 3, 4, 5],
                        help="Run on all targets in a section")

    # Analysis types
    parser.add_argument("--all", action="store_true", help="Run all analyses")
    parser.add_argument("--tvp", action="store_true", help="Run TVP analysis")
    parser.add_argument("--memory", action="store_true", help="Run memory analysis")
    parser.add_argument("--persistence", action="store_true", help="Run persistence analysis")

    # Standalone mode
    parser.add_argument("--data", type=str, help="Path to data file (standalone mode)")
    parser.add_argument("--sample", action="store_true", help="Use sample data")

    # Paths
    parser.add_argument("--results-dir", type=str, default="Output/Forecasting",
                        help="Path to forecasting results")
    parser.add_argument("--data-dir", type=str, default="Input/Data/processed",
                        help="Path to processed data")
    parser.add_argument("--output", type=str, default="Output/Dynamics",
                        help="Output directory")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    # Setup logging
    setup_logger("dynamics")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine what analyses to run
    run_tvp = args.all or args.tvp
    run_memory = args.all or args.memory
    run_persistence = args.all or args.persistence

    # Default to all if nothing specified
    if not (run_tvp or run_memory or run_persistence):
        run_tvp = run_memory = run_persistence = True

    # Wave 3 integration mode: run on forecasting targets
    if args.target or args.all_targets or args.section:
        from ..Utils.results import get_completed_targets, get_targets_by_section

        results_dir = Path(args.results_dir)
        data_dir = Path(args.data_dir)

        if args.all_targets:
            targets = get_completed_targets(results_dir)
        elif args.section:
            targets = get_targets_by_section(results_dir, args.section)
        else:
            targets = [args.target]

        logger.info(f"Running dynamics on {len(targets)} targets")

        for target in targets:
            run_target_dynamics(
                target_name=target,
                results_dir=results_dir,
                data_dir=data_dir,
                output_dir=output_dir,
                run_tvp=run_tvp,
                run_memory=run_memory,
                run_persistence=run_persistence,
            )

        logger.info("Dynamics analysis complete")
        return

    # Standalone mode: use data file or sample
    if args.sample or args.data is None:
        logger.info("Using sample data")
        X, y, dates, feature_names = create_sample_data()
    else:
        df = pd.read_csv(args.data, index_col=0, parse_dates=True)
        y = df.iloc[:, 0].values
        X = df.iloc[:, 1:].values
        dates = df.index
        feature_names = list(df.columns[1:])

    results = {}

    if run_tvp:
        results['tvp'] = run_tvp_analysis(
            X, y, dates=dates, feature_names=feature_names,
            output_dir=output_dir / "tvp"
        )

    if run_memory:
        results['memory'] = run_memory_analysis(
            X, y, feature_names=feature_names,
            output_dir=output_dir / "memory"
        )

    if run_persistence:
        series_dict = {'target': y}
        for i, name in enumerate(feature_names or []):
            series_dict[name] = X[:, i]

        results['persistence'] = run_persistence_analysis(
            series_dict,
            output_dir=output_dir / "persistence"
        )

    logger.info("\n" + "=" * 60)
    logger.info("DYNAMICS ANALYSIS COMPLETE")
    logger.info(f"Results saved to: {output_dir}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
