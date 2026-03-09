"""Run ML Oracle benchmark - Full Implementation.

This script runs the complete ML Oracle with 30 models per horizon,
matching the methodology of the main forecasting pipeline.

Three-Phase Approach:
- Phase 1: Tune 18 models on first 70% using expanding window CV
- Phase 2: Generate rolling predictions for FULL sample (all 23 base models)
- Phase 3: Generate ensemble predictions by combining base model forecasts

Models (30 total):
- 5 fixed: Ridge, Lasso, ElasticNet, RandomForest, GradientBoosting
- 18 tuned: All main pipeline models with Optuna tuning
- 7 ensembles: mean, median, inverse_rmse, top_5, bma, stacking, stacking_unconstrained

Horizons:
- 4Q (1yr): For Michigan 1yr, SPF 1yr gaps
- 20Q (5yr): For Michigan 5yr gaps
- 40Q (10yr): For SPF 10yr gaps

Usage:
    # Run all horizons with full tuning (level inflation)
    python -m Code.Rationality_Benchmarks.run_ml_oracle

    # Run delta (change) inflation forecasts
    python -m Code.Rationality_Benchmarks.run_ml_oracle --target-type delta

    # Resume from partial results (skip completed horizons)
    python -m Code.Rationality_Benchmarks.run_ml_oracle --resume

    # Specific horizons only
    python -m Code.Rationality_Benchmarks.run_ml_oracle --horizons 4

    # Quick mode (fewer trials)
    python -m Code.Rationality_Benchmarks.run_ml_oracle --quick

    # Adjust parallelism
    python -m Code.Rationality_Benchmarks.run_ml_oracle --n-jobs 8

Output:
    Output/ML_Oracle/              (for level target)
    Output/ML_Oracle_Delta/        (for delta target)
    ├── {horizon}q/tuning/     (Phase 1: best params)
    ├── {horizon}q/predictions/(Phase 2+3: rolling predictions)
    ├── {horizon}q/metrics/    (RMSE, MAE, R² for all models)
    └── summary/               (comparison tables)

    Input/Data/benchmarks/ml_oracle_forecasts.csv        (level, for gap computation)
    Input/Data/benchmarks/ml_oracle_delta_forecasts.csv   (delta, for expected change gaps)
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Run ML Oracle benchmark with full pipeline methodology"
    )
    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=[4, 20, 40],
        help="Forecast horizons in quarters (default: 4 20 40)",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=50,
        help="Optuna trials per model (default: 50)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel jobs (-1 for all cores, default: -1)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: fewer trials (10) for faster testing",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: Output/ML_Oracle for level, Output/ML_Oracle_Delta for delta)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output",
    )
    parser.add_argument(
        "--target-type",
        type=str,
        choices=["level", "delta"],
        default="level",
        help="Target type: 'level' for inflation levels, 'delta' for changes (default: level)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing results (skip completed horizons)",
    )

    args = parser.parse_args()

    # Set output directory based on target_type if not explicitly provided
    if args.output_dir is None:
        if args.target_type == "delta":
            args.output_dir = "Output/ML_Oracle_Delta"
        else:
            args.output_dir = "Output/ML_Oracle"

    # Quick mode override
    if args.quick:
        args.n_trials = 10
        logger.info("Quick mode: using 10 Optuna trials per model")

    # Resume mode: skip horizons that already exist in output
    if args.resume:
        if args.target_type == "delta":
            forecast_path = Path("Input/Data/benchmarks/ml_oracle_delta_forecasts.csv")
        else:
            forecast_path = Path("Input/Data/benchmarks/ml_oracle_forecasts.csv")

        if forecast_path.exists():
            import pandas as pd
            existing_df = pd.read_csv(forecast_path)
            existing_horizons = set(existing_df["horizon"].unique())
            missing_horizons = [h for h in args.horizons if h not in existing_horizons]

            if not missing_horizons:
                print(f"All horizons {args.horizons} already exist in {forecast_path}")
                print("Nothing to do. Exiting.")
                return 0

            print(f"Resume mode: horizons {sorted(existing_horizons)} already exist")
            print(f"Running missing horizons: {missing_horizons}")
            args.horizons = missing_horizons

    print("=" * 70)
    print("ML ORACLE BENCHMARK - FULL IMPLEMENTATION")
    print("=" * 70)
    print()
    print("Configuration:")
    print(f"  Target type:   {args.target_type}")
    print(f"  Horizons:      {args.horizons} quarters")
    print(f"  Optuna trials: {args.n_trials}")
    print(f"  Parallel jobs: {args.n_jobs}")
    print(f"  Output dir:    {args.output_dir}")
    print(f"  Resume:        {args.resume}")
    print()
    print("Models (30 per horizon):")
    print("  Fixed (5):     Ridge, Lasso, ElasticNet, RandomForest, GradientBoosting")
    print("  Tuned (18):    random_walk, historical_mean, ar1, ridge, lasso,")
    print("                 elastic_net, random_forest, xgboost, lightgbm,")
    print("                 gpr_matern15, gpr_matern25, gpr_rq,")
    print("                 rolling_enet, tvp, bsts, ucm, llt, markov_switching")
    print("  Ensembles (7): mean, median, inverse_rmse, top_5, bma, stacking,")
    print("                 stacking_unconstrained")
    print()
    print("Three-Phase Methodology:")
    print("  Phase 1: Tune 18 models on first 70% (expanding CV, Optuna)")
    print("  Phase 2: Rolling predictions for FULL sample (all 23 base models)")
    print("  Phase 3: Ensemble predictions (combine base model forecasts)")
    print()
    print("Settings:")
    print("  - Expanding window CV: 40Q min train, 1Q gap")
    print("  - Features include inflation at survey time (lagged vs target)")
    print("  - Target is inflation at t+h (forward-shifted)")
    print()

    # Run the Oracle
    start_time = time.time()

    try:
        from .ml_oracle import MLOracle

        oracle = MLOracle(
            horizons=args.horizons,
            n_trials=args.n_trials,
            n_jobs=args.n_jobs,
            target_type=args.target_type,
        )

        results = oracle.fit(verbose=not args.quiet)
        oracle.save_results(output_dir=Path(args.output_dir))

        # Extend forecasts to cover all survey dates (AR(1) for dates
        # where realized inflation isn't yet available)
        from .ml_oracle import save_extended_oracle_forecasts, save_extended_oracle_delta_forecasts

        if args.target_type == "delta":
            save_extended_oracle_delta_forecasts(verbose=not args.quiet)
        else:
            save_extended_oracle_forecasts(verbose=not args.quiet)

        # Determine output filename based on target type
        if args.target_type == "delta":
            forecast_file = "Input/Data/benchmarks/ml_oracle_delta_forecasts.csv"
        else:
            forecast_file = "Input/Data/benchmarks/ml_oracle_forecasts.csv"

        elapsed = time.time() - start_time

        print()
        print("=" * 70)
        print("ML ORACLE COMPLETE")
        print("=" * 70)
        print(f"Total time: {elapsed / 60:.1f} minutes")
        print()
        print("Best models by horizon:")
        for horizon in args.horizons:
            hr = results.horizon_results[horizon]
            print(f"  {horizon}Q ({horizon//4}yr): {hr.best_model} (RMSE = {hr.best_rmse:.4f})")
        print()
        print("Output files:")
        print(f"  Detailed:  {args.output_dir}/")
        print(f"  Forecasts: {forecast_file}")
        print()

        # Validation check
        for horizon in args.horizons:
            hr = results.horizon_results[horizon]
            if hr.best_rmse < 0.5:
                print(f"WARNING: {horizon}Q RMSE ({hr.best_rmse:.4f}) suspiciously low!")
                print("         Check for data leakage.")

        # Print comparison table
        print()
        print("Model Comparison (sorted by RMSE):")
        print("-" * 70)

        for horizon in args.horizons:
            print(f"\n{horizon}Q Horizon:")
            hr = results.horizon_results[horizon]
            sorted_models = sorted(
                hr.model_results.items(),
                key=lambda x: x[1].rmse
            )
            for i, (name, result) in enumerate(sorted_models[:10]):
                marker = " *" if name == hr.best_model else ""
                tuned = "tuned" if result.is_tuned else "fixed"
                print(f"  {i+1:2}. {name:25} RMSE={result.rmse:.4f}  ({tuned}){marker}")

    except Exception as e:
        logger.error(f"ML Oracle failed: {e}")
        raise

    return 0


if __name__ == "__main__":
    sys.exit(main())
