"""Compute rationality gaps (Survey - Benchmark) for all combinations.

Rationality Gap = Survey Expectation - Benchmark Forecast

This represents how much surveys deviate from "rational" benchmarks.

Surveys (4):
- michigan_1yr (horizon: 4Q)
- michigan_5yr (horizon: 20Q)
- spf_1yr (horizon: 4Q)
- spf_10yr (horizon: 40Q)

Benchmarks (3):
- BVAR (GLP 2015 - pre-computed via R)
- PC-BMA (Phillips Curve Bayesian Model Average)
- Oracle (ML best model - computed separately)

Output: Input/Data/processed/rationality_gaps.csv (12 gap columns)
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .config import DATA_PROCESSED

logger = logging.getLogger(__name__)

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
BENCHMARKS_DIR = PROJECT_ROOT / "Input" / "Data" / "benchmarks"

# Plausible annualized inflation forecast bounds (%).
# US CPI YoY has historically ranged from about -3% to +15%.
# Anything outside [-10, 20] is a model artifact (e.g. BVAR posterior
# mean exploding from fat-tailed MCMC draws during COVID).
FORECAST_CLIP_MIN = -10.0
FORECAST_CLIP_MAX = 20.0

# Survey horizon mapping (quarters)
SURVEY_HORIZONS = {
    "michigan_1yr": 4,
    "michigan_5yr": 20,
    "spf_1yr": 4,
    "spf_10yr": 40,
}


def load_survey_levels(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load survey expectation levels."""
    if data_dir is None:
        data_dir = DATA_PROCESSED
    path = data_dir / "survey_levels.csv"
    return pd.read_csv(path, parse_dates=["date"])


def load_bvar_forecasts(verbose: bool = True) -> Optional[pd.DataFrame]:
    """Load BVAR forecasts, trying pre-computed first then regenerating.

    Returns DataFrame with columns: date, horizon, forecast
    """
    # Try pre-computed forecasts
    precomputed_path = BENCHMARKS_DIR / "bvar_forecasts.csv"

    if precomputed_path.exists():
        if verbose:
            print(f"  Loading pre-computed BVAR from {precomputed_path}")

        df = pd.read_csv(precomputed_path)

        # Handle the column format from parallel_bvar_runner
        if "forecast_origin" in df.columns:
            df["date"] = pd.to_datetime(df["forecast_origin"])
        elif "date" not in df.columns:
            raise ValueError("BVAR forecasts missing date column")

        if "forecast_mean" in df.columns:
            df["forecast"] = df["forecast_mean"]
        elif "forecast" not in df.columns:
            raise ValueError("BVAR forecasts missing forecast column")

        # Keep relevant columns
        df = df[["date", "horizon", "forecast"]].copy()

        if verbose:
            print(f"    Loaded {len(df)} BVAR forecasts")
            print(f"    Horizons: {sorted(df['horizon'].unique())}")

        return df

    # Try to regenerate using Rationality_Benchmarks module
    if verbose:
        print("  Pre-computed BVAR not found. Attempting to generate...")

    try:
        from Code.Rationality_Benchmarks.bvar import (
            check_bvar_available,
            load_bvar_forecasts as load_bvar_from_module,
        )

        if check_bvar_available():
            df = load_bvar_from_module()
            if "forecast_origin" in df.columns:
                df["date"] = pd.to_datetime(df["forecast_origin"])
            if "forecast_mean" in df.columns:
                df["forecast"] = df["forecast_mean"]
            df = df[["date", "horizon", "forecast"]].copy()
            return df
        else:
            print("  WARNING: BVAR not available (no pre-computed file, no R/rpy2)")
            return None

    except ImportError as e:
        if verbose:
            print(f"  WARNING: Could not import BVAR module: {e}")
        return None
    except Exception as e:
        if verbose:
            print(f"  WARNING: BVAR loading failed: {e}")
        return None


def load_pcbma_forecasts(verbose: bool = True) -> Optional[pd.DataFrame]:
    """Load PC-BMA forecasts (extended version with full history)."""
    path = BENCHMARKS_DIR / "pcbma_forecasts_extended.csv"
    if not path.exists():
        path = BENCHMARKS_DIR / "pcbma_forecasts.csv"
    if path.exists():
        if verbose:
            print(f"  Loading PC-BMA from {path}")
        df = pd.read_csv(path, parse_dates=["date"])
        if "forecast_mean" in df.columns:
            df["forecast"] = df["forecast_mean"]
        return df[["date", "horizon", "forecast"]] if "horizon" in df.columns else df

    if verbose:
        print("  PC-BMA forecasts not found")
    return None


def load_oracle_forecasts(verbose: bool = True) -> Optional[pd.DataFrame]:
    """Load ML Oracle (best model) forecasts."""
    path = BENCHMARKS_DIR / "ml_oracle_forecasts.csv"
    if path.exists():
        if verbose:
            print(f"  Loading ML Oracle from {path}")
        df = pd.read_csv(path, parse_dates=["date"])
        if "forecast_mean" in df.columns:
            df["forecast"] = df["forecast_mean"]
        return df

    if verbose:
        print("  ML Oracle forecasts not found (run forecasting pipeline on realized_inflation target)")
    return None


def _clip_forecasts(
    df: pd.DataFrame,
    name: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """Clip benchmark forecasts to plausible inflation range.

    Replaces values outside [FORECAST_CLIP_MIN, FORECAST_CLIP_MAX] with NaN
    so they don't produce misleading gaps.
    """
    raw = df["forecast"]
    out_of_range = (raw < FORECAST_CLIP_MIN) | (raw > FORECAST_CLIP_MAX)
    n_clipped = out_of_range.sum()
    if n_clipped > 0 and verbose:
        extremes = raw[out_of_range]
        print(f"    WARNING: {name} has {n_clipped} forecasts outside "
              f"[{FORECAST_CLIP_MIN}, {FORECAST_CLIP_MAX}], setting to NaN "
              f"(range: {extremes.min():.2f} to {extremes.max():.2f})")
    df = df.copy()
    df.loc[out_of_range, "forecast"] = np.nan
    return df


def load_benchmark_forecasts(verbose: bool = True) -> Dict[str, pd.DataFrame]:
    """Load all available benchmark forecasts.

    Forecasts outside the plausible inflation range are set to NaN.

    Returns:
        Dictionary mapping benchmark name to DataFrame with date, horizon, forecast.
    """
    benchmarks = {}

    # BVAR
    bvar = load_bvar_forecasts(verbose=verbose)
    if bvar is not None:
        bvar = _clip_forecasts(bvar, "bvar", verbose=verbose)
        benchmarks["bvar"] = bvar

    # PC-BMA
    pcbma = load_pcbma_forecasts(verbose=verbose)
    if pcbma is not None:
        pcbma = _clip_forecasts(pcbma, "pcbma", verbose=verbose)
        benchmarks["pcbma"] = pcbma

    # Oracle
    oracle = load_oracle_forecasts(verbose=verbose)
    if oracle is not None:
        oracle = _clip_forecasts(oracle, "oracle", verbose=verbose)
        benchmarks["oracle"] = oracle

    return benchmarks


def compute_gaps_for_benchmark(
    surveys: pd.DataFrame,
    benchmark: pd.DataFrame,
    benchmark_name: str,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute gaps between surveys and a single benchmark.

    Each survey has a specific horizon (e.g., michigan_1yr = 4Q).
    We match survey to benchmark at the corresponding horizon.

    Args:
        surveys: Survey levels with michigan_1yr, michigan_5yr, spf_1yr, spf_10yr.
        benchmark: Benchmark forecasts with date, horizon, forecast.
        benchmark_name: Name for column naming.

    Returns:
        DataFrame with gap columns.
    """
    gaps = surveys[["date"]].copy()

    for survey_col, horizon in SURVEY_HORIZONS.items():
        if survey_col not in surveys.columns:
            continue

        # Get benchmark forecasts at this horizon
        if "horizon" not in benchmark.columns:
            raise ValueError(
                f"Benchmark '{benchmark_name}' missing 'horizon' column. "
                f"Cannot match survey horizon {horizon}Q for {survey_col}. "
                f"Benchmarks must specify forecast horizons explicitly."
            )

        bench_at_horizon = benchmark[benchmark["horizon"] == horizon][
            ["date", "forecast"]
        ].copy()

        if len(bench_at_horizon) == 0:
            raise ValueError(
                f"Benchmark '{benchmark_name}' has no forecasts at horizon {horizon}Q "
                f"(required for {survey_col}). Available horizons: "
                f"{sorted(benchmark['horizon'].unique().tolist())}"
            )

        # Convert benchmark dates to end-of-quarter to match survey dates
        bench_at_horizon["date"] = pd.to_datetime(bench_at_horizon["date"])
        bench_at_horizon["date"] = bench_at_horizon["date"] + pd.offsets.QuarterEnd(0)

        # Merge
        merged = surveys[["date", survey_col]].merge(
            bench_at_horizon.rename(columns={"forecast": "benchmark"}),
            on="date",
            how="left",
        )

        # Compute gap
        gap_col = f"{survey_col}_gap_{benchmark_name}"
        gaps[gap_col] = merged[survey_col] - merged["benchmark"]

    return gaps


def compute_all_gaps(
    data_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute all rationality gaps.

    Args:
        data_dir: Path to processed data.
        output_dir: Path to save results.
        verbose: Whether to print progress.

    Returns:
        DataFrame with all gap columns.
    """
    if data_dir is None:
        data_dir = DATA_PROCESSED
    if output_dir is None:
        output_dir = DATA_PROCESSED

    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("COMPUTING RATIONALITY GAPS")
        print("=" * 60)

    # Load surveys
    if verbose:
        print("\nLoading survey levels...")
    surveys = load_survey_levels(data_dir)
    if verbose:
        print(f"  Surveys: {surveys.shape}")
        survey_cols = [c for c in surveys.columns if c in SURVEY_HORIZONS]
        print(f"  Available: {survey_cols}")

    # Load benchmarks
    if verbose:
        print("\nLoading benchmarks...")
    benchmarks = load_benchmark_forecasts(verbose=verbose)

    if not benchmarks:
        print("\nWARNING: No benchmark files found!")
        print("To generate BVAR forecasts:")
        print("  1. Copy bvar_forecasts.csv to Input/Data/benchmarks/")
        print("  2. Or run: python -m Code.Rationality_Benchmarks.parallel_bvar_runner")
        return pd.DataFrame()

    # Start with date column
    gaps = surveys[["date"]].copy()

    # Compute gaps for each benchmark
    if verbose:
        print("\nComputing gaps...")

    for name, benchmark_df in benchmarks.items():
        df_with_gaps = compute_gaps_for_benchmark(
            surveys, benchmark_df, name, verbose=verbose
        )

        # Extract gap columns
        gap_cols = [c for c in df_with_gaps.columns if f"_gap_{name}" in c]
        for col in gap_cols:
            gaps[col] = df_with_gaps[col]

        if verbose and gap_cols:
            n_valid = df_with_gaps[gap_cols].notna().sum().mean()
            print(f"  {name}: {len(gap_cols)} gaps, ~{n_valid:.0f} valid obs each")

    # Sort and save
    gaps = gaps.sort_values("date").reset_index(drop=True)

    path = output_dir / "rationality_gaps.csv"
    gaps.to_csv(path, index=False)

    if verbose:
        print(f"\nSaved: {path}")
        print(f"Shape: {gaps.shape}")

        gap_cols = [c for c in gaps.columns if "_gap_" in c]
        print(f"Gap columns: {len(gap_cols)}")

        # Summary statistics
        if gap_cols:
            print("\nGap summary (mean ± std):")
            for col in gap_cols:
                mean = gaps[col].mean()
                std = gaps[col].std()
                n = gaps[col].notna().sum()
                print(f"  {col}: {mean:.2f} ± {std:.2f} (n={n})")

        print("\n" + "=" * 60)
        print("COMPUTATION COMPLETE")
        print("=" * 60)

    return gaps


if __name__ == "__main__":
    compute_all_gaps()
