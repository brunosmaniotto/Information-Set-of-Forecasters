"""Compute all disagreement measures using microdata.

INTRA-SURVEY DISAGREEMENT (IQR and STD from individual SPF forecasts):
- Levels: IQR/STD of individual expectations
- Errors: IQR/STD of individual forecast errors
- Gaps: IQR/STD of individual rationality gaps (per benchmark)

INTER-SURVEY DISAGREEMENT (SPF - Michigan):
- Levels: spf_1yr - michigan_1yr, spf_10yr - michigan_5yr
- Errors: spf_1yr_error - michigan_1yr_error, etc.
- Gaps: spf_gap - michigan_gap (per benchmark)

Output:
- Input/Data/processed/intra_disagreement.csv (10 targets)
- Input/Data/processed/inter_disagreement.csv (10 targets)
"""

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .config import DATA_RAW, DATA_PROCESSED, TRAINING_SAMPLE_START, TRAINING_SAMPLE_END

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
BENCHMARKS_DIR = PROJECT_ROOT / "Input" / "Data" / "benchmarks"


# =============================================================================
# Data Loading
# =============================================================================

def load_individual_forecasts(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load individual SPF forecasts (microdata).

    Returns:
        DataFrame with date, id, forecast columns.
    """
    if data_dir is None:
        data_dir = DATA_RAW / "surveys" / "spf"

    path = data_dir / "spf_cpi_individual.csv"
    df = pd.read_csv(path)

    # Find relevant columns
    # CPI6 = Q+4 = 1 year ahead
    # Note: CPI1=Q-1 (realized), CPI2=Q+0 (nowcast), CPI3=Q+1, CPI4=Q+2, CPI5=Q+3, CPI6=Q+4 (1yr)
    cpi6_cols = [c for c in df.columns if c.upper() == "CPI6"]
    if not cpi6_cols:
        cpi6_cols = [c for c in df.columns if "CPI" in c.upper() and "6" in c]

    id_cols = [c for c in df.columns if c.upper() == "ID"]

    df = df[["YEAR", "QUARTER", id_cols[0], cpi6_cols[0]]].copy()
    df = df.rename(columns={id_cols[0]: "id", cpi6_cols[0]: "forecast"})

    # Create end-of-quarter date
    df["date"] = pd.to_datetime(
        df["YEAR"].astype(str) + "-Q" + df["QUARTER"].astype(str)
    ) + pd.offsets.QuarterEnd(0)

    df = df.dropna(subset=["forecast"])

    return df[["date", "id", "forecast"]]


def load_realized_inflation(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load realized inflation for error computation."""
    if data_dir is None:
        data_dir = DATA_RAW / "actuals"

    path = data_dir / "realized_inflation.csv"
    df = pd.read_csv(path, parse_dates=["date"])

    # Compute YoY inflation
    df["cpi_headline_yoy"] = df["cpi_headline"].pct_change(12, fill_method=None) * 100

    # Convert to quarterly
    df = df.set_index("date").resample("QE").last().reset_index()

    # Create realized at t+4 (what we're forecasting)
    df["realized_1yr"] = df["cpi_headline_yoy"].shift(-4)

    return df[["date", "realized_1yr"]]


def load_benchmarks(benchmark_dir: Optional[Path] = None) -> Dict[str, pd.DataFrame]:
    """Load benchmark forecasts with all horizons.

    Returns benchmarks with 'horizon' column preserved so that gap
    disagreement functions can filter to the appropriate horizon:
    - SPF 1yr uses h=4Q
    - Michigan 1yr uses h=4Q
    - Michigan 5yr uses h=20Q

    Note: This file only computes SPF disagreement (1yr only), so
    all horizons are kept but only h=4Q will be used.
    """
    if benchmark_dir is None:
        benchmark_dir = BENCHMARKS_DIR

    benchmarks = {}

    # Map benchmark names to file names
    benchmark_files = {
        "bvar": "bvar_forecasts.csv",
        "pcbma": "pcbma_forecasts_extended.csv",
        "oracle": "ml_oracle_forecasts.csv",
    }

    for name, filename in benchmark_files.items():
        path = benchmark_dir / filename
        if path.exists():
            df = pd.read_csv(path)

            # Handle different date column names
            if "forecast_origin" in df.columns:
                df["date"] = pd.to_datetime(df["forecast_origin"])
            elif "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
            else:
                continue  # Skip if no date column

            # Handle different forecast column names
            if "forecast_mean" in df.columns:
                df["forecast"] = df["forecast_mean"]
            elif "forecast" not in df.columns:
                continue  # Skip if no forecast column

            # Keep horizon column if exists, filter to h=4Q for SPF (1yr only)
            if "horizon" in df.columns:
                df = df[df["horizon"] == 4]  # SPF only has 1yr individual data

            df = df[["date", "forecast"]].copy()
            df["date"] = df["date"] + pd.offsets.QuarterEnd(0)
            benchmarks[name] = df

    return benchmarks


def load_survey_levels(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load aggregate survey levels."""
    if data_dir is None:
        data_dir = DATA_PROCESSED
    return pd.read_csv(data_dir / "survey_levels.csv", parse_dates=["date"])


def load_survey_errors(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load aggregate survey errors."""
    if data_dir is None:
        data_dir = DATA_PROCESSED
    return pd.read_csv(data_dir / "survey_errors.csv", parse_dates=["date"])


def load_rationality_gaps(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load aggregate rationality gaps."""
    if data_dir is None:
        data_dir = DATA_PROCESSED
    path = data_dir / "rationality_gaps.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    return pd.DataFrame()


# =============================================================================
# Intra-Survey Disagreement (from microdata)
# =============================================================================

def compute_intra_disagreement(
    min_forecasters: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute intra-survey disagreement using individual forecaster data.

    For each quarter, computes IQR and STD across individual forecasters for:
    - Levels (raw forecasts)
    - Errors (individual forecast - realized)
    - Gaps (individual forecast - benchmark, for each benchmark)

    Args:
        min_forecasters: Minimum forecasters required per quarter.
        verbose: Whether to print progress.

    Returns:
        DataFrame with IQR and STD columns.
    """
    if verbose:
        print("\n" + "-" * 60)
        print("INTRA-SURVEY DISAGREEMENT (from microdata)")
        print("-" * 60)

    # Load data
    individuals = load_individual_forecasts()
    realized = load_realized_inflation()
    benchmarks = load_benchmarks()

    if verbose:
        print(f"  Individual forecasts: {len(individuals)} obs")
        print(f"  Benchmarks available: {list(benchmarks.keys())}")

    # Filter to training sample (1992Q1 to 2024Q4)
    individuals = individuals[
        (individuals["date"] >= TRAINING_SAMPLE_START) &
        (individuals["date"] <= TRAINING_SAMPLE_END)
    ]

    # Merge with realized inflation
    individuals = individuals.merge(realized, on="date", how="left")

    # Compute individual errors
    individuals["error"] = individuals["forecast"] - individuals["realized_1yr"]

    # Compute individual gaps for each benchmark
    for name, benchmark_df in benchmarks.items():
        benchmark_df = benchmark_df.rename(columns={"forecast": f"benchmark_{name}"})
        individuals = individuals.merge(benchmark_df, on="date", how="left")
        individuals[f"gap_{name}"] = individuals["forecast"] - individuals[f"benchmark_{name}"]

    # Group by date and compute IQR/STD
    results = []

    for date, group in individuals.groupby("date"):
        if len(group) < min_forecasters:
            continue

        row = {"date": date, "n_forecasters": len(group)}

        # Levels
        row["spf_iqr_level"] = group["forecast"].quantile(0.75) - group["forecast"].quantile(0.25)
        row["spf_std_level"] = group["forecast"].std()

        # Errors
        errors = group["error"].dropna()
        if len(errors) >= min_forecasters:
            row["spf_iqr_error"] = errors.quantile(0.75) - errors.quantile(0.25)
            row["spf_std_error"] = errors.std()

        # Gaps for each benchmark
        for name in benchmarks.keys():
            gaps = group[f"gap_{name}"].dropna()
            if len(gaps) >= min_forecasters:
                row[f"spf_iqr_gap_{name}"] = gaps.quantile(0.75) - gaps.quantile(0.25)
                row[f"spf_std_gap_{name}"] = gaps.std()

        results.append(row)

    df = pd.DataFrame(results)

    if verbose:
        print(f"\n  Output: {len(df)} quarters")
        for col in df.columns:
            if col not in ["date", "n_forecasters"]:
                mean = df[col].mean()
                n = df[col].notna().sum()
                print(f"    {col}: mean={mean:.3f}, n={n}")

    return df


# =============================================================================
# Inter-Survey Disagreement (SPF - Michigan)
# =============================================================================

def compute_inter_disagreement(verbose: bool = True) -> pd.DataFrame:
    """Compute inter-survey disagreement (SPF - Michigan).

    For short and long horizons, computes:
    - Level difference: spf - michigan
    - Error difference: spf_error - michigan_error
    - Gap difference: spf_gap - michigan_gap (for each benchmark)

    Args:
        verbose: Whether to print progress.

    Returns:
        DataFrame with inter-survey difference columns.
    """
    if verbose:
        print("\n" + "-" * 60)
        print("INTER-SURVEY DISAGREEMENT (SPF - Michigan)")
        print("-" * 60)

    # Load data
    levels = load_survey_levels()
    errors = load_survey_errors()
    gaps = load_rationality_gaps()

    results = levels[["date"]].copy()

    # Level differences
    if verbose:
        print("\n  Level differences:")

    if "spf_1yr" in levels.columns and "michigan_1yr" in levels.columns:
        results["inter_level_short"] = levels["spf_1yr"] - levels["michigan_1yr"]
        if verbose:
            print(f"    inter_level_short: mean={results['inter_level_short'].mean():.2f}")

    if "spf_10yr" in levels.columns and "michigan_5yr" in levels.columns:
        results["inter_level_long"] = levels["spf_10yr"] - levels["michigan_5yr"]
        if verbose:
            print(f"    inter_level_long: mean={results['inter_level_long'].mean():.2f}")

    # Error differences
    if verbose:
        print("\n  Error differences:")

    if "spf_1yr_error" in errors.columns and "michigan_1yr_error" in errors.columns:
        results = results.merge(
            errors[["date", "spf_1yr_error", "michigan_1yr_error"]],
            on="date", how="left"
        )
        results["inter_error_short"] = results["spf_1yr_error"] - results["michigan_1yr_error"]
        results = results.drop(columns=["spf_1yr_error", "michigan_1yr_error"])
        if verbose:
            print(f"    inter_error_short: mean={results['inter_error_short'].mean():.2f}")

    if "spf_10yr_error" in errors.columns and "michigan_5yr_error" in errors.columns:
        results = results.merge(
            errors[["date", "spf_10yr_error", "michigan_5yr_error"]],
            on="date", how="left"
        )
        results["inter_error_long"] = results["spf_10yr_error"] - results["michigan_5yr_error"]
        results = results.drop(columns=["spf_10yr_error", "michigan_5yr_error"])
        if verbose:
            print(f"    inter_error_long: mean={results['inter_error_long'].mean():.2f}")

    # Gap differences (for each benchmark)
    if not gaps.empty:
        if verbose:
            print("\n  Gap differences:")

        for benchmark in ["bvar", "pcbma", "oracle"]:
            spf_col = f"spf_1yr_gap_{benchmark}"
            mich_col = f"michigan_1yr_gap_{benchmark}"

            if spf_col in gaps.columns and mich_col in gaps.columns:
                results = results.merge(
                    gaps[["date", spf_col, mich_col]], on="date", how="left"
                )
                results[f"inter_gap_short_{benchmark}"] = results[spf_col] - results[mich_col]
                results = results.drop(columns=[spf_col, mich_col])
                if verbose:
                    mean = results[f"inter_gap_short_{benchmark}"].mean()
                    print(f"    inter_gap_short_{benchmark}: mean={mean:.2f}")

            # Long horizon
            spf_col = f"spf_10yr_gap_{benchmark}"
            mich_col = f"michigan_5yr_gap_{benchmark}"

            if spf_col in gaps.columns and mich_col in gaps.columns:
                results = results.merge(
                    gaps[["date", spf_col, mich_col]], on="date", how="left"
                )
                results[f"inter_gap_long_{benchmark}"] = results[spf_col] - results[mich_col]
                results = results.drop(columns=[spf_col, mich_col])
                if verbose:
                    mean = results[f"inter_gap_long_{benchmark}"].mean()
                    print(f"    inter_gap_long_{benchmark}: mean={mean:.2f}")

    return results


# =============================================================================
# Main
# =============================================================================

def compute_all_disagreement(
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Compute all disagreement measures.

    Args:
        output_dir: Path to save results.
        verbose: Whether to print progress.

    Returns:
        Dictionary with intra and inter disagreement DataFrames.
    """
    if output_dir is None:
        output_dir = DATA_PROCESSED

    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("COMPUTING ALL DISAGREEMENT MEASURES")
        print("=" * 60)

    # Compute intra-survey disagreement
    intra = compute_intra_disagreement(verbose=verbose)

    # Compute inter-survey disagreement
    inter = compute_inter_disagreement(verbose=verbose)

    # Save
    intra_path = output_dir / "intra_disagreement.csv"
    intra.to_csv(intra_path, index=False)

    inter_path = output_dir / "inter_disagreement.csv"
    inter.to_csv(inter_path, index=False)

    if verbose:
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(f"\n  Intra-survey disagreement: {intra_path}")
        print(f"    Shape: {intra.shape}")
        print(f"    Targets: {[c for c in intra.columns if c not in ['date', 'n_forecasters']]}")

        print(f"\n  Inter-survey disagreement: {inter_path}")
        print(f"    Shape: {inter.shape}")
        print(f"    Targets: {[c for c in inter.columns if c != 'date']}")

        print("\n" + "=" * 60)
        print("COMPUTATION COMPLETE")
        print("=" * 60)

    return {"intra": intra, "inter": inter}


if __name__ == "__main__":
    compute_all_disagreement()
