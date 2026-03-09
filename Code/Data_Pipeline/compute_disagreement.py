"""Compute survey disagreement from individual forecaster data.

Computes disagreement measures for both SPF (professional) and Michigan (household)
surveys to enable cross-survey comparison in Section 5.

Level = Raw forecast dispersion
Error = Survey Forecast - Realized
Gap = Survey Forecast - Benchmark Forecast

SPF: 1-year (CPI6 = Q+4) and 10-year (CPI10) horizons

NOTE on SPF horizon naming (per Philadelphia Fed documentation):
  CPI1 = Previous quarter (Q-1) - realized, not a forecast
  CPI2 = Current quarter (Q+0) - nowcast
  CPI3 = Q+1 (1 quarter ahead)
  CPI4 = Q+2 (2 quarters ahead)
  CPI5 = Q+3 (3 quarters ahead)
  CPI6 = Q+4 (4 quarters ahead = 1 YEAR)
Michigan: 1-year and 5-year horizons (PX1, PX5 microdata)

Output:
- Input/Data/processed/spf_disagreement.csv
- Input/Data/processed/michigan_disagreement.csv
- Input/Data/processed/survey_error_disagreement.csv
- Input/Data/processed/survey_gap_disagreement_{benchmark}.csv
"""

from pathlib import Path
from typing import Dict, Optional, Literal

import numpy as np
import pandas as pd

from .config import DATA_RAW, DATA_PROCESSED, TRAINING_SAMPLE_START, TRAINING_SAMPLE_END
from .load_michigan_microdata import load_michigan_individual


# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
BENCHMARKS_DIR = PROJECT_ROOT / "Input" / "Data" / "benchmarks"


def load_benchmarks_with_horizons(
    benchmark_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Load benchmark forecasts with all horizons preserved.

    Returns benchmarks with 'horizon' column so gap disagreement functions
    can filter to the appropriate horizon:
    - SPF 1yr / Michigan 1yr uses h=4Q
    - Michigan 5yr uses h=20Q

    Returns:
        Dictionary of benchmark name -> DataFrame with date, forecast, horizon columns.
    """
    if benchmark_dir is None:
        benchmark_dir = BENCHMARKS_DIR

    benchmarks = {}

    benchmark_files = {
        "bvar": "bvar_forecasts.csv",
        "pcbma": "pcbma_forecasts_extended.csv",
        "oracle": "ml_oracle_forecasts.csv",
    }

    for name, filename in benchmark_files.items():
        path = benchmark_dir / filename
        # Fallback: try base filename if extended version not found
        if not path.exists() and "extended" in filename:
            path = benchmark_dir / filename.replace("_extended", "")
        if not path.exists():
            if verbose:
                print(f"  {name}: file not found ({path})")
            continue

        df = pd.read_csv(path)

        # Handle different date column names
        if "forecast_origin" in df.columns:
            df["date"] = pd.to_datetime(df["forecast_origin"])
        elif "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        else:
            if verbose:
                print(f"  {name}: no date column found")
            continue

        # Handle different forecast column names
        if "forecast_mean" in df.columns:
            df["forecast"] = df["forecast_mean"]
        elif "forecast" not in df.columns:
            if verbose:
                print(f"  {name}: no forecast column found")
            continue

        # Keep horizon column and convert dates to end-of-quarter
        cols = ["date", "forecast"]
        if "horizon" in df.columns:
            cols.append("horizon")

        df = df[cols].copy()
        df["date"] = df["date"] + pd.offsets.QuarterEnd(0)
        benchmarks[name] = df

        if verbose:
            horizons = sorted(df["horizon"].unique()) if "horizon" in df.columns else ["N/A"]
            print(f"  {name}: {len(df)} forecasts, horizons={horizons}")

    return benchmarks


# =============================================================================
# SPF (Professional Forecasters) - 1-year horizon only
# =============================================================================

def load_spf_individual(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load individual SPF forecasts.

    Args:
        data_dir: Path to raw SPF data directory.

    Returns:
        DataFrame with columns: date, id, forecast
    """
    if data_dir is None:
        data_dir = DATA_RAW / "surveys" / "spf"

    path = data_dir / "spf_cpi_individual.csv"
    if not path.exists():
        raise FileNotFoundError(f"SPF individual data not found: {path}")

    df = pd.read_csv(path)

    # Find CPI6 column (1-year ahead = Q+4)
    # Note: CPI1=Q-1 (realized), CPI2=Q+0 (nowcast), CPI3=Q+1, CPI4=Q+2, CPI5=Q+3, CPI6=Q+4 (1yr)
    cpi6_cols = [c for c in df.columns if c.upper() == "CPI6"]
    if not cpi6_cols:
        cpi6_cols = [c for c in df.columns if "CPI" in c.upper() and "6" in c]
    if not cpi6_cols:
        raise ValueError("No CPI6 column found in SPF data")

    # Find ID column
    id_cols = [c for c in df.columns if c.upper() == "ID"]
    if not id_cols:
        raise ValueError("No ID column found in SPF data")

    df = df[["YEAR", "QUARTER", id_cols[0], cpi6_cols[0]]].copy()
    df = df.rename(columns={id_cols[0]: "id", cpi6_cols[0]: "forecast"})

    # Create date (end of quarter)
    df["date"] = pd.to_datetime(
        df["YEAR"].astype(str) + "-Q" + df["QUARTER"].astype(str)
    ) + pd.offsets.QuarterEnd(0)

    # Drop missing forecasts
    df = df.dropna(subset=["forecast"])

    return df[["date", "id", "forecast"]]


def load_spf_individual_10yr(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load individual SPF 10-year CPI forecasts.

    Args:
        data_dir: Path to raw SPF data directory.

    Returns:
        DataFrame with columns: date, id, forecast
    """
    if data_dir is None:
        data_dir = DATA_RAW / "surveys" / "spf"

    path = data_dir / "Individual_CPI10.xlsx"
    if not path.exists():
        raise FileNotFoundError(f"SPF 10-year individual data not found: {path}")

    df = pd.read_excel(path)

    # Find CPI10 column
    cpi10_cols = [c for c in df.columns if c.upper() == "CPI10"]
    if not cpi10_cols:
        raise ValueError("No CPI10 column found in SPF 10-year data")

    # Find ID column
    id_cols = [c for c in df.columns if c.upper() == "ID"]
    if not id_cols:
        raise ValueError("No ID column found in SPF 10-year data")

    df = df[["YEAR", "QUARTER", id_cols[0], cpi10_cols[0]]].copy()
    df = df.rename(columns={id_cols[0]: "id", cpi10_cols[0]: "forecast"})

    # Create date (end of quarter)
    df["date"] = pd.to_datetime(
        df["YEAR"].astype(str) + "-Q" + df["QUARTER"].astype(str)
    ) + pd.offsets.QuarterEnd(0)

    # Drop missing forecasts
    df = df.dropna(subset=["forecast"])

    return df[["date", "id", "forecast"]]


def compute_spf_level_disagreement(
    forecasts: pd.DataFrame,
    min_forecasters: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute SPF level disagreement (raw forecast dispersion).

    Args:
        forecasts: Individual forecasts with date, id, forecast columns.
        min_forecasters: Minimum number of forecasters per quarter.
        verbose: Whether to print progress.

    Returns:
        DataFrame with IQR and STD of raw individual forecasts.
    """
    if verbose:
        print("\nComputing SPF level disagreement...")

    df = forecasts.dropna(subset=["forecast"])
    grouped = df.groupby("date")["forecast"]

    disagreement = pd.DataFrame({
        "date": grouped.first().index,
        "spf_1yr_iqr": grouped.apply(lambda x: x.quantile(0.75) - x.quantile(0.25)),
        "spf_1yr_std": grouped.std(),
        "spf_1yr_mean": grouped.mean(),
        "spf_1yr_median": grouped.median(),
        "spf_1yr_n": grouped.count(),
    }).reset_index(drop=True)

    disagreement = disagreement[disagreement["spf_1yr_n"] >= min_forecasters]

    if verbose:
        print(f"  Valid quarters: {len(disagreement)}")
        print(f"  Mean IQR: {disagreement['spf_1yr_iqr'].mean():.2f}%")

    return disagreement


def compute_spf_10yr_level_disagreement(
    forecasts: pd.DataFrame,
    min_forecasters: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute SPF 10-year level disagreement (raw forecast dispersion).

    Args:
        forecasts: Individual 10-year forecasts with date, id, forecast columns.
        min_forecasters: Minimum number of forecasters per quarter.
        verbose: Whether to print progress.

    Returns:
        DataFrame with IQR and STD of raw individual 10-year forecasts.
    """
    if verbose:
        print("\nComputing SPF 10-year level disagreement...")

    df = forecasts.dropna(subset=["forecast"])
    grouped = df.groupby("date")["forecast"]

    disagreement = pd.DataFrame({
        "date": grouped.first().index,
        "spf_10yr_iqr": grouped.apply(lambda x: x.quantile(0.75) - x.quantile(0.25)),
        "spf_10yr_std": grouped.std(),
        "spf_10yr_mean": grouped.mean(),
        "spf_10yr_median": grouped.median(),
        "spf_10yr_n": grouped.count(),
    }).reset_index(drop=True)

    disagreement = disagreement[disagreement["spf_10yr_n"] >= min_forecasters]

    if verbose:
        print(f"  Valid quarters: {len(disagreement)}")
        print(f"  Mean IQR: {disagreement['spf_10yr_iqr'].mean():.2f}%")

    return disagreement


# =============================================================================
# Michigan (Household) - 1-year and 5-year horizons
# =============================================================================

def compute_michigan_level_disagreement(
    df: Optional[pd.DataFrame] = None,
    use_end_of_quarter_only: bool = True,
    min_respondents: int = 30,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute Michigan level disagreement for both horizons.

    Args:
        df: Individual data (if None, loads from file)
        use_end_of_quarter_only: Only use Mar, Jun, Sep, Dec responses
        min_respondents: Minimum respondents per quarter
        verbose: Whether to print progress

    Returns:
        DataFrame with IQR and STD for 1-year and 5-year horizons.
    """
    if verbose:
        print("\nComputing Michigan level disagreement...")

    if df is None:
        df = load_michigan_individual()

    if use_end_of_quarter_only:
        df = df[df["is_end_of_quarter"]].copy()
        if verbose:
            print(f"  Using end-of-quarter months: {len(df)} obs")

    results = []
    for quarter, group in df.groupby("quarter"):
        result = {
            "date": quarter.to_timestamp() + pd.offsets.QuarterEnd(0),
        }

        # 1-year horizon
        px1 = group["inflation_1yr"].dropna().values
        if len(px1) >= min_respondents:
            result["michigan_1yr_iqr"] = np.percentile(px1, 75) - np.percentile(px1, 25)
            result["michigan_1yr_std"] = px1.std()
            result["michigan_1yr_mean"] = px1.mean()
            result["michigan_1yr_median"] = np.median(px1)
            result["michigan_1yr_n"] = len(px1)
        else:
            for stat in ["iqr", "std", "mean", "median"]:
                result[f"michigan_1yr_{stat}"] = np.nan
            result["michigan_1yr_n"] = len(px1)

        # 5-year horizon
        px5 = group["inflation_5yr"].dropna().values
        if len(px5) >= min_respondents:
            result["michigan_5yr_iqr"] = np.percentile(px5, 75) - np.percentile(px5, 25)
            result["michigan_5yr_std"] = px5.std()
            result["michigan_5yr_mean"] = px5.mean()
            result["michigan_5yr_median"] = np.median(px5)
            result["michigan_5yr_n"] = len(px5)
        else:
            for stat in ["iqr", "std", "mean", "median"]:
                result[f"michigan_5yr_{stat}"] = np.nan
            result["michigan_5yr_n"] = len(px5)

        results.append(result)

    disagreement = pd.DataFrame(results)

    if verbose:
        print(f"  Valid quarters: {len(disagreement)}")
        print(f"  1-Year mean IQR: {disagreement['michigan_1yr_iqr'].mean():.2f}%")
        print(f"  5-Year mean IQR: {disagreement['michigan_5yr_iqr'].mean():.2f}%")

    return disagreement


# =============================================================================
# Error Disagreement (requires realized inflation)
# =============================================================================

def load_realized_inflation(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load realized inflation for error computation.

    Returns DataFrame with:
    - date
    - realized_1yr: CPI YoY at t+4 quarters (what 1-year forecasts are compared against)
    - realized_5yr: Compound annualized inflation from t to t+5 years
                    Formula: ((CPI_{t+20} / CPI_t)^(1/5) - 1) * 100
    - realized_10yr: Compound annualized inflation from t to t+10 years
                     Formula: ((CPI_{t+40} / CPI_t)^(1/10) - 1) * 100
    """
    if data_dir is None:
        data_dir = DATA_RAW / "actuals"

    path = data_dir / "realized_inflation.csv"
    if not path.exists():
        raise FileNotFoundError(f"Inflation data not found: {path}")

    df = pd.read_csv(path, parse_dates=["date"])

    # Compute YoY inflation for short-horizon
    df["cpi_headline_yoy"] = df["cpi_headline"].pct_change(12, fill_method=None) * 100

    # Convert to quarterly (end of quarter)
    df = df.set_index("date")
    df = df.resample("QE").last()
    df = df.reset_index()

    # 1-year realized: CPI YoY at t+4 quarters
    df["realized_1yr"] = df["cpi_headline_yoy"].shift(-4)

    # 5-year realized: Compound annualized inflation from t to t+20 quarters
    # Formula: ((CPI_{t+20} / CPI_t)^(1/5) - 1) * 100
    # This matches what the Michigan 5-year question asks about
    cpi_t = df["cpi_headline"]
    cpi_t20 = df["cpi_headline"].shift(-20)  # 20 quarters = 5 years
    df["realized_5yr"] = ((cpi_t20 / cpi_t) ** 0.2 - 1) * 100

    # 10-year realized: Compound annualized inflation from t to t+40 quarters
    # Formula: ((CPI_{t+40} / CPI_t)^(1/10) - 1) * 100
    # This matches what the SPF 10-year question asks about
    cpi_t40 = df["cpi_headline"].shift(-40)  # 40 quarters = 10 years
    df["realized_10yr"] = ((cpi_t40 / cpi_t) ** 0.1 - 1) * 100

    return df[["date", "realized_1yr", "realized_5yr", "realized_10yr"]]


def compute_spf_error_disagreement(
    forecasts: pd.DataFrame,
    realized: pd.DataFrame,
    min_forecasters: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute SPF error disagreement (1-year only)."""
    if verbose:
        print("\nComputing SPF error disagreement...")

    df = forecasts.merge(realized[["date", "realized_1yr"]], on="date", how="inner")
    df["error"] = df["forecast"] - df["realized_1yr"]
    df = df.dropna(subset=["error"])

    grouped = df.groupby("date")["error"]

    disagreement = pd.DataFrame({
        "date": grouped.first().index,
        "spf_error_1yr_iqr": grouped.apply(lambda x: x.quantile(0.75) - x.quantile(0.25)),
        "spf_error_1yr_std": grouped.std(),
        "spf_error_1yr_mean": grouped.mean(),
        "spf_error_1yr_n": grouped.count(),
    }).reset_index(drop=True)

    disagreement = disagreement[disagreement["spf_error_1yr_n"] >= min_forecasters]

    if verbose:
        print(f"  Valid quarters: {len(disagreement)}")

    return disagreement


def compute_spf_10yr_error_disagreement(
    forecasts: pd.DataFrame,
    realized: pd.DataFrame,
    min_forecasters: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute SPF 10-year error disagreement."""
    if verbose:
        print("\nComputing SPF 10-year error disagreement...")

    df = forecasts.merge(realized[["date", "realized_10yr"]], on="date", how="inner")
    df["error"] = df["forecast"] - df["realized_10yr"]
    df = df.dropna(subset=["error"])

    grouped = df.groupby("date")["error"]

    disagreement = pd.DataFrame({
        "date": grouped.first().index,
        "spf_error_10yr_iqr": grouped.apply(lambda x: x.quantile(0.75) - x.quantile(0.25)),
        "spf_error_10yr_std": grouped.std(),
        "spf_error_10yr_mean": grouped.mean(),
        "spf_error_10yr_n": grouped.count(),
    }).reset_index(drop=True)

    disagreement = disagreement[disagreement["spf_error_10yr_n"] >= min_forecasters]

    if verbose:
        print(f"  Valid quarters: {len(disagreement)}")

    return disagreement


def compute_michigan_error_disagreement(
    df: Optional[pd.DataFrame] = None,
    realized: Optional[pd.DataFrame] = None,
    use_end_of_quarter_only: bool = True,
    min_respondents: int = 30,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute Michigan error disagreement (1-year and 5-year)."""
    if verbose:
        print("\nComputing Michigan error disagreement...")

    if df is None:
        df = load_michigan_individual()

    if realized is None:
        realized = load_realized_inflation()

    if use_end_of_quarter_only:
        df = df[df["is_end_of_quarter"]].copy()

    # Merge with realized
    df["date_qe"] = df["quarter"].dt.to_timestamp() + pd.offsets.QuarterEnd(0)
    realized_indexed = realized.set_index("date")

    results = []
    for quarter, group in df.groupby("quarter"):
        date_qe = quarter.to_timestamp() + pd.offsets.QuarterEnd(0)
        result = {"date": date_qe}

        # Get realized values
        if date_qe in realized_indexed.index:
            real_1yr = realized_indexed.loc[date_qe, "realized_1yr"]
            real_5yr = realized_indexed.loc[date_qe, "realized_5yr"]
        else:
            real_1yr = np.nan
            real_5yr = np.nan

        # 1-year error disagreement
        px1 = group["inflation_1yr"].dropna().values
        if len(px1) >= min_respondents and not np.isnan(real_1yr):
            errors_1yr = px1 - real_1yr
            result["michigan_error_1yr_iqr"] = np.percentile(errors_1yr, 75) - np.percentile(errors_1yr, 25)
            result["michigan_error_1yr_std"] = errors_1yr.std()
            result["michigan_error_1yr_mean"] = errors_1yr.mean()
            result["michigan_error_1yr_n"] = len(errors_1yr)
        else:
            for stat in ["iqr", "std", "mean"]:
                result[f"michigan_error_1yr_{stat}"] = np.nan
            result["michigan_error_1yr_n"] = len(px1)

        # 5-year error disagreement
        px5 = group["inflation_5yr"].dropna().values
        if len(px5) >= min_respondents and not np.isnan(real_5yr):
            errors_5yr = px5 - real_5yr
            result["michigan_error_5yr_iqr"] = np.percentile(errors_5yr, 75) - np.percentile(errors_5yr, 25)
            result["michigan_error_5yr_std"] = errors_5yr.std()
            result["michigan_error_5yr_mean"] = errors_5yr.mean()
            result["michigan_error_5yr_n"] = len(errors_5yr)
        else:
            for stat in ["iqr", "std", "mean"]:
                result[f"michigan_error_5yr_{stat}"] = np.nan
            result["michigan_error_5yr_n"] = len(px5)

        results.append(result)

    disagreement = pd.DataFrame(results)

    if verbose:
        valid_1yr = disagreement["michigan_error_1yr_iqr"].notna().sum()
        valid_5yr = disagreement["michigan_error_5yr_iqr"].notna().sum()
        print(f"  Valid 1-year quarters: {valid_1yr}")
        print(f"  Valid 5-year quarters: {valid_5yr}")

    return disagreement


# =============================================================================
# Gap Disagreement (requires benchmark forecasts)
# =============================================================================

def compute_spf_gap_disagreement(
    forecasts: pd.DataFrame,
    benchmark: pd.DataFrame,
    benchmark_name: str,
    min_forecasters: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute SPF gap disagreement vs a benchmark (1-year only).

    SPF individual data is only available for 1-year horizon (CPI5 = Q+4).
    Filters benchmark to h=4Q if horizon column exists.
    """
    if verbose:
        print(f"\nComputing SPF gap disagreement vs {benchmark_name} (h=4Q)...")

    # Filter benchmark to 1-year horizon (4Q) if horizon column exists
    bench = benchmark.copy()
    if "horizon" in bench.columns:
        bench = bench[bench["horizon"] == 4]
        if verbose and len(bench) == 0:
            print(f"    WARNING: No {benchmark_name} forecasts at horizon 4Q")

    bench = bench.rename(columns={"forecast": "benchmark"})
    df = forecasts.merge(bench[["date", "benchmark"]], on="date", how="inner")
    df["gap"] = df["forecast"] - df["benchmark"]
    df = df.dropna(subset=["gap"])

    grouped = df.groupby("date")["gap"]

    disagreement = pd.DataFrame({
        "date": grouped.first().index,
        f"spf_gap_{benchmark_name}_1yr_iqr": grouped.apply(lambda x: x.quantile(0.75) - x.quantile(0.25)),
        f"spf_gap_{benchmark_name}_1yr_std": grouped.std(),
        f"spf_gap_{benchmark_name}_1yr_mean": grouped.mean(),
        f"spf_gap_{benchmark_name}_1yr_n": grouped.count(),
    }).reset_index(drop=True)

    disagreement = disagreement[disagreement[f"spf_gap_{benchmark_name}_1yr_n"] >= min_forecasters]

    if verbose:
        print(f"  Valid quarters: {len(disagreement)}")

    return disagreement


def compute_spf_10yr_gap_disagreement(
    forecasts: pd.DataFrame,
    benchmark: pd.DataFrame,
    benchmark_name: str,
    min_forecasters: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute SPF 10-year gap disagreement vs a benchmark.

    Filters benchmark to h=40Q if horizon column exists.
    """
    if verbose:
        print(f"\nComputing SPF 10-year gap disagreement vs {benchmark_name} (h=40Q)...")

    # Filter benchmark to 10-year horizon (40Q) if horizon column exists
    bench = benchmark.copy()
    if "horizon" in bench.columns:
        bench = bench[bench["horizon"] == 40]
        if verbose and len(bench) == 0:
            print(f"    WARNING: No {benchmark_name} forecasts at horizon 40Q")

    bench = bench.rename(columns={"forecast": "benchmark"})
    df = forecasts.merge(bench[["date", "benchmark"]], on="date", how="inner")
    df["gap"] = df["forecast"] - df["benchmark"]
    df = df.dropna(subset=["gap"])

    grouped = df.groupby("date")["gap"]

    disagreement = pd.DataFrame({
        "date": grouped.first().index,
        f"spf_gap_{benchmark_name}_10yr_iqr": grouped.apply(lambda x: x.quantile(0.75) - x.quantile(0.25)),
        f"spf_gap_{benchmark_name}_10yr_std": grouped.std(),
        f"spf_gap_{benchmark_name}_10yr_mean": grouped.mean(),
        f"spf_gap_{benchmark_name}_10yr_n": grouped.count(),
    }).reset_index(drop=True)

    disagreement = disagreement[disagreement[f"spf_gap_{benchmark_name}_10yr_n"] >= min_forecasters]

    if verbose:
        print(f"  Valid quarters: {len(disagreement)}")

    return disagreement


def compute_michigan_gap_disagreement(
    benchmark: pd.DataFrame,
    benchmark_name: str,
    horizon: Literal["1yr", "5yr"] = "1yr",
    df: Optional[pd.DataFrame] = None,
    use_end_of_quarter_only: bool = True,
    min_respondents: int = 30,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute Michigan gap disagreement vs a benchmark.

    Args:
        benchmark: Benchmark forecasts. If has 'horizon' column, will filter
                   to the appropriate horizon (1yr=4Q, 5yr=20Q).
        benchmark_name: Name for column naming.
        horizon: Survey horizon ("1yr" or "5yr").
        df: Michigan individual data.
        use_end_of_quarter_only: Only use end-of-quarter months.
        min_respondents: Minimum respondents per quarter.
        verbose: Print progress.

    Returns:
        DataFrame with gap disagreement (IQR, STD, mean).
    """
    # Map survey horizon to benchmark horizon in quarters
    horizon_quarters = {"1yr": 4, "5yr": 20}
    target_horizon_q = horizon_quarters[horizon]

    if verbose:
        print(f"\nComputing Michigan {horizon} gap disagreement vs {benchmark_name} (h={target_horizon_q}Q)...")

    if df is None:
        df = load_michigan_individual()

    if use_end_of_quarter_only:
        df = df[df["is_end_of_quarter"]].copy()

    # Filter benchmark to correct horizon if horizon column exists
    bench = benchmark.copy()
    if "horizon" in bench.columns:
        bench = bench[bench["horizon"] == target_horizon_q]
        if verbose and len(bench) == 0:
            print(f"    WARNING: No {benchmark_name} forecasts at horizon {target_horizon_q}Q")

    col = f"inflation_{horizon}"
    bench = bench.rename(columns={"forecast": "benchmark"})
    benchmark_indexed = bench.set_index("date")["benchmark"]

    results = []
    for quarter, group in df.groupby("quarter"):
        date_qe = quarter.to_timestamp() + pd.offsets.QuarterEnd(0)
        result = {"date": date_qe}

        vals = group[col].dropna().values

        if date_qe in benchmark_indexed.index:
            bench_val = benchmark_indexed[date_qe]
        else:
            bench_val = np.nan

        if len(vals) >= min_respondents and not np.isnan(bench_val):
            gaps = vals - bench_val
            result[f"michigan_gap_{benchmark_name}_{horizon}_iqr"] = np.percentile(gaps, 75) - np.percentile(gaps, 25)
            result[f"michigan_gap_{benchmark_name}_{horizon}_std"] = gaps.std()
            result[f"michigan_gap_{benchmark_name}_{horizon}_mean"] = gaps.mean()
            result[f"michigan_gap_{benchmark_name}_{horizon}_n"] = len(gaps)
        else:
            for stat in ["iqr", "std", "mean"]:
                result[f"michigan_gap_{benchmark_name}_{horizon}_{stat}"] = np.nan
            result[f"michigan_gap_{benchmark_name}_{horizon}_n"] = len(vals)

        results.append(result)

    return pd.DataFrame(results)


# =============================================================================
# Main Function
# =============================================================================

def compute_all_disagreement(
    output_dir: Optional[Path] = None,
    benchmarks: Optional[Dict[str, pd.DataFrame]] = None,
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Compute all disagreement measures for SPF and Michigan.

    Args:
        output_dir: Path to save processed data.
        benchmarks: Dictionary of benchmark name -> DataFrame with date, forecast.
        verbose: Whether to print progress.

    Returns:
        Dictionary with disagreement DataFrames.
    """
    if output_dir is None:
        output_dir = DATA_PROCESSED

    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("COMPUTING DISAGREEMENT MEASURES")
        print("=" * 60)

    results = {}

    # -------------------------------------------------------------------------
    # SPF Level Disagreement (1-year and 10-year)
    # -------------------------------------------------------------------------
    if verbose:
        print("\n[1/7] Loading SPF individual forecasts...")

    # 1-year forecasts
    try:
        spf_forecasts = load_spf_individual()
        spf_forecasts = spf_forecasts[
            (spf_forecasts["date"] >= TRAINING_SAMPLE_START) &
            (spf_forecasts["date"] <= TRAINING_SAMPLE_END)
        ]
        print(f"  Loaded {len(spf_forecasts)} SPF 1-year observations")

        spf_level = compute_spf_level_disagreement(spf_forecasts, verbose=verbose)
        results["spf_level"] = spf_level
    except FileNotFoundError as e:
        print(f"  Warning: {e}")
        spf_forecasts = None
        spf_level = None

    # 10-year forecasts
    try:
        spf_forecasts_10yr = load_spf_individual_10yr()
        spf_forecasts_10yr = spf_forecasts_10yr[
            (spf_forecasts_10yr["date"] >= TRAINING_SAMPLE_START) &
            (spf_forecasts_10yr["date"] <= TRAINING_SAMPLE_END)
        ]
        print(f"  Loaded {len(spf_forecasts_10yr)} SPF 10-year observations")

        spf_level_10yr = compute_spf_10yr_level_disagreement(spf_forecasts_10yr, verbose=verbose)
        results["spf_level_10yr"] = spf_level_10yr
    except FileNotFoundError as e:
        print(f"  Warning (10yr): {e}")
        spf_forecasts_10yr = None
        spf_level_10yr = None

    # -------------------------------------------------------------------------
    # Michigan Level Disagreement
    # -------------------------------------------------------------------------
    if verbose:
        print("\n[2/7] Loading Michigan microdata...")
    try:
        michigan_df = load_michigan_individual()
        michigan_df = michigan_df[
            (michigan_df["date"] >= TRAINING_SAMPLE_START) &
            (michigan_df["date"] <= TRAINING_SAMPLE_END)
        ]
        print(f"  Loaded {len(michigan_df)} Michigan observations")

        michigan_level = compute_michigan_level_disagreement(michigan_df, verbose=verbose)
        results["michigan_level"] = michigan_level
    except FileNotFoundError as e:
        print(f"  Warning: {e}")
        michigan_df = None
        michigan_level = None

    # -------------------------------------------------------------------------
    # Error Disagreement
    # -------------------------------------------------------------------------
    if verbose:
        print("\n[3/7] Loading realized inflation...")
    realized = load_realized_inflation()

    if spf_forecasts is not None:
        spf_error = compute_spf_error_disagreement(spf_forecasts, realized, verbose=verbose)
        results["spf_error"] = spf_error

    if spf_forecasts_10yr is not None:
        spf_error_10yr = compute_spf_10yr_error_disagreement(spf_forecasts_10yr, realized, verbose=verbose)
        results["spf_error_10yr"] = spf_error_10yr

    if michigan_df is not None:
        michigan_error = compute_michigan_error_disagreement(michigan_df, realized, verbose=verbose)
        results["michigan_error"] = michigan_error

    # -------------------------------------------------------------------------
    # Gap Disagreement
    # -------------------------------------------------------------------------
    # Load benchmarks if not provided (with all horizons for correct matching)
    if benchmarks is None:
        if verbose:
            print("\n[4/7] Loading benchmarks for gap disagreement...")
        benchmarks = load_benchmarks_with_horizons(verbose=verbose)

    if benchmarks:
        if verbose:
            print("\n[4/7] Computing gap disagreement...")

        for name, benchmark_df in benchmarks.items():
            # SPF gap (1-year)
            if spf_forecasts is not None:
                spf_gap = compute_spf_gap_disagreement(spf_forecasts, benchmark_df, name, verbose=verbose)
                results[f"spf_gap_{name}"] = spf_gap

            # SPF gap (10-year)
            if spf_forecasts_10yr is not None:
                spf_gap_10yr = compute_spf_10yr_gap_disagreement(spf_forecasts_10yr, benchmark_df, name, verbose=verbose)
                results[f"spf_gap_{name}_10yr"] = spf_gap_10yr

            # Michigan gap (1-year and 5-year)
            if michigan_df is not None:
                for horizon in ["1yr", "5yr"]:
                    mich_gap = compute_michigan_gap_disagreement(
                        benchmark_df, name, horizon, michigan_df, verbose=verbose
                    )
                    results[f"michigan_gap_{name}_{horizon}"] = mich_gap

    # -------------------------------------------------------------------------
    # Save Results
    # -------------------------------------------------------------------------
    if verbose:
        print("\n[5/7] Saving results...")

    # Save SPF disagreement (1-year)
    if spf_level is not None:
        spf_all = spf_level.copy()
        if "spf_error" in results:
            spf_all = spf_all.merge(results["spf_error"], on="date", how="outer")
        path = output_dir / "spf_disagreement.csv"
        spf_all.to_csv(path, index=False)
        if verbose:
            print(f"  Saved: {path}")

    # Save SPF 10-year disagreement
    if spf_level_10yr is not None:
        spf_10yr_all = spf_level_10yr.copy()
        if "spf_error_10yr" in results:
            spf_10yr_all = spf_10yr_all.merge(results["spf_error_10yr"], on="date", how="outer")
        path = output_dir / "spf_10yr_disagreement.csv"
        spf_10yr_all.to_csv(path, index=False)
        if verbose:
            print(f"  Saved: {path}")

    # Save Michigan disagreement
    if michigan_level is not None:
        michigan_all = michigan_level.copy()
        if "michigan_error" in results:
            michigan_all = michigan_all.merge(results["michigan_error"], on="date", how="outer")
        path = output_dir / "michigan_disagreement.csv"
        michigan_all.to_csv(path, index=False)
        if verbose:
            print(f"  Saved: {path}")

    # Save gap disagreement separately
    for key, df in results.items():
        if "gap" in key:
            path = output_dir / f"{key}_disagreement.csv"
            df.to_csv(path, index=False)
            if verbose:
                print(f"  Saved: {path}")

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    if verbose:
        print("\n[6/7] Summary")
        print("=" * 60)
        print("\nSPF (Professional):")
        if spf_level is not None:
            print(f"  1-Year Level IQR: {spf_level['spf_1yr_iqr'].mean():.2f}%")
        if "spf_error" in results:
            print(f"  1-Year Error IQR: {results['spf_error']['spf_error_1yr_iqr'].mean():.2f}%")
        if spf_level_10yr is not None:
            print(f"  10-Year Level IQR: {spf_level_10yr['spf_10yr_iqr'].mean():.2f}%")
        if "spf_error_10yr" in results:
            print(f"  10-Year Error IQR: {results['spf_error_10yr']['spf_error_10yr_iqr'].mean():.2f}%")

        print("\nMichigan (Household):")
        if michigan_level is not None:
            print(f"  1-Year Level IQR: {michigan_level['michigan_1yr_iqr'].mean():.2f}%")
            print(f"  5-Year Level IQR: {michigan_level['michigan_5yr_iqr'].mean():.2f}%")

        print("\nHousehold vs Professional (1-year):")
        if spf_level is not None and michigan_level is not None:
            ratio = michigan_level['michigan_1yr_iqr'].mean() / spf_level['spf_1yr_iqr'].mean()
            print(f"  IQR Ratio (Michigan/SPF): {ratio:.1f}x")

        print("\n" + "=" * 60)
        print("COMPUTATION COMPLETE")
        print("=" * 60)

    return results


if __name__ == "__main__":
    compute_all_disagreement()
