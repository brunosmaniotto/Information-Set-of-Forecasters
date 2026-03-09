"""Compute survey forecast errors.

Error = Expectation at t - Realized inflation

For short-horizon (1yr):
  - Realized = YoY CPI at t + 4 quarters

For long-horizon (5yr, 10yr):
  - Realized = Average annual inflation over horizon

Output: Input/Data/processed/survey_errors.csv
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import DATA_RAW, DATA_PROCESSED


def load_survey_levels(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load survey expectation levels.

    Args:
        data_dir: Path to processed data directory.

    Returns:
        DataFrame with survey levels.
    """
    if data_dir is None:
        data_dir = DATA_PROCESSED

    path = data_dir / "survey_levels.csv"
    if not path.exists():
        raise FileNotFoundError(f"Survey levels not found: {path}")

    df = pd.read_csv(path, parse_dates=["date"])
    print(f"  Survey levels: {df.shape}")
    return df


def load_realized_inflation(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load realized CPI inflation from actuals data.

    Args:
        data_dir: Path to actuals data directory.

    Returns:
        DataFrame with date, cpi_headline (level), and cpi_headline_yoy columns.
    """
    if data_dir is None:
        data_dir = DATA_RAW / "actuals"

    path = data_dir / "realized_inflation.csv"
    if not path.exists():
        raise FileNotFoundError(f"Inflation data not found: {path}")

    df = pd.read_csv(path, parse_dates=["date"])

    # Get CPI headline level for computing long-horizon averages
    if "cpi_headline" not in df.columns:
        raise ValueError("cpi_headline column not found in inflation data")

    # Compute YoY inflation for short-horizon errors
    df["cpi_headline_yoy"] = df["cpi_headline"].pct_change(12) * 100

    df = df[["date", "cpi_headline", "cpi_headline_yoy"]]

    # Convert to quarterly (last value of quarter)
    df = df.set_index("date")
    df = df.resample("QE").last()
    df = df.reset_index()

    print(f"  Realized inflation: {df.shape}")
    return df


def compute_short_horizon_errors(
    levels: pd.DataFrame,
    realized: pd.DataFrame,
) -> pd.DataFrame:
    """Compute errors for 1-year expectations.

    Error = Expectation at t - Realized YoY CPI at t + 4 quarters

    Args:
        levels: Survey expectation levels.
        realized: Realized inflation data.

    Returns:
        DataFrame with error columns.
    """
    print("\nComputing short-horizon errors...")

    # Create realized at t+4 (shifted back 4 quarters = 12 months in index)
    # This means for expectation at t, we compare to realized YoY at t+4Q
    realized_t4 = realized[["date", "cpi_headline_yoy"]].copy()
    realized_t4["date"] = realized_t4["date"] - pd.DateOffset(months=12)
    realized_t4 = realized_t4.rename(columns={"cpi_headline_yoy": "realized_1yr"})

    # Merge with levels
    cols = ["date"]
    if "michigan_1yr" in levels.columns:
        cols.append("michigan_1yr")
    if "spf_1yr" in levels.columns:
        cols.append("spf_1yr")

    df = levels[cols].copy()
    df = df.merge(realized_t4, on="date", how="left")

    # Compute errors
    if "michigan_1yr" in df.columns:
        df["michigan_1yr_error"] = df["michigan_1yr"] - df["realized_1yr"]
        n_mich = df["michigan_1yr_error"].notna().sum()
        print(f"  michigan_1yr_error: {n_mich} obs")

    if "spf_1yr" in df.columns:
        df["spf_1yr_error"] = df["spf_1yr"] - df["realized_1yr"]
        n_spf = df["spf_1yr_error"].notna().sum()
        print(f"  spf_1yr_error: {n_spf} obs")

    # Return only date and error columns
    error_cols = [c for c in df.columns if c.endswith("_error")]
    return df[["date", "realized_1yr"] + error_cols]


def compute_long_horizon_errors(
    levels: pd.DataFrame,
    realized: pd.DataFrame,
) -> pd.DataFrame:
    """Compute errors for 5yr and 10yr expectations.

    Error = Expectation at t - Average annual inflation from t to t+horizon

    Average annual inflation = (CPI_{t+horizon} / CPI_t)^(1/years) - 1

    Args:
        levels: Survey expectation levels.
        realized: Realized inflation data.

    Returns:
        DataFrame with long-horizon error columns.
    """
    print("\nComputing long-horizon errors...")

    # Get CPI levels with date index
    cpi = realized[["date", "cpi_headline"]].copy()
    cpi = cpi.set_index("date").sort_index()

    results = levels[["date"]].copy()

    # 5-year realized inflation
    if "michigan_5yr" in levels.columns:
        realized_5yr = []
        for dt in levels["date"]:
            future_dt = dt + pd.DateOffset(years=5)
            if dt in cpi.index and future_dt in cpi.index:
                cpi_t = cpi.loc[dt, "cpi_headline"]
                cpi_future = cpi.loc[future_dt, "cpi_headline"]
                if pd.notna(cpi_t) and pd.notna(cpi_future) and cpi_t > 0:
                    avg_annual = ((cpi_future / cpi_t) ** (1 / 5) - 1) * 100
                    realized_5yr.append(avg_annual)
                else:
                    realized_5yr.append(np.nan)
            else:
                realized_5yr.append(np.nan)
        results["realized_5yr"] = realized_5yr

    # 10-year realized inflation
    if "spf_10yr" in levels.columns:
        realized_10yr = []
        for dt in levels["date"]:
            future_dt = dt + pd.DateOffset(years=10)
            if dt in cpi.index and future_dt in cpi.index:
                cpi_t = cpi.loc[dt, "cpi_headline"]
                cpi_future = cpi.loc[future_dt, "cpi_headline"]
                if pd.notna(cpi_t) and pd.notna(cpi_future) and cpi_t > 0:
                    avg_annual = ((cpi_future / cpi_t) ** (1 / 10) - 1) * 100
                    realized_10yr.append(avg_annual)
                else:
                    realized_10yr.append(np.nan)
            else:
                realized_10yr.append(np.nan)
        results["realized_10yr"] = realized_10yr

    # Merge expectations and compute errors
    cols = ["date"]
    if "michigan_5yr" in levels.columns:
        cols.append("michigan_5yr")
    if "spf_10yr" in levels.columns:
        cols.append("spf_10yr")

    df = levels[cols].merge(results, on="date")

    if "michigan_5yr" in df.columns and "realized_5yr" in df.columns:
        df["michigan_5yr_error"] = df["michigan_5yr"] - df["realized_5yr"]
        n_mich = df["michigan_5yr_error"].notna().sum()
        print(f"  michigan_5yr_error: {n_mich} obs")

    if "spf_10yr" in df.columns and "realized_10yr" in df.columns:
        df["spf_10yr_error"] = df["spf_10yr"] - df["realized_10yr"]
        n_spf = df["spf_10yr_error"].notna().sum()
        print(f"  spf_10yr_error: {n_spf} obs")

    # Return only date, realized, and error columns
    out_cols = ["date"]
    if "realized_5yr" in df.columns:
        out_cols.append("realized_5yr")
    if "realized_10yr" in df.columns:
        out_cols.append("realized_10yr")
    out_cols += [c for c in df.columns if c.endswith("_error")]

    return df[out_cols]


def compute_all_errors(
    data_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute all survey forecast errors and save.

    Args:
        data_dir: Path to data directory.
        output_dir: Path to save processed errors.
        verbose: Whether to print progress.

    Returns:
        DataFrame with all survey errors.
    """
    if output_dir is None:
        output_dir = DATA_PROCESSED

    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("COMPUTING SURVEY ERRORS")
        print("=" * 60)

    # Load data
    if verbose:
        print("\nLoading data...")
    levels = load_survey_levels()
    realized = load_realized_inflation()

    # Compute errors
    short_errors = compute_short_horizon_errors(levels, realized)
    long_errors = compute_long_horizon_errors(levels, realized)

    # Merge all errors
    errors = short_errors.merge(long_errors, on="date", how="outer")
    errors = errors.sort_values("date").reset_index(drop=True)

    # Save
    path = output_dir / "survey_errors.csv"
    errors.to_csv(path, index=False)

    if verbose:
        print(f"\nSaved: {path}")
        print(f"Shape: {errors.shape}")
        print(f"Columns: {errors.columns.tolist()}")
        print(f"Date range: {errors['date'].min()} to {errors['date'].max()}")

        # Summary statistics
        print("\nError summary (mean, std):")
        for col in errors.columns:
            if "_error" in col:
                mean = errors[col].mean()
                std = errors[col].std()
                n = errors[col].notna().sum()
                print(f"  {col}: mean={mean:.2f}, std={std:.2f}, n={n}")

        print("\n" + "=" * 60)
        print("COMPUTATION COMPLETE")
        print("=" * 60)

    return errors


if __name__ == "__main__":
    compute_all_errors()
