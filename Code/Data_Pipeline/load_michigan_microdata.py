"""Load and process Michigan Survey of Consumers microdata.

Provides functions to load individual-level inflation expectations data
for computing disagreement measures in Section 5.

Key functions:
- load_michigan_individual(): Raw individual responses
- compute_michigan_quarterly_stats(): Quarterly IQR, STD, median
"""

from pathlib import Path
from typing import Optional, Literal

import numpy as np
import pandas as pd

from .config import DATA_RAW, SAMPLE_START


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted median.

    Args:
        values: Array of values
        weights: Array of weights (same length as values)

    Returns:
        Weighted median value
    """
    # Remove NaN
    mask = ~(np.isnan(values) | np.isnan(weights))
    values = values[mask]
    weights = weights[mask]

    if len(values) == 0:
        return np.nan

    # Sort by values
    sorted_indices = np.argsort(values)
    sorted_values = values[sorted_indices]
    sorted_weights = weights[sorted_indices]

    # Cumulative weight
    cumsum = np.cumsum(sorted_weights)
    cutoff = cumsum[-1] / 2.0

    # Find median
    idx = np.searchsorted(cumsum, cutoff)
    return sorted_values[min(idx, len(sorted_values) - 1)]


def load_michigan_individual(
    data_dir: Optional[Path] = None,
    clean: bool = True,
) -> pd.DataFrame:
    """Load Michigan Survey individual-level data.

    Args:
        data_dir: Path to michigan data directory (default: DATA_RAW/michigan)
        clean: If True, convert missing codes to NaN

    Returns:
        DataFrame with columns:
        - date: Survey date
        - month: Survey month (1-12)
        - quarter: Quarter period
        - caseid: Respondent ID
        - weight: Household weight
        - inflation_1yr: 1-year inflation expectation (PX1)
        - inflation_5yr: 5-year inflation expectation (PX5)
        - is_end_of_quarter: True for Mar, Jun, Sep, Dec
    """
    if data_dir is None:
        data_dir = DATA_RAW / "surveys" / "michigan"

    path = data_dir / "michigan_individual.csv"
    if not path.exists():
        raise FileNotFoundError(f"Michigan microdata not found: {path}")

    df = pd.read_csv(path, low_memory=False)

    # Parse date
    df["year"] = df["YYYYMM"] // 100
    df["month"] = df["YYYYMM"] % 100
    df["date"] = pd.to_datetime(
        df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2) + "-01"
    )
    df["quarter"] = df["date"].dt.to_period("Q")

    # End-of-quarter flag (Mar, Jun, Sep, Dec)
    df["is_end_of_quarter"] = df["month"].isin([3, 6, 9, 12])

    # Convert to numeric and clean missing codes
    df["PX1"] = pd.to_numeric(df["PX1"], errors="coerce")
    df["PX5"] = pd.to_numeric(df["PX5"], errors="coerce")

    if clean:
        # Missing codes: -97 (DK how much down), 96+ (DK/NA)
        df.loc[df["PX1"] == -97, "PX1"] = np.nan
        df.loc[df["PX1"] >= 96, "PX1"] = np.nan
        df.loc[df["PX5"] == -97, "PX5"] = np.nan
        df.loc[df["PX5"] >= 96, "PX5"] = np.nan

    # Rename columns
    df = df.rename(columns={
        "CASEID": "caseid",
        "WT": "weight",
        "PX1": "inflation_1yr",
        "PX5": "inflation_5yr",
    })

    # Select columns
    cols = ["date", "month", "quarter", "caseid", "weight",
            "inflation_1yr", "inflation_5yr", "is_end_of_quarter"]
    df = df[cols].copy()

    # Filter to sample period
    df = df[df["date"] >= SAMPLE_START]

    return df


def compute_michigan_quarterly_stats(
    df: Optional[pd.DataFrame] = None,
    use_end_of_quarter_only: bool = True,
    use_weights: bool = True,
    min_respondents: int = 30,
) -> pd.DataFrame:
    """Compute quarterly statistics from Michigan microdata.

    Args:
        df: Individual data (if None, loads from file)
        use_end_of_quarter_only: Only use Mar, Jun, Sep, Dec responses
        use_weights: Use household weights for median
        min_respondents: Minimum respondents per quarter

    Returns:
        DataFrame with quarterly statistics:
        - date: Quarter end date
        - michigan_1yr_iqr, michigan_1yr_std, michigan_1yr_median, etc.
        - michigan_5yr_iqr, michigan_5yr_std, michigan_5yr_median, etc.
    """
    if df is None:
        df = load_michigan_individual()

    if use_end_of_quarter_only:
        df = df[df["is_end_of_quarter"]].copy()

    results = []

    for quarter, group in df.groupby("quarter"):
        # 1-year expectations
        px1 = group["inflation_1yr"].dropna()
        weights_1yr = group.loc[group["inflation_1yr"].notna(), "weight"].values

        # 5-year expectations
        px5 = group["inflation_5yr"].dropna()
        weights_5yr = group.loc[group["inflation_5yr"].notna(), "weight"].values

        result = {
            "quarter": quarter,
            "date": quarter.to_timestamp() + pd.offsets.QuarterEnd(0),
        }

        # 1-year stats
        if len(px1) >= min_respondents:
            vals = px1.values
            result["michigan_1yr_n"] = len(vals)
            result["michigan_1yr_mean"] = vals.mean()
            result["michigan_1yr_std"] = vals.std()
            result["michigan_1yr_p25"] = np.percentile(vals, 25)
            result["michigan_1yr_p75"] = np.percentile(vals, 75)
            result["michigan_1yr_iqr"] = result["michigan_1yr_p75"] - result["michigan_1yr_p25"]

            if use_weights and len(weights_1yr) == len(vals):
                result["michigan_1yr_median"] = weighted_median(vals, weights_1yr)
            else:
                result["michigan_1yr_median"] = np.median(vals)
        else:
            result["michigan_1yr_n"] = len(px1)
            for stat in ["mean", "std", "p25", "p75", "iqr", "median"]:
                result[f"michigan_1yr_{stat}"] = np.nan

        # 5-year stats
        if len(px5) >= min_respondents:
            vals = px5.values
            result["michigan_5yr_n"] = len(vals)
            result["michigan_5yr_mean"] = vals.mean()
            result["michigan_5yr_std"] = vals.std()
            result["michigan_5yr_p25"] = np.percentile(vals, 25)
            result["michigan_5yr_p75"] = np.percentile(vals, 75)
            result["michigan_5yr_iqr"] = result["michigan_5yr_p75"] - result["michigan_5yr_p25"]

            if use_weights and len(weights_5yr) == len(vals):
                result["michigan_5yr_median"] = weighted_median(vals, weights_5yr)
            else:
                result["michigan_5yr_median"] = np.median(vals)
        else:
            result["michigan_5yr_n"] = len(px5)
            for stat in ["mean", "std", "p25", "p75", "iqr", "median"]:
                result[f"michigan_5yr_{stat}"] = np.nan

        results.append(result)

    stats = pd.DataFrame(results)
    stats = stats.sort_values("date").reset_index(drop=True)

    return stats


def compute_michigan_disagreement(
    horizon: Literal["1yr", "5yr"] = "1yr",
    df: Optional[pd.DataFrame] = None,
    use_end_of_quarter_only: bool = True,
    min_respondents: int = 30,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute Michigan disagreement measures for a specific horizon.

    Returns IQR and STD of individual expectations per quarter.

    Args:
        horizon: "1yr" or "5yr"
        df: Individual data (if None, loads from file)
        use_end_of_quarter_only: Only use Mar, Jun, Sep, Dec responses
        min_respondents: Minimum respondents per quarter
        verbose: Print progress

    Returns:
        DataFrame with date, iqr, std columns
    """
    if verbose:
        print(f"\nComputing Michigan {horizon} disagreement...")

    if df is None:
        df = load_michigan_individual()

    if use_end_of_quarter_only:
        df = df[df["is_end_of_quarter"]].copy()
        if verbose:
            print(f"  Using end-of-quarter months only: {len(df)} obs")

    col = f"inflation_{horizon}"
    prefix = f"michigan_{horizon}"

    results = []
    for quarter, group in df.groupby("quarter"):
        vals = group[col].dropna().values

        if len(vals) >= min_respondents:
            iqr = np.percentile(vals, 75) - np.percentile(vals, 25)
            std = vals.std()
        else:
            iqr = np.nan
            std = np.nan

        results.append({
            "date": quarter.to_timestamp() + pd.offsets.QuarterEnd(0),
            f"{prefix}_iqr": iqr,
            f"{prefix}_std": std,
            f"{prefix}_n": len(vals),
        })

    disagreement = pd.DataFrame(results)

    if verbose:
        valid = disagreement[f"{prefix}_iqr"].notna().sum()
        print(f"  Valid quarters: {valid}")
        print(f"  Mean IQR: {disagreement[f'{prefix}_iqr'].mean():.2f}%")
        print(f"  Mean STD: {disagreement[f'{prefix}_std'].mean():.2f}%")

    return disagreement


if __name__ == "__main__":
    # Test loading
    print("=" * 60)
    print("MICHIGAN MICRODATA LOADING TEST")
    print("=" * 60)

    df = load_michigan_individual()
    print(f"\nIndividual data: {len(df)} obs")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Quarters: {df['quarter'].nunique()}")

    print("\n" + "=" * 60)
    print("QUARTERLY STATS")
    print("=" * 60)

    stats = compute_michigan_quarterly_stats(df)
    print(f"\nQuarters: {len(stats)}")
    print(f"\n1-Year IQR: mean={stats['michigan_1yr_iqr'].mean():.2f}%")
    print(f"5-Year IQR: mean={stats['michigan_5yr_iqr'].mean():.2f}%")

    print("\n" + "=" * 60)
    print("DISAGREEMENT MEASURES")
    print("=" * 60)

    disagree_1yr = compute_michigan_disagreement("1yr", df)
    disagree_5yr = compute_michigan_disagreement("5yr", df)
