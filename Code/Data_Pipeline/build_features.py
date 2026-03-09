"""Build feature matrix from raw data.

Uses vintage data for each survey date to avoid look-ahead bias.
For each survey date, loads the data snapshot available at that time.

Applies transformations (YoY%, QoQ%, etc.), creates lags, and computes
derived features and rolling transforms.

Data Sources:
    Features are constructed using ALFRED real-time vintages where available
    (27 series), with FRED final revised data as fallback for series without
    vintage history (16 series). Given minimal revisions to inflation data,
    look-ahead bias from using FRED fallback is negligible.

Output: Input/Data/processed/features.csv (~235 features)
"""

from datetime import timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import (
    DATA_RAW,
    DATA_PROCESSED,
    ROLLING_TRANSFORM_SERIES,
    QUARTERLY_SERIES,
    SAMPLE_START,
)


# =============================================================================
# Transformation Functions
# =============================================================================

def apply_yoy_pct(df: pd.DataFrame, col: str, quarterly: bool = False) -> pd.Series:
    """Compute year-over-year percent change.

    Args:
        df: DataFrame with the column
        col: Column name
        quarterly: If True, data is quarterly (sparse in monthly index).
                   Computes on non-NaN subset then merges back.
    """
    if quarterly:
        # Quarterly data is sparse in monthly-frequency DataFrame
        # Extract non-NaN values, compute YoY (4 periods), merge back
        series = df[col].copy()
        valid_mask = series.notna()
        if valid_mask.sum() < 5:  # Need at least 5 values for YoY
            return pd.Series(index=df.index, dtype=float)

        valid_series = series[valid_mask].reset_index(drop=True)
        yoy = valid_series.pct_change(4, fill_method=None) * 100

        # Map back to original index
        result = pd.Series(index=df.index, dtype=float)
        result.loc[valid_mask] = yoy.values
        return result
    else:
        return df[col].pct_change(12, fill_method=None) * 100


def apply_qoq_pct(df: pd.DataFrame, col: str, quarterly: bool = False) -> pd.Series:
    """Compute quarter-over-quarter percent change.

    Args:
        df: DataFrame with the column
        col: Column name
        quarterly: If True, data is quarterly (sparse in monthly index).
    """
    if quarterly:
        series = df[col].copy()
        valid_mask = series.notna()
        if valid_mask.sum() < 2:
            return pd.Series(index=df.index, dtype=float)

        valid_series = series[valid_mask].reset_index(drop=True)
        qoq = valid_series.pct_change(1, fill_method=None) * 100

        result = pd.Series(index=df.index, dtype=float)
        result.loc[valid_mask] = qoq.values
        return result
    else:
        return df[col].pct_change(3, fill_method=None) * 100


def apply_qoq_diff(df: pd.DataFrame, col: str, quarterly: bool = False) -> pd.Series:
    """Compute quarter-over-quarter difference.

    Args:
        df: DataFrame with the column
        col: Column name
        quarterly: If True, data is quarterly (sparse in monthly index).
    """
    if quarterly:
        series = df[col].copy()
        valid_mask = series.notna()
        if valid_mask.sum() < 2:
            return pd.Series(index=df.index, dtype=float)

        valid_series = series[valid_mask].reset_index(drop=True)
        diff = valid_series.diff(1)

        result = pd.Series(index=df.index, dtype=float)
        result.loc[valid_mask] = diff.values
        return result
    else:
        return df[col].diff(3)


def apply_mom_change(df: pd.DataFrame, col: str) -> pd.Series:
    """Compute month-over-month change."""
    return df[col].diff(1)


def is_quarterly_series(col: str) -> bool:
    """Check if a column is a quarterly series."""
    return col in QUARTERLY_SERIES


def create_lag(series: pd.Series, lag: int) -> pd.Series:
    """Create lagged version of series (lag in quarters)."""
    return series.shift(lag * 3)


def compute_rolling_zscore(series: pd.Series, window: int = 60) -> pd.Series:
    """Compute rolling z-score."""
    rolling_mean = series.rolling(window=window, min_periods=window // 2).mean()
    rolling_std = series.rolling(window=window, min_periods=window // 2).std()
    return (series - rolling_mean) / rolling_std


def compute_rolling_ma(series: pd.Series, window: int = 12) -> pd.Series:
    """Compute rolling moving average."""
    return series.rolling(window=window, min_periods=window // 2).mean()


def compute_rolling_volatility(series: pd.Series, window: int = 12) -> pd.Series:
    """Compute rolling volatility (standard deviation)."""
    return series.rolling(window=window, min_periods=window // 2).std()


# =============================================================================
# Feature Building Functions
# =============================================================================

def build_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build base features with transformations."""
    features = pd.DataFrame({"date": df["date"]})

    # Inflation - YoY percent change
    inflation_cols = [
        "cpi_headline", "cpi_core", "cpi_food", "cpi_energy", "cpi_gasoline",
        "cpi_shelter", "cpi_vehicles", "cpi_medical", "pce_headline", "pce_core",
        "ppi_commodities",
    ]
    for col in inflation_cols:
        if col in df.columns:
            features[f"{col}_yoy"] = apply_yoy_pct(df, col)

    # Oil and gas - level and changes
    if "oil_wti" in df.columns:
        features["oil_wti"] = df["oil_wti"]
        features["oil_wti_qoq"] = apply_qoq_pct(df, "oil_wti")
        features["oil_wti_yoy"] = apply_yoy_pct(df, "oil_wti")

    if "gas_price" in df.columns:
        features["gas_price_qoq"] = apply_qoq_pct(df, "gas_price")
        features["gas_price_yoy"] = apply_yoy_pct(df, "gas_price")

    # Labor - levels and some transforms
    level_cols = ["unrate", "u6", "nairu", "initial_claims", "capacity_utilization"]
    for col in level_cols:
        if col in df.columns:
            features[col] = df[col]

    # Labor YoY - note: eci, productivity, unit_labor_costs are quarterly
    yoy_cols = ["eci", "avg_hourly_earnings", "productivity", "unit_labor_costs"]
    for col in yoy_cols:
        if col in df.columns:
            quarterly = is_quarterly_series(col)
            features[f"{col}_yoy"] = apply_yoy_pct(df, col, quarterly=quarterly)

    if "nonfarm_payrolls" in df.columns:
        features["nonfarm_payrolls_mom"] = apply_mom_change(df, "nonfarm_payrolls")

    # Activity - YoY for growth series, levels for others
    # Note: real_gdp, potential_gdp are quarterly
    growth_cols = ["real_gdp", "potential_gdp", "industrial_production", "retail_sales",
                   "real_pce", "durable_goods", "personal_income"]
    for col in growth_cols:
        if col in df.columns:
            quarterly = is_quarterly_series(col)
            features[f"{col}_yoy"] = apply_yoy_pct(df, col, quarterly=quarterly)

    if "capacity_utilization" in df.columns:
        features["capacity_utilization"] = df["capacity_utilization"]

    if "lei" in df.columns:
        features["lei"] = df["lei"]

    # Financial - mostly levels
    financial_level_cols = [
        "fed_funds", "treasury_2y", "treasury_10y", "baa_yield", "hy_spread", "vix",
    ]
    for col in financial_level_cols:
        if col in df.columns:
            features[col] = df[col]

    if "fed_funds" in df.columns:
        features["fed_funds_qoq"] = apply_qoq_diff(df, "fed_funds")

    yoy_financial = ["sp500", "dollar_index", "m2"]
    for col in yoy_financial:
        if col in df.columns:
            features[f"{col}_yoy"] = apply_yoy_pct(df, col)

    # Sentiment - levels
    for col in ["consumer_sentiment", "policy_uncertainty"]:
        if col in df.columns:
            features[col] = df[col]

    # Housing - note: fhfa is quarterly
    for col in ["case_shiller", "fhfa"]:
        if col in df.columns:
            quarterly = is_quarterly_series(col)
            features[f"{col}_yoy"] = apply_yoy_pct(df, col, quarterly=quarterly)

    for col in ["housing_starts", "mortgage_rate"]:
        if col in df.columns:
            features[col] = df[col]

    # External
    if "import_prices" in df.columns:
        features["import_prices_yoy"] = apply_yoy_pct(df, "import_prices")
    if "trade_balance" in df.columns:
        features["trade_balance"] = df["trade_balance"]

    return features


def build_derived_features(df: pd.DataFrame, survey_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Build derived features (spreads, gaps, etc.).

    Args:
        df: DataFrame with base features
        survey_data: Optional DataFrame with survey expectations for CPI surprise calculation
    """
    features = df.copy()

    # Yield curves
    if "treasury_10y" in features.columns and "treasury_2y" in features.columns:
        features["yield_curve_10y_2y"] = features["treasury_10y"] - features["treasury_2y"]

    if "treasury_10y" in features.columns and "fed_funds" in features.columns:
        features["yield_curve_10y_ff"] = features["treasury_10y"] - features["fed_funds"]

    # Real rates
    if "fed_funds" in features.columns and "cpi_core_yoy" in features.columns:
        features["real_fed_funds"] = features["fed_funds"] - features["cpi_core_yoy"]

    if "treasury_10y" in features.columns and "cpi_core_yoy" in features.columns:
        features["real_10y"] = features["treasury_10y"] - features["cpi_core_yoy"]

    # PCE vs target
    if "pce_core_yoy" in features.columns:
        features["pce_vs_target"] = features["pce_core_yoy"] - 2.0

    # CPI headline-core spread
    if "cpi_headline_yoy" in features.columns and "cpi_core_yoy" in features.columns:
        features["cpi_headline_core_spread"] = (
            features["cpi_headline_yoy"] - features["cpi_core_yoy"]
        )

    # Unemployment gap
    if "unrate" in features.columns and "nairu" in features.columns:
        features["unemployment_gap"] = features["unrate"] - features["nairu"]

    # Real wage growth
    if "avg_hourly_earnings_yoy" in features.columns and "cpi_headline_yoy" in features.columns:
        features["real_wage_growth"] = (
            features["avg_hourly_earnings_yoy"] - features["cpi_headline_yoy"]
        )

    # Output gap (level-based: how far is actual from potential)
    # Note: This requires the levels, not YoY growth. We approximate using
    # cumulative growth differential, or use levels if available.
    if "real_gdp" in df.columns and "potential_gdp" in df.columns:
        # Traditional output gap: (Y - Y*) / Y* * 100
        features["output_gap"] = (
            (df["real_gdp"] - df["potential_gdp"]) / df["potential_gdp"] * 100
        )
    elif "real_gdp_yoy" in features.columns and "potential_gdp_yoy" in features.columns:
        # Fallback: growth differential (captures momentum, not level)
        features["output_gap_growth"] = features["real_gdp_yoy"] - features["potential_gdp_yoy"]

    # CPI Surprise: Realized inflation - lagged other-survey expectation
    # This captures "news" - how much did inflation differ from expectations?
    # Requires survey_data with michigan_1yr and spf_1yr columns
    if survey_data is not None and "cpi_headline_yoy" in features.columns:
        # Merge survey data on date
        if "date" in features.columns and "date" in survey_data.columns:
            merged = features.merge(
                survey_data[["date", "michigan_1yr", "spf_1yr"]].dropna(how="all"),
                on="date",
                how="left"
            )
            # For Michigan targets: surprise vs SPF expectation (lagged 1Q)
            if "spf_1yr" in merged.columns:
                features["cpi_surprise_vs_spf"] = (
                    merged["cpi_headline_yoy"] - merged["spf_1yr"].shift(3)  # 1Q lag
                )
            # For SPF targets: surprise vs Michigan expectation (lagged 1Q)
            if "michigan_1yr" in merged.columns:
                features["cpi_surprise_vs_michigan"] = (
                    merged["cpi_headline_yoy"] - merged["michigan_1yr"].shift(3)
                )

    return features


def build_lagged_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lagged versions of features with differentiated lag structure.

    Slow-moving macro series get extended lags (1Q, 4Q, 12Q):
    - UNRATE, NAIRU, Productivity, ULC, Real GDP, Potential GDP

    All other series get standard lags (1Q, 4Q).
    """
    features = df.copy()
    feature_cols = [c for c in df.columns if c != "date"]

    # Slow-moving series that get 12Q lags
    slow_series_patterns = [
        "unrate", "nairu", "productivity", "unit_labor_costs",
        "real_gdp", "potential_gdp"
    ]

    def is_slow_series(col: str) -> bool:
        col_lower = col.lower()
        return any(pattern in col_lower for pattern in slow_series_patterns)

    for col in feature_cols:
        # Standard lags for all series
        for lag in [1, 4]:
            lag_name = f"{col}_L{lag}Q"
            features[lag_name] = create_lag(df[col], lag)

        # Extended lag for slow-moving series only
        if is_slow_series(col):
            features[f"{col}_L12Q"] = create_lag(df[col], 12)

    return features


def build_rolling_transforms(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling transforms (z-score, MA, volatility).

    For monthly series: uses 12-month and 60-month windows
    For quarterly series: uses 4-quarter and 20-quarter windows (same economic horizon)

    Window mapping (same economic interpretation):
        Monthly     Quarterly   Horizon
        12M MA      4Q MA       1 year
        60M Z-score 20Q Z-score 5 years
        12M Vol     4Q Vol      1 year

    Note: Quarterly series are sparse in monthly data (only ~4 values per year).
    We compute rolling stats on the non-NaN subset, then merge back.
    """
    features = df.copy()

    for col_base in ROLLING_TRANSFORM_SERIES:
        matches = [c for c in df.columns if c.startswith(col_base) and c != "date"]
        if not matches:
            continue
        col = matches[0]

        # Use quarterly windows for quarterly series, monthly windows otherwise
        is_quarterly = col_base in QUARTERLY_SERIES

        if is_quarterly:
            # Quarterly series: compute on non-NaN subset only
            # This handles sparse quarterly data in monthly-frequency DataFrames
            series = df[col].copy()
            valid_mask = series.notna()

            if valid_mask.sum() > 0:
                # Extract non-NaN values, compute rolling stats, then reindex
                valid_series = series[valid_mask].reset_index(drop=True)

                zscore = compute_rolling_zscore(valid_series, window=20)
                ma = compute_rolling_ma(valid_series, window=4)
                vol = compute_rolling_volatility(valid_series, window=4)

                # Map back to original index
                valid_indices = series[valid_mask].index
                features.loc[valid_indices, f"{col_base}_zscore_20q"] = zscore.values
                features.loc[valid_indices, f"{col_base}_ma_4q"] = ma.values
                features.loc[valid_indices, f"{col_base}_vol_4q"] = vol.values
        else:
            # Monthly series: 12M = 1 year, 60M = 5 years
            features[f"{col_base}_zscore_60m"] = compute_rolling_zscore(df[col], window=60)
            features[f"{col_base}_ma_12m"] = compute_rolling_ma(df[col], window=12)
            features[f"{col_base}_vol_12m"] = compute_rolling_volatility(df[col], window=12)

    return features


def convert_to_quarterly(df: pd.DataFrame) -> pd.DataFrame:
    """Convert monthly data to quarterly (last value of quarter)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    df = df.resample("QE").last()
    return df.reset_index()


# =============================================================================
# Data Loading Functions
# =============================================================================

def load_vintage_data(vintage_date: str, vintage_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load vintage data for a specific date.

    Args:
        vintage_date: Date string (YYYYMMDD format)
        vintage_dir: Directory containing vintage files

    Returns:
        DataFrame with vintage data, or empty DataFrame if not found.
    """
    if vintage_dir is None:
        vintage_dir = DATA_RAW / "vintages"

    filename = f"vintage_{vintage_date}.csv"
    path = vintage_dir / filename

    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    else:
        return pd.DataFrame()


# =============================================================================
# Main Building Functions
# =============================================================================

def build_features_from_df(
    raw: pd.DataFrame,
    survey_data: Optional[pd.DataFrame] = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """Build features from a raw data DataFrame.

    This is the core feature-building logic, extracted so it can be used
    both for current data and vintage data.

    Args:
        raw: Raw data DataFrame with date column and series columns
        survey_data: Optional survey expectations for CPI surprise calculation
        verbose: Print progress

    Returns:
        Feature matrix (monthly frequency)
    """
    if verbose:
        print(f"  Raw data: {raw.shape}")

    # Build base features
    features = build_base_features(raw)
    if verbose:
        print(f"  Base features: {features.shape[1] - 1} columns")

    # Build derived features (including CPI surprise if survey_data provided)
    features = build_derived_features(features, survey_data=survey_data)
    if verbose:
        print(f"  With derived: {features.shape[1] - 1} columns")

    # Build lagged features (differentiated lags for slow vs fast series)
    features = build_lagged_features(features)
    if verbose:
        print(f"  With lags: {features.shape[1] - 1} columns")

    # Build rolling transforms
    features = build_rolling_transforms(features)
    if verbose:
        print(f"  With rolling: {features.shape[1] - 1} columns")

    return features


def build_all_features_vintage(
    vintage_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Build complete feature matrix using vintage data for each survey date.

    This is the VINTAGE MODE - uses real-time data, accurate but slower.

    For each survey date:
    1. Load the vintage snapshot (data as known at that time)
    2. Build features using only that vintage's data
    3. Extract the most recent quarter's features

    Args:
        vintage_dir: Path to ALFRED vintage files.
        output_dir: Path to save processed features.
        verbose: Whether to print progress.

    Returns:
        Complete feature matrix with real-time features.
    """
    from .download_alfred import get_survey_dates, check_vintage_availability

    if vintage_dir is None:
        vintage_dir = DATA_RAW / "vintages"
    if output_dir is None:
        output_dir = DATA_PROCESSED

    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("BUILDING FEATURES (VINTAGE MODE)")
        print("=" * 60)
        print("\nUsing real-time ALFRED data for each survey date.")

    # Check vintage availability
    availability = check_vintage_availability(vintage_dir)
    n_available = len(availability["available"])
    n_missing = len(availability["missing"])

    if verbose:
        print(f"\nVintage files: {n_available} available, {n_missing} missing")

    if n_available == 0:
        raise FileNotFoundError(
            f"No vintage files found in {vintage_dir}. "
            "Run download_all_vintages() first."
        )

    if n_missing > 0 and verbose:
        print(f"Warning: {n_missing} vintages missing. Run download_all_vintages() to fill gaps.")
        print(f"First missing: {availability['missing'][:3]}")

    # Get survey dates
    survey_dates = get_survey_dates()

    if verbose:
        print(f"\nProcessing {len(survey_dates)} survey dates...")

    all_rows = []
    feature_cols = None

    for i, survey_date in enumerate(survey_dates):
        # Vintage date is 1 day before survey
        vintage_date = (survey_date - timedelta(days=1)).strftime("%Y%m%d")

        # Load vintage
        vintage_df = load_vintage_data(vintage_date, vintage_dir)

        if vintage_df.empty:
            if verbose and i < 5:
                print(f"  {survey_date.strftime('%Y-%m-%d')}: No vintage file, skipping")
            continue

        # Build features from this vintage
        features = build_features_from_df(vintage_df, verbose=False)

        # Convert to quarterly
        features_q = convert_to_quarterly(features)

        # Get the quarter BEFORE the survey date (most recent complete quarter)
        # Survey is mid-quarter, so we want the previous quarter's data
        target_quarter = survey_date - pd.DateOffset(months=3)
        target_quarter_end = target_quarter + pd.offsets.QuarterEnd(0)

        # Find the row for this quarter
        mask = features_q["date"] == target_quarter_end
        if mask.sum() == 0:
            # Try to find closest earlier quarter
            earlier = features_q[features_q["date"] < survey_date]
            if len(earlier) > 0:
                row = earlier.iloc[-1:].copy()
            else:
                continue
        else:
            row = features_q[mask].copy()

        # Set the survey date as the row date (this is when features are used)
        row["date"] = survey_date

        # Track feature columns for consistency
        if feature_cols is None:
            feature_cols = row.columns.tolist()

        all_rows.append(row)

        if verbose and (i + 1) % 20 == 0:
            print(f"  Processed {i + 1}/{len(survey_dates)} survey dates")

    if not all_rows:
        raise ValueError("No feature rows could be built from vintage data")

    # Combine all rows
    result = pd.concat(all_rows, ignore_index=True)

    # Convert date to quarter-end for consistency
    result["date"] = pd.to_datetime(result["date"])
    result = result.sort_values("date").reset_index(drop=True)

    # Filter to sample start
    result = result[result["date"] >= SAMPLE_START]

    # Save
    path = output_dir / "features.csv"
    result.to_csv(path, index=False)

    if verbose:
        print(f"\nSaved: {path}")
        print(f"Final shape: {result.shape}")
        print(f"Date range: {result['date'].min()} to {result['date'].max()}")

        missing = result.isna().sum()
        high_missing = missing[missing > len(result) * 0.3]
        if len(high_missing) > 0:
            print(f"\nColumns with >30% missing ({len(high_missing)}):")
            for col, n in high_missing.head(10).items():
                print(f"  {col}: {n} ({100*n/len(result):.1f}%)")

        print("\n" + "=" * 60)
        print("FEATURE BUILD COMPLETE")
        print("=" * 60)

    return result


# Keep build_all_features for backwards compatibility but mark deprecated
def build_all_features(*args, **kwargs):
    """Deprecated: Use build_all_features_vintage instead."""
    import warnings
    warnings.warn(
        "build_all_features() is deprecated. Use build_all_features_vintage() instead.",
        DeprecationWarning,
    )
    return build_all_features_vintage(*args, **kwargs)


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    build_all_features_vintage()
