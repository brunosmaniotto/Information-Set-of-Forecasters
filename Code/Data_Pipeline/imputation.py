"""Feature imputation for missing values.

Strategies:
1. Backcasting - predict historical values from proxy series with longer history
2. Forward fill (for persistent series)
3. Linear interpolation (for smooth series)
4. Mean imputation (last resort)

Backcasting Approach (for paper appendix):
- U6 from UNRATE: R² = 0.97 (U6 starts 1994, UNRATE starts 1948)
- HY Spread from BAA-Treasury spread: R² = 0.86 (HY starts 1996, BAA starts 1919)

Output: Input/Data/processed/features_imputed.csv

NOT REAL TIME. Backcasting regressions, interpolation, backward fill and the
column mean are all computed on the full sample, so features_imputed.csv
contains information from after each row's date. Series that start late are
filled with their later mean for most of the sample (the S&P 500 columns are
filled for about 140 of 177 quarters). The recursive evaluation
(Code/Recursive_Evaluation) does not use this file: it reads features.csv,
carries values forward, and fills what is left from the training rows at each
estimation date.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from .config import DATA_PROCESSED


# =============================================================================
# BACKCASTING FUNCTIONS
# =============================================================================

def backcast_series(
    df: pd.DataFrame,
    target_col: str,
    proxy_cols: List[str],
    min_r2: float = 0.70,
    verbose: bool = False,
) -> Tuple[pd.Series, float, dict]:
    """Backcast missing values in target using proxy series.

    Args:
        df: DataFrame with target and proxy columns
        target_col: Column to backcast
        proxy_cols: Proxy columns with longer history
        min_r2: Minimum R² threshold for backcasting
        verbose: Print diagnostics

    Returns:
        Tuple of (backcasted series, r2_score, model_info dict)
    """
    result = df[target_col].copy()

    # Check which proxies are available
    available_proxies = [c for c in proxy_cols if c in df.columns]
    if not available_proxies:
        return result, 0.0, {"error": "No proxy columns available"}

    # Find overlapping non-NaN observations
    mask_overlap = df[target_col].notna()
    for col in available_proxies:
        mask_overlap &= df[col].notna()

    if mask_overlap.sum() < 20:
        return result, 0.0, {"error": f"Insufficient overlap: {mask_overlap.sum()} < 20"}

    # Fit regression on overlap period
    X_train = df.loc[mask_overlap, available_proxies].values
    y_train = df.loc[mask_overlap, target_col].values

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_train)
    r2 = r2_score(y_train, y_pred)

    if r2 < min_r2:
        return result, r2, {"error": f"R² = {r2:.4f} < {min_r2}"}

    # Find periods to backcast (target is NaN, proxies are valid)
    mask_backcast = df[target_col].isna()
    for col in available_proxies:
        mask_backcast &= df[col].notna()

    n_backcast = mask_backcast.sum()

    if n_backcast > 0:
        X_backcast = df.loc[mask_backcast, available_proxies].values
        y_backcast = model.predict(X_backcast)
        result.loc[mask_backcast] = y_backcast

    model_info = {
        "r2": r2,
        "coefs": dict(zip(available_proxies, model.coef_)),
        "intercept": model.intercept_,
        "n_overlap": mask_overlap.sum(),
        "n_backcast": n_backcast,
    }

    if verbose:
        print(f"  {target_col}: R²={r2:.4f}, backcast {n_backcast} values")
        for col, coef in model_info["coefs"].items():
            print(f"    {coef:.4f} * {col}")
        print(f"    + {model.intercept_:.4f}")

    return result, r2, model_info


def backcast_u6(df: pd.DataFrame, verbose: bool = False) -> Tuple[pd.DataFrame, dict]:
    """Backcast U6 from UNRATE.

    U6 (broad unemployment) starts 1994, UNRATE starts 1948.
    Typical R² > 0.95.
    """
    result = df.copy()

    # Backcast U6 level
    if "u6" in df.columns and "unrate" in df.columns:
        backcasted, r2, info = backcast_series(
            df, "u6", ["unrate"], min_r2=0.90, verbose=verbose
        )
        result["u6"] = backcasted

        # Also backcast lagged versions
        for lag_col in ["u6_L1Q", "u6_L4Q"]:
            if lag_col in df.columns:
                result[lag_col] = result["u6"].shift(1 if "L1Q" in lag_col else 4)

        return result, info

    return result, {"error": "Missing u6 or unrate columns"}


def backcast_hy_spread(df: pd.DataFrame, verbose: bool = False) -> Tuple[pd.DataFrame, dict]:
    """Backcast HY Spread from BAA-Treasury spread.

    HY Spread (BAMLH0A0HYM2) starts 1996, BAA yield starts 1919.
    Typical R² > 0.85.
    """
    result = df.copy()

    # Create BAA spread if not exists
    if "baa_spread" not in df.columns and "baa_yield" in df.columns and "treasury_10y" in df.columns:
        result["baa_spread"] = df["baa_yield"] - df["treasury_10y"]

    # Backcast HY spread
    if "hy_spread" in df.columns and "baa_spread" in result.columns:
        backcasted, r2, info = backcast_series(
            result, "hy_spread", ["baa_spread"], min_r2=0.80, verbose=verbose
        )
        result["hy_spread"] = backcasted

        # Clean up helper column
        if "baa_spread" not in df.columns:
            result = result.drop(columns=["baa_spread"])

        # Also backcast lagged versions
        for lag_col in ["hy_spread_L1Q", "hy_spread_L4Q"]:
            if lag_col in df.columns:
                result[lag_col] = result["hy_spread"].shift(1 if "L1Q" in lag_col else 4)

        return result, info

    return result, {"error": "Missing hy_spread or baa_yield/treasury_10y columns"}


def apply_backcasts(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Apply all backcasting transformations.

    Args:
        df: Feature DataFrame
        verbose: Print progress

    Returns:
        DataFrame with backcasted values
    """
    result = df.copy()
    backcast_log = {}

    if verbose:
        print("Applying backcasts...")

    # U6 from UNRATE
    result, info = backcast_u6(result, verbose=verbose)
    backcast_log["u6"] = info

    # HY Spread from BAA spread
    result, info = backcast_hy_spread(result, verbose=verbose)
    backcast_log["hy_spread"] = info

    if verbose:
        print(f"Backcast summary:")
        for col, info in backcast_log.items():
            if "error" in info:
                print(f"  {col}: FAILED - {info['error']}")
            else:
                print(f"  {col}: R²={info['r2']:.4f}, filled {info['n_backcast']} values")

    return result


def forward_fill(series: pd.Series, limit: int = 4) -> pd.Series:
    """Forward fill missing values with limit.

    Args:
        series: Input series.
        limit: Maximum consecutive fills.

    Returns:
        Series with forward-filled values.
    """
    return series.ffill(limit=limit)


def linear_interpolate(series: pd.Series, limit: int = 4) -> pd.Series:
    """Linear interpolation for missing values.

    Args:
        series: Input series.
        limit: Maximum consecutive interpolations.

    Returns:
        Series with interpolated values.
    """
    return series.interpolate(method="linear", limit=limit)


def mean_impute(series: pd.Series) -> pd.Series:
    """Impute remaining missing values with series mean.

    Args:
        series: Input series.

    Returns:
        Series with mean-imputed values.
    """
    return series.fillna(series.mean())


def get_imputation_strategy(col: str) -> str:
    """Determine imputation strategy based on column name.

    Args:
        col: Column name.

    Returns:
        Strategy name: 'ffill', 'interpolate', or 'mean'.
    """
    # Level series that persist - forward fill
    ffill_patterns = [
        "unrate", "nairu", "u6", "capacity_utilization", "fed_funds", "treasury",
        "baa_yield", "hy_spread", "vix", "consumer_sentiment", "policy_uncertainty",
        "lei", "mortgage_rate", "housing_starts",
    ]

    # Smooth series - interpolate
    interp_patterns = [
        "_yoy", "_qoq", "_mom", "yield_curve", "real_fed_funds", "real_10y",
        "unemployment_gap", "output_gap", "_zscore", "_ma_", "_vol_",
    ]

    col_lower = col.lower()

    for pattern in ffill_patterns:
        if pattern in col_lower:
            return "ffill"

    for pattern in interp_patterns:
        if pattern in col_lower:
            return "interpolate"

    return "mean"


def impute_features(
    df: pd.DataFrame,
    strategies: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Impute missing values in feature DataFrame.

    Args:
        df: Feature DataFrame with date column.
        strategies: Optional dict mapping column names to strategies.

    Returns:
        DataFrame with imputed values.
    """
    result = df.copy()

    feature_cols = [c for c in df.columns if c != "date"]

    for col in feature_cols:
        if result[col].isna().any():
            strategy = (
                strategies.get(col) if strategies else None
            ) or get_imputation_strategy(col)

            if strategy == "ffill":
                result[col] = forward_fill(result[col])
            elif strategy == "interpolate":
                result[col] = linear_interpolate(result[col])

            # Final pass with mean for any remaining NaNs
            if result[col].isna().any():
                result[col] = mean_impute(result[col])

    return result


def impute_and_save(
    input_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    apply_backcast: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load features, impute missing values, and save.

    Imputation order:
    1. Backcasting (model-based, for series with good proxies)
    2. Forward/back fill or interpolation (rule-based)
    3. Mean imputation (last resort)

    Args:
        input_path: Path to features.csv.
        output_path: Path to save imputed features.
        apply_backcast: Whether to apply backcasting for U6 and HY spread.
        verbose: Whether to print progress.

    Returns:
        Imputed feature DataFrame.
    """
    if input_path is None:
        input_path = DATA_PROCESSED / "features.csv"
    if output_path is None:
        output_path = DATA_PROCESSED / "features_imputed.csv"

    if verbose:
        print("=" * 60)
        print("IMPUTING FEATURES")
        print("=" * 60)

    # Load
    if verbose:
        print(f"\nLoading: {input_path}")
    df = pd.read_csv(input_path, parse_dates=["date"])

    # Count missing before
    missing_before = df.isna().sum().sum()
    cols_with_missing = (df.isna().sum() > 0).sum()
    if verbose:
        print(f"Missing values: {missing_before}")
        print(f"Columns with missing: {cols_with_missing}")

    # Step 1: Backcasting (model-based)
    if apply_backcast:
        if verbose:
            print("\nStep 1: Backcasting...")
        df = apply_backcasts(df, verbose=verbose)
        missing_after_backcast = df.isna().sum().sum()
        if verbose:
            print(f"Missing after backcasting: {missing_after_backcast}")

    # Step 2: Rule-based imputation
    if verbose:
        print("\nStep 2: Rule-based imputation (ffill/interpolate)...")
    df_imputed = impute_features(df)

    # Count missing after
    missing_after = df_imputed.isna().sum().sum()
    if verbose:
        print(f"Missing after rule-based imputation: {missing_after}")

    # Step 3: Handle any remaining NaNs
    if missing_after > 0:
        if verbose:
            remaining_cols = df_imputed.columns[df_imputed.isna().any()].tolist()
            print(f"\nStep 3: Filling {missing_after} remaining NaN values")
            print(f"Columns with remaining NaN: {remaining_cols[:10]}...")
        df_imputed = df_imputed.bfill().ffill()

        # Absolute last resort: fill with column mean
        still_missing = df_imputed.isna().sum().sum()
        if still_missing > 0:
            if verbose:
                print(f"Final fill: {still_missing} values with column mean")
            df_imputed = df_imputed.fillna(df_imputed.mean())

    # Verify 100% coverage
    final_missing = df_imputed.isna().sum().sum()
    if final_missing > 0:
        if verbose:
            print(f"WARNING: Still have {final_missing} missing values!")
        # Last resort: fill with 0
        df_imputed = df_imputed.fillna(0)

    # Save
    df_imputed.to_csv(output_path, index=False)
    if verbose:
        print(f"\nSaved: {output_path}")
        print(f"Shape: {df_imputed.shape}")
        coverage = (1 - df_imputed.drop(columns=['date']).isna().sum().sum() /
                   (len(df_imputed) * (len(df_imputed.columns) - 1))) * 100
        print(f"Coverage: {coverage:.1f}%")
        print("\n" + "=" * 60)
        print("IMPUTATION COMPLETE")
        print("=" * 60)

    return df_imputed


if __name__ == "__main__":
    impute_and_save()
