"""Run Phillips Curve BMA benchmark.

Generates rolling PC-BMA forecasts using expanding window estimation
at multiple horizons (4Q, 20Q, 40Q).

Two modes:
1. Base: validated rolling forecasts where future realized data exists
2. Extended: also fills forward with cached models (validated=False)

Input: Input/Data/processed/features.csv (or features_imputed.csv)
Output: Input/Data/benchmarks/pcbma_forecasts.csv
"""

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

from .phillips_curve import PhillipsCurveBMA, construct_slack_measures, get_inflation_measures

logger = logging.getLogger(__name__)

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DATA_PROCESSED = PROJECT_ROOT / "Input" / "Data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "Input" / "Data" / "benchmarks"
RAW_ACTUALS_DIR = PROJECT_ROOT / "Input" / "Data" / "raw" / "actuals"

# Horizons to forecast (quarters)
FORECAST_HORIZONS = [4, 20, 40]


def build_pcbma_dataset() -> pd.DataFrame:
    """Build a purpose-built quarterly dataset from raw actuals CSVs.

    Loads monthly/quarterly series from raw actuals, computes YoY inflation
    on monthly data (avoiding the 3yr-change bug), then resamples to quarterly.
    Provides data back to ~1949, enabling 40Q PCBMA forecasts from 1992Q1.

    Returns:
        DataFrame indexed by quarter-end date with PC-BMA variables.

    Raises:
        FileNotFoundError: If required raw actuals CSVs are missing.
    """
    # --- Load raw actuals ---
    inflation_path = RAW_ACTUALS_DIR / "inflation.csv"
    labor_path = RAW_ACTUALS_DIR / "labor.csv"
    activity_path = RAW_ACTUALS_DIR / "activity.csv"

    for p in [inflation_path, labor_path, activity_path]:
        if not p.exists():
            raise FileNotFoundError(f"Required raw actuals file not found: {p}")

    infl_df = pd.read_csv(inflation_path, parse_dates=["date"], index_col="date")
    labor_df = pd.read_csv(labor_path, parse_dates=["date"], index_col="date")
    activity_df = pd.read_csv(activity_path, parse_dates=["date"], index_col="date")

    # --- Compute monthly YoY inflation (before quarterly resampling) ---
    monthly = pd.DataFrame(index=infl_df.index)
    for col in ["cpi_headline", "cpi_core", "pce_core"]:
        if col in infl_df.columns:
            monthly[f"{col}_yoy"] = infl_df[col].pct_change(12, fill_method=None) * 100
            monthly[col] = infl_df[col]  # keep levels for resampling

    # Add monthly rate series
    if "unrate" in labor_df.columns:
        monthly["unrate"] = labor_df["unrate"]
    if "capacity_utilization" in activity_df.columns:
        monthly["capacity_utilization"] = activity_df["capacity_utilization"]
    if "jolts_openings" in labor_df.columns:
        monthly["jolts_openings"] = labor_df["jolts_openings"]
    if "help_wanted_index" in labor_df.columns:
        monthly["help_wanted_index"] = labor_df["help_wanted_index"]

    # Add quarterly-sparse series (will be picked up by .last())
    if "nairu" in labor_df.columns:
        monthly["nairu"] = labor_df["nairu"]
    if "real_gdp" in activity_df.columns:
        monthly["real_gdp"] = activity_df["real_gdp"]
    if "potential_gdp" in activity_df.columns:
        monthly["potential_gdp"] = activity_df["potential_gdp"]

    # --- Resample to quarterly ---
    # Rate series: quarterly mean; YoY & levels: last value in quarter
    rate_cols = ["unrate", "capacity_utilization"]
    rate_cols = [c for c in rate_cols if c in monthly.columns]
    other_cols = [c for c in monthly.columns if c not in rate_cols]

    quarterly = pd.DataFrame()
    if rate_cols:
        quarterly = monthly[rate_cols].resample("QE").mean()
    if other_cols:
        q_last = monthly[other_cols].resample("QE").last()
        quarterly = pd.concat([quarterly, q_last], axis=1) if len(quarterly) else q_last

    # --- Compute derived measures ---
    if "unrate" in quarterly.columns and "nairu" in quarterly.columns:
        quarterly["unemployment_gap"] = quarterly["unrate"] - quarterly["nairu"]
    if "real_gdp" in quarterly.columns and "potential_gdp" in quarterly.columns:
        quarterly["output_gap"] = (
            (quarterly["real_gdp"] - quarterly["potential_gdp"])
            / quarterly["potential_gdp"]
            * 100
        )

    # --- Select and rename output columns ---
    output_cols = {}
    for col in ["cpi_headline_yoy", "cpi_core_yoy", "pce_core_yoy",
                "unemployment_gap", "output_gap", "capacity_utilization",
                "jolts_openings", "help_wanted_index"]:
        if col in quarterly.columns:
            output_cols[col] = col

    # Rename unrate/nairu to match phillips_curve.py expectations
    if "unrate" in quarterly.columns:
        output_cols["unrate"] = "unemployment_rate"
    if "nairu" in quarterly.columns:
        output_cols["nairu"] = "natural_rate"

    result = quarterly[list(output_cols.keys())].rename(columns=output_cols)
    result = result.dropna(how="all")

    return result


def load_features() -> pd.DataFrame:
    """Load features for PC-BMA estimation.

    Priority: build from raw actuals (1947+) for extended history
    and all 6 PC specs. Falls back to features_imputed.csv if
    raw actuals are unavailable.

    Returns:
        DataFrame with features indexed by quarter-end date.
    """
    try:
        df = build_pcbma_dataset()
        logger.info(
            f"PC-BMA: using raw actuals dataset ({len(df)} quarters, "
            f"{df.index.min()} to {df.index.max()})"
        )
        return df
    except (FileNotFoundError, Exception) as e:
        logger.warning(f"Raw actuals unavailable ({e}), falling back to features_imputed.csv")

    # Fallback: original behavior
    features_path = DATA_PROCESSED / "features_imputed.csv"
    if not features_path.exists():
        features_path = DATA_PROCESSED / "features.csv"
    if not features_path.exists():
        raise FileNotFoundError("No features file found")

    features = pd.read_csv(features_path, parse_dates=["date"])
    features["date"] = features["date"] + pd.offsets.QuarterEnd(0)
    features = features.set_index("date")
    features = features[~features.index.duplicated(keep="first")]
    return features


def prepare_pc_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare data for Phillips Curve estimation.

    Maps feature names to PC-BMA expected names.

    Args:
        df: Raw features DataFrame.

    Returns:
        DataFrame with standardized column names.
    """
    pc_df = df.copy()

    # Map column names
    mappings = {
        # Unemployment
        "unrate": "unemployment_rate",
        "nairu": "natural_rate",
        # Output gap proxy
        "output_gap": "output_gap",
        # Capacity
        "capacity_utilization": "capacity_utilization",
        # GDP growth
        "real_gdp_yoy": "gdp_growth",
    }

    for old, new in mappings.items():
        if old in pc_df.columns and new not in pc_df.columns:
            pc_df[new] = pc_df[old]

    return pc_df


def run_rolling_pcbma(
    horizons: List[int] = None,
    output_dir: Optional[Path] = None,
    min_obs: int = 40,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run rolling PC-BMA forecasts at multiple horizons.

    Uses expanding window: at each date t, estimate using all data up to t,
    then generate forecast for t+h where h in horizons.

    For dates without future validation data, caches the last trained model
    and generates unvalidated forecasts (marked validated=False).

    Args:
        horizons: List of forecast horizons in quarters. Default: [4, 20, 40]
        output_dir: Directory to save results.
        min_obs: Minimum observations before starting estimation.
        verbose: Whether to print progress.

    Returns:
        DataFrame with forecasts.
    """
    if horizons is None:
        horizons = FORECAST_HORIZONS

    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("RUNNING ROLLING PC-BMA FORECASTS")
        print("=" * 60)
        print(f"Horizons: {horizons}")

    # Load features only (no survey join — PC-BMA doesn't need surveys)
    if verbose:
        print("\nLoading features...")
    df = load_features()
    df = prepare_pc_data(df)

    if verbose:
        print(f"  Data shape: {df.shape}")
        print(f"  Date range: {df.index.min()} to {df.index.max()}")

    # Filter to valid period (need enough history for slack measures)
    df = df.loc["1950-01-01":]

    # Get quarterly dates for estimation
    dates = df.index.to_list()

    results = []

    # Cache last trained model for each horizon (for unvalidated forecasts)
    last_pcbma = {h: None for h in horizons}

    if verbose:
        print(f"\nRunning rolling estimation...")
        print(f"  Start date: {dates[min_obs]}")

    # Loop through ALL dates from min_obs to end (no -min_horizon cutoff)
    for i in range(min_obs, len(dates)):
        current_date = dates[i]

        # Use data up to current date
        train_df = df.loc[:current_date].copy()

        if len(train_df) < min_obs:
            continue

        # Fit PC-BMA for each horizon
        for horizon in horizons:
            # Can we validate? (i.e., do we have realized data h periods ahead?)
            can_validate = i < len(dates) - horizon

            if can_validate:
                # Train fresh model
                try:
                    pc_bma = PhillipsCurveBMA(horizon_quarters=horizon, min_obs=20)
                    pc_bma.fit(train_df)

                    if not pc_bma.is_fitted_:
                        continue

                    # Cache for future unvalidated forecasts
                    last_pcbma[horizon] = pc_bma

                    # Get forecast
                    slack_df = construct_slack_measures(train_df)
                    inflation_df = get_inflation_measures(train_df)
                    forecast = pc_bma.predict(train_df, slack_df, inflation_df)

                    if len(forecast) > 0:
                        last_forecast = float(forecast.iloc[-1])
                        results.append({
                            "date": current_date,
                            "horizon": horizon,
                            "forecast": last_forecast,
                            "model": "pcbma",
                            "n_specs": len(pc_bma.models_),
                            "validated": True,
                        })

                except Exception as e:
                    logger.debug(f"PC-BMA (h={horizon}) failed at {current_date}: {e}")
                    continue
            else:
                # Use last trained model for unvalidated forecast
                if last_pcbma[horizon] is None:
                    continue

                try:
                    pc_bma = last_pcbma[horizon]
                    slack_df = construct_slack_measures(train_df)
                    inflation_df = get_inflation_measures(train_df)
                    forecast = pc_bma.predict(train_df, slack_df, inflation_df)

                    if len(forecast) > 0:
                        last_forecast = float(forecast.iloc[-1])
                        results.append({
                            "date": current_date,
                            "horizon": horizon,
                            "forecast": last_forecast,
                            "model": "pcbma",
                            "n_specs": len(pc_bma.models_),
                            "validated": False,
                        })

                except Exception as e:
                    logger.debug(f"PC-BMA unvalidated (h={horizon}) failed at {current_date}: {e}")
                    continue

        # Progress
        if verbose and (i - min_obs + 1) % 20 == 0:
            print(f"  [{i - min_obs + 1}/{len(dates) - min_obs}] {current_date.strftime('%Y-%m')}")

    # Convert to DataFrame
    df_out = pd.DataFrame(results)

    if len(df_out) == 0:
        print("\nWARNING: No forecasts generated!")
        return df_out

    df_out["date"] = pd.to_datetime(df_out["date"])

    # Filter to 1992+
    df_out = df_out[df_out["date"] >= "1992-01-01"]
    df_out = df_out.sort_values(["horizon", "date"]).reset_index(drop=True)

    # Save
    output_path = output_dir / "pcbma_forecasts.csv"
    df_out.to_csv(output_path, index=False)

    if verbose:
        print(f"\nSaved: {output_path}")
        print(f"Shape: {df_out.shape}")
        print(f"Date range: {df_out['date'].min()} to {df_out['date'].max()}")

        print("\nForecast summary by horizon:")
        for h in sorted(df_out["horizon"].unique()):
            h_data = df_out[df_out["horizon"] == h]
            n_val = h_data["validated"].sum()
            n_total = len(h_data)
            print(f"  {h}Q: {n_total} forecasts ({n_val} validated, {n_total - n_val} unvalidated)")

        print("\n" + "=" * 60)
        print("PC-BMA BENCHMARK COMPLETE")
        print("=" * 60)

    return df_out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_rolling_pcbma()
