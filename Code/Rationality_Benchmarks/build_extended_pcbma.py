"""PC-BMA Extension: Extend forecasts to start in 1992.

Pulls longer history FRED series (1980+) and generates PC-BMA forecasts
using the same methodology as the main pipeline but with extended coverage.

Required series (all available pre-1982 from FRED):
- CPIAUCSL: CPI Headline (for PC1, PC3, PC5)
- CPILFESL: CPI Core (for PC2, PC6)
- PCEPILFE: PCE Core (for PC4)
- UNRATE: Unemployment Rate (for U-gap)
- NROU: NAIRU (for U-gap)
- GDPC1: Real GDP (for output gap)
- GDPPOT: Potential GDP (for output gap)
- TCU: Capacity Utilization (for PC6)
- LMJVTTUVUSM647S: Help Wanted Index (for labor tightness pre-JOLTS)

Output: pcbma_forecasts_extended.csv
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm
import warnings

# Setup paths
SCRIPT_DIR = Path(__file__).parent
EXPERIMENT_DIR = SCRIPT_DIR.parent
DATA_DIR = EXPERIMENT_DIR / "data" / "pcbma_series_raw"
RESULTS_DIR = EXPERIMENT_DIR / "results"
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent

# Add project to path for imports
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXPERIMENT_DIR.parent))

logger = logging.getLogger(__name__)

# Configuration
START_DATE = "1960-01-01"  # Pull extra history for rolling calcs
END_DATE = "2025-12-31"
MIN_TRAIN_OBS = 40  # 10 years of quarterly data
FORECAST_HORIZONS = [4, 20, 40]

# FRED Series to pull
FRED_SERIES = {
    # Inflation measures
    "CPIAUCSL": "cpi_headline",  # CPI All Urban Consumers
    "CPILFESL": "cpi_core",       # CPI Core (less food & energy)
    "PCEPILFE": "pce_core",       # PCE Core
    # Labor market
    "UNRATE": "unemployment_rate",  # Unemployment rate
    "NROU": "nairu",                # Natural rate of unemployment (CBO)
    # Output
    "GDPC1": "real_gdp",            # Real GDP
    "GDPPOT": "potential_gdp",      # Potential GDP (CBO)
    # Slack measures
    "TCU": "capacity_utilization",  # Total Capacity Utilization
    # Labor tightness proxy (pre-JOLTS)
    "LMJVTTUVUSM647S": "help_wanted_index",  # Help Wanted Index
}


def download_fred_series(
    series: dict,
    start: str,
    end: str,
    save_dir: Path,
    verbose: bool = True,
    force: bool = False,
) -> pd.DataFrame:
    """Download FRED series and save to disk.

    Args:
        series: Dict mapping FRED ID to local name
        start: Start date
        end: End date
        save_dir: Directory to save raw data
        verbose: Print progress
        force: If True, re-download even if cached (default: False)

    Returns:
        DataFrame with all series
    """
    from common.download import download_fred_series as _download

    return _download(
        series_mapping=series,
        cache_dir=save_dir,
        start_date=start,
        end_date=end,
        skip_existing=not force,
        force=force,
        verbose=verbose,
    )


def compute_yoy_inflation(price_index: pd.Series) -> pd.Series:
    """Compute year-over-year inflation from price index."""
    return price_index.pct_change(12) * 100


def resample_to_quarterly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample monthly data to quarterly (end of quarter)."""
    # Take end-of-quarter values
    quarterly = df.resample('QE').last()
    return quarterly


def construct_slack_measures(df: pd.DataFrame) -> pd.DataFrame:
    """Construct slack/gap measures for Phillips Curve.

    Returns:
        DataFrame with unemployment_gap, output_gap, capacity_gap, labor_tightness
    """
    slack = pd.DataFrame(index=df.index)

    # 1. Unemployment gap: UNRATE - NAIRU
    if "unemployment_rate" in df.columns and "nairu" in df.columns:
        slack["unemployment_gap"] = df["unemployment_rate"] - df["nairu"]
    elif "unemployment_rate" in df.columns:
        # Fallback: demean
        slack["unemployment_gap"] = df["unemployment_rate"] - df["unemployment_rate"].mean()

    # 2. Output gap: (Real GDP - Potential GDP) / Potential GDP * 100
    if "real_gdp" in df.columns and "potential_gdp" in df.columns:
        slack["output_gap"] = (
            (df["real_gdp"] - df["potential_gdp"]) / df["potential_gdp"] * 100
        )
    elif "unemployment_gap" in slack.columns:
        # Okun's law proxy: output_gap ≈ -2 * unemployment_gap
        slack["output_gap"] = -2.0 * slack["unemployment_gap"]

    # 3. Capacity utilization gap
    if "capacity_utilization" in df.columns:
        slack["capacity_gap"] = (
            df["capacity_utilization"] - df["capacity_utilization"].rolling(40, min_periods=8).mean()
        )
    elif "output_gap" in slack.columns:
        slack["capacity_gap"] = slack["output_gap"] * 0.5

    # 4. Labor tightness
    # Use Help Wanted Index divided by unemployment rate
    if "help_wanted_index" in df.columns and "unemployment_rate" in df.columns:
        vu_proxy = df["help_wanted_index"] / df["unemployment_rate"].clip(lower=0.1)
        slack["labor_tightness"] = np.log(vu_proxy) - np.log(vu_proxy).rolling(40, min_periods=8).mean()
    elif "unemployment_gap" in slack.columns:
        # Fallback: inverted unemployment gap
        slack["labor_tightness"] = -slack["unemployment_gap"]

    return slack


def get_inflation_measures(df: pd.DataFrame) -> pd.DataFrame:
    """Extract/compute inflation measures."""
    inflation = pd.DataFrame(index=df.index)

    if "cpi_headline_yoy" in df.columns:
        inflation["cpi_headline_yoy"] = df["cpi_headline_yoy"]
    elif "cpi_headline" in df.columns:
        inflation["cpi_headline_yoy"] = compute_yoy_inflation(df["cpi_headline"])

    if "cpi_core_yoy" in df.columns:
        inflation["cpi_core_yoy"] = df["cpi_core_yoy"]
    elif "cpi_core" in df.columns:
        inflation["cpi_core_yoy"] = compute_yoy_inflation(df["cpi_core"])

    if "pce_core_yoy" in df.columns:
        inflation["pce_core_yoy"] = df["pce_core_yoy"]
    elif "pce_core" in df.columns:
        inflation["pce_core_yoy"] = compute_yoy_inflation(df["pce_core"])

    return inflation


# PC-BMA specifications (same as main pipeline)
PC_SPECIFICATIONS = {
    "PC1": {"slack": "unemployment_gap", "inflation": "cpi_headline_yoy"},
    "PC2": {"slack": "unemployment_gap", "inflation": "cpi_core_yoy"},
    "PC3": {"slack": "output_gap", "inflation": "cpi_headline_yoy"},
    "PC4": {"slack": "output_gap", "inflation": "pce_core_yoy"},
    "PC5": {"slack": "labor_tightness", "inflation": "cpi_headline_yoy"},
    "PC6": {"slack": "capacity_gap", "inflation": "cpi_core_yoy"},
}


def fit_single_pc_spec(
    spec_id: str,
    spec: dict,
    slack_df: pd.DataFrame,
    inflation_df: pd.DataFrame,
    horizon: int,
    min_obs: int = 20
) -> Optional[dict]:
    """Fit a single PC specification.

    Returns:
        Dict with model, BIC, R-squared, etc., or None if failed
    """
    if spec["slack"] not in slack_df.columns:
        return None
    if spec["inflation"] not in inflation_df.columns:
        return None

    slack = slack_df[spec["slack"]]
    inflation = inflation_df[spec["inflation"]]

    # Build design matrix: 2 lagged inflation + lagged slack
    X = pd.concat([
        inflation.shift(1).rename("pi_lag1"),
        inflation.shift(2).rename("pi_lag2"),
        slack.shift(1).rename("slack"),
    ], axis=1).dropna()

    # Target: inflation h periods ahead
    y = inflation.shift(-horizon).loc[X.index]
    mask = ~y.isna()
    X = X.loc[mask]
    y = y.loc[mask]

    if len(y) < min_obs:
        return None

    # Fit OLS
    X_const = sm.add_constant(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.OLS(y, X_const).fit()

    return {
        "model": model,
        "bic": model.bic,
        "rsquared": model.rsquared,
        "nobs": int(model.nobs),
        "params": dict(model.params),
        "spec": spec,
        "valid_index": X.index,
    }


def compute_bma_weights(models: dict) -> dict:
    """Compute BIC-based BMA weights."""
    bics = np.array([m["bic"] for m in models.values()])
    min_bic = bics.min()

    log_weights = -0.5 * (bics - min_bic)
    weights = np.exp(log_weights - log_weights.max())
    weights = weights / weights.sum()

    return dict(zip(models.keys(), weights))


def predict_single_spec(
    spec: dict,
    model,
    slack_df: pd.DataFrame,
    inflation_df: pd.DataFrame
) -> Optional[tuple]:
    """Generate prediction for single spec."""
    if spec["slack"] not in slack_df.columns:
        return None
    if spec["inflation"] not in inflation_df.columns:
        return None

    slack = slack_df[spec["slack"]]
    inflation = inflation_df[spec["inflation"]]

    X = pd.concat([
        inflation.shift(1).rename("pi_lag1"),
        inflation.shift(2).rename("pi_lag2"),
        slack.shift(1).rename("slack"),
    ], axis=1).dropna()

    X_const = sm.add_constant(X)
    pred = model.predict(X_const)

    return pd.Series(pred, index=X.index), X.index


def run_rolling_pcbma(
    df: pd.DataFrame,
    slack_df: pd.DataFrame,
    inflation_df: pd.DataFrame,
    horizons: list = None,
    min_train_obs: int = 40,
    verbose: bool = True
) -> pd.DataFrame:
    """Run rolling PC-BMA forecasts.

    For dates where realized inflation is available h-periods ahead, we train
    fresh models. For recent dates (where we lack future realized data), we
    use the last trained model to generate "unvalidated" forecasts.

    This allows gap computation for all dates while documenting which forecasts
    can be evaluated against realizations.

    Args:
        df: Main dataframe
        slack_df: Slack measures
        inflation_df: Inflation measures
        horizons: Forecast horizons in quarters
        min_train_obs: Minimum training observations
        verbose: Print progress

    Returns:
        DataFrame with forecasts (includes 'validated' column)
    """
    if horizons is None:
        horizons = FORECAST_HORIZONS

    dates = df.index.tolist()
    results = []

    # Track last trained models and weights for each horizon
    last_models = {h: None for h in horizons}
    last_weights = {h: None for h in horizons}

    if verbose:
        print(f"\nRunning rolling PC-BMA...")
        print(f"  Date range: {dates[0]} to {dates[-1]}")
        print(f"  Horizons: {horizons}")
        print(f"  Starting at obs {min_train_obs}")

    for i in range(min_train_obs, len(dates)):
        current_date = dates[i]

        # Training data up to current date
        train_slack = slack_df.loc[:current_date]
        train_inflation = inflation_df.loc[:current_date]

        if len(train_inflation) < min_train_obs:
            continue

        for horizon in horizons:
            # Check if we can train (have realized data h periods ahead)
            can_train = i < len(dates) - horizon

            if can_train:
                # Fit all specs with fresh training
                models = {}
                for spec_id, spec in PC_SPECIFICATIONS.items():
                    result = fit_single_pc_spec(
                        spec_id, spec, train_slack, train_inflation, horizon
                    )
                    if result is not None:
                        models[spec_id] = result

                if not models:
                    continue

                # Compute BMA weights and cache
                weights = compute_bma_weights(models)
                last_models[horizon] = models
                last_weights[horizon] = weights
                validated = True
            else:
                # Use last trained models for unvalidated forecast
                models = last_models[horizon]
                weights = last_weights[horizon]
                validated = False

                if models is None:
                    continue

            # Generate predictions for each spec
            predictions = []
            pred_weights = []

            for spec_id, model_info in models.items():
                try:
                    pred_result = predict_single_spec(
                        model_info["spec"],
                        model_info["model"],
                        train_slack,
                        train_inflation
                    )
                    if pred_result is not None:
                        pred_series, _ = pred_result
                        if current_date in pred_series.index:
                            predictions.append(pred_series.loc[current_date])
                            pred_weights.append(weights[spec_id])
                except Exception:
                    continue

            if not predictions:
                continue

            # BMA ensemble
            pred_weights = np.array(pred_weights)
            pred_weights = pred_weights / pred_weights.sum()
            forecast = np.average(predictions, weights=pred_weights)

            results.append({
                "date": current_date,
                "horizon": horizon,
                "forecast": forecast,
                "model": "pcbma",
                "n_specs": len(models),
                "validated": validated,
            })

        # Progress
        if verbose and (i - min_train_obs + 1) % 20 == 0:
            n_total = len(dates) - min_train_obs
            print(f"    [{i - min_train_obs + 1}/{n_total}] {current_date}")

    df_out = pd.DataFrame(results)

    if verbose and len(df_out) > 0:
        for h in horizons:
            h_data = df_out[df_out["horizon"] == h]
            n_val = h_data["validated"].sum()
            n_total = len(h_data)
            print(f"  {h}Q: {n_total} forecasts ({n_val} validated, {n_total - n_val} unvalidated)")

    return df_out


def main(verbose: bool = True, force: bool = False):
    """Run the full PC-BMA extension pipeline.

    Args:
        verbose: Print progress
        force: If True, re-download all series even if cached
    """

    if verbose:
        print("=" * 60)
        print("PC-BMA EXTENSION: BUILDING EXTENDED FORECASTS")
        print("=" * 60)

    # Step 1: Download FRED series
    if verbose:
        print("\n[1/5] Downloading FRED series...")

    raw_df = download_fred_series(
        FRED_SERIES, START_DATE, END_DATE, DATA_DIR, verbose, force=force
    )

    if verbose:
        print(f"  Downloaded {len(raw_df.columns)} series")
        print(f"  Date range: {raw_df.index.min()} to {raw_df.index.max()}")

    # Step 2: Resample to quarterly
    if verbose:
        print("\n[2/5] Resampling to quarterly...")

    quarterly_df = resample_to_quarterly(raw_df)

    if verbose:
        print(f"  Shape: {quarterly_df.shape}")
        print(f"  Date range: {quarterly_df.index.min()} to {quarterly_df.index.max()}")

    # Step 3: Compute inflation measures
    if verbose:
        print("\n[3/5] Computing inflation measures...")

    inflation_df = get_inflation_measures(quarterly_df)

    if verbose:
        print(f"  Inflation columns: {list(inflation_df.columns)}")
        for col in inflation_df.columns:
            n_valid = inflation_df[col].notna().sum()
            first_valid = inflation_df[col].first_valid_index()
            print(f"    {col}: n={n_valid}, starts {first_valid}")

    # Step 4: Compute slack measures
    if verbose:
        print("\n[4/5] Computing slack measures...")

    slack_df = construct_slack_measures(quarterly_df)

    if verbose:
        print(f"  Slack columns: {list(slack_df.columns)}")
        for col in slack_df.columns:
            n_valid = slack_df[col].notna().sum()
            first_valid = slack_df[col].first_valid_index()
            print(f"    {col}: n={n_valid}, starts {first_valid}")

    # Step 5: Run rolling PC-BMA
    if verbose:
        print("\n[5/5] Running rolling PC-BMA forecasts...")

    results = run_rolling_pcbma(
        quarterly_df, slack_df, inflation_df,
        horizons=FORECAST_HORIZONS,
        min_train_obs=MIN_TRAIN_OBS,
        verbose=verbose
    )

    if len(results) == 0:
        print("\nERROR: No forecasts generated!")
        return None

    # Filter to 1992+
    results["date"] = pd.to_datetime(results["date"])
    results = results[results["date"] >= "1992-01-01"]
    results = results.sort_values(["horizon", "date"]).reset_index(drop=True)

    # Save
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = RESULTS_DIR / "pcbma_forecasts_extended.csv"
    results.to_csv(output_path, index=False)

    if verbose:
        print(f"\nSaved: {output_path}")
        print(f"Shape: {results.shape}")
        print(f"Date range: {results['date'].min()} to {results['date'].max()}")

        print("\nForecast summary by horizon:")
        for h in sorted(results["horizon"].unique()):
            sub = results[results["horizon"] == h]
            print(f"  {h}Q: n={len(sub)}, mean={sub['forecast'].mean():.2f}, std={sub['forecast'].std():.2f}")

        print("\n" + "=" * 60)
        print("PC-BMA EXTENSION COMPLETE")
        print("=" * 60)

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build extended PC-BMA forecasts")
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force re-download of all series (ignore cache)"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress verbose output"
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    main(verbose=not args.quiet, force=args.force)
