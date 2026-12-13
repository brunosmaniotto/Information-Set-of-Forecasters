"""Compute Expected Change Gap and Error Targets.

This module computes 8 new targets based on the ML Oracle delta forecasts:

Expected Change Gap Targets (4):
    Gap = E_t[Δπ_{t+h}]^survey - E_t[Δπ_{t+h}]^oracle

    - michigan_1yr_expected_change_gap_oracle
    - michigan_5yr_expected_change_gap_oracle
    - spf_1yr_expected_change_gap_oracle
    - spf_10yr_expected_change_gap_oracle

Expected Change Error Targets (4):
    Error = E_t[Δπ_{t+h}]^survey - Δπ_{t+h}^realized

    - michigan_1yr_expected_change_error
    - michigan_5yr_expected_change_error
    - spf_1yr_expected_change_error
    - spf_10yr_expected_change_error

Dependencies:
    - Survey expected changes from compute_new_targets.py (*_expected_change)
    - ML Oracle delta forecasts from ml_oracle.py (--target-type delta)
    - Realized inflation from actuals

Usage:
    python -m Code.Data_Pipeline.compute_expected_change_targets
"""

import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .config import DATA_BENCHMARKS, DATA_PROCESSED

logger = logging.getLogger(__name__)


# Survey horizon mapping (quarters)
HORIZONS = {
    "michigan_1yr": 4,
    "michigan_5yr": 20,
    "spf_1yr": 4,
    "spf_10yr": 40,
}


def load_survey_expected_changes() -> pd.DataFrame:
    """Load survey expected change series from compute_new_targets.py output.

    Returns
    -------
    pd.DataFrame
        Expected changes with columns: quarter, michigan_1yr_expected_change, etc.
    """
    path = DATA_PROCESSED / "new_targets_all.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Survey expected changes not found at {path}. "
            "Run: python -m Code.Data_Pipeline.compute_new_targets"
        )

    df = pd.read_csv(path, parse_dates=["date"])

    # Rename date to quarter for consistency
    df = df.rename(columns={"date": "quarter"})

    # Extract expected change columns
    ec_cols = [c for c in df.columns if "_expected_change" in c and "gap" not in c and "error" not in c]

    return df[["quarter"] + ec_cols].copy()


def load_oracle_delta_forecasts() -> pd.DataFrame:
    """Load ML Oracle delta forecasts.

    Returns
    -------
    pd.DataFrame
        Delta forecasts with columns: date, horizon, forecast
    """
    path = DATA_BENCHMARKS / "ml_oracle_delta_forecasts.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"ML Oracle delta forecasts not found at {path}. "
            "Run: python -m Code.Rationality_Benchmarks.ml_oracle --target-type delta"
        )

    df = pd.read_csv(path, parse_dates=["date"])
    return df


def load_realized_inflation() -> pd.Series:
    """Load realized inflation series.

    Returns
    -------
    pd.Series
        CPI YoY inflation indexed by date
    """
    # Use features file which has pre-computed YoY
    features_path = DATA_PROCESSED / "features_imputed.csv"
    if not features_path.exists():
        features_path = DATA_PROCESSED / "features.csv"

    if not features_path.exists():
        raise FileNotFoundError(
            "Realized inflation not found. Check data pipeline."
        )

    df = pd.read_csv(features_path, parse_dates=["date"])
    df = df.set_index("date")
    return df["cpi_headline_yoy"]


def compute_realized_changes(inflation: pd.Series) -> Dict[int, pd.Series]:
    """Compute realized inflation changes for each horizon.

    Parameters
    ----------
    inflation : pd.Series
        Realized inflation indexed by date

    Returns
    -------
    dict
        Mapping horizon -> realized change series
    """
    realized_changes = {}

    for horizon in [4, 20, 40]:
        # At time t, realized change is π_{t+h} - π_t
        change = inflation.shift(-horizon) - inflation
        change.name = f"realized_change_{horizon}q"
        realized_changes[horizon] = change

    return realized_changes


def compute_expected_change_gaps(
    survey_ec: pd.DataFrame,
    oracle_delta: pd.DataFrame,
) -> pd.DataFrame:
    """Compute expected change gaps.

    Gap = E_t[Δπ_{t+h}]^survey - E_t[Δπ_{t+h}]^oracle

    Parameters
    ----------
    survey_ec : pd.DataFrame
        Survey expected changes
    oracle_delta : pd.DataFrame
        ML Oracle delta forecasts

    Returns
    -------
    pd.DataFrame
        Gap targets
    """
    gaps = {"quarter": survey_ec["quarter"].copy()}

    for survey, horizon in HORIZONS.items():
        ec_col = f"{survey}_expected_change"

        if ec_col not in survey_ec.columns:
            logger.warning(f"Missing survey expected change: {ec_col}")
            continue

        # Get oracle delta for this horizon
        oracle_h = oracle_delta[oracle_delta["horizon"] == horizon].copy()

        if len(oracle_h) == 0:
            logger.warning(f"No oracle delta forecasts for horizon {horizon}Q")
            continue

        # Normalize dates to quarter-end
        oracle_h["date"] = pd.to_datetime(oracle_h["date"]) + pd.offsets.QuarterEnd(0)

        # Create oracle series
        oracle_series = oracle_h.set_index("date")["forecast"]

        # Normalize survey quarter dates
        survey_dates = pd.to_datetime(survey_ec["quarter"]) + pd.offsets.QuarterEnd(0)

        # Compute gap
        gap_values = []
        for i, date in enumerate(survey_dates):
            survey_val = survey_ec[ec_col].iloc[i]

            if date in oracle_series.index:
                oracle_val = oracle_series.loc[date]
                gap = survey_val - oracle_val
            else:
                gap = np.nan

            gap_values.append(gap)

        gap_col = f"{survey}_expected_change_gap_oracle"
        gaps[gap_col] = gap_values

    return pd.DataFrame(gaps)


def compute_expected_change_errors(
    survey_ec: pd.DataFrame,
    realized_changes: Dict[int, pd.Series] = None,
) -> pd.DataFrame:
    """Compute expected change errors.

    Error = E_t[Δπ_{t+h}]^survey - Δπ_{t+h}^realized
          = (E_t[π_{t+h}] - π_t) - (π_{t+h} - π_t)
          = E_t[π_{t+h}] - π_{t+h}

    Current inflation π_t cancels, so the expected-change error is the survey
    forecast error by identity. An earlier version computed the realized
    change from a differently dated inflation series (the feature file's
    column is lagged one quarter, and at long horizons it compared a point
    year-over-year rate with an average annual rate), which broke the
    identity. The error is now taken from survey_errors.csv, where realized
    inflation is defined once for each survey horizon.

    Parameters
    ----------
    survey_ec : pd.DataFrame
        Survey expected changes (used for the quarter index).
    realized_changes : dict, optional
        Unused. Kept so existing callers do not break.

    Returns
    -------
    pd.DataFrame
        Error targets
    """
    errors_path = DATA_PROCESSED / "survey_errors.csv"
    survey_errors = pd.read_csv(errors_path, parse_dates=["date"])
    survey_errors["quarter"] = pd.PeriodIndex(survey_errors["date"], freq="Q").astype(str)
    survey_errors = survey_errors.set_index("quarter")

    quarters = pd.PeriodIndex(pd.to_datetime(survey_ec["quarter"].astype(str)), freq="Q").astype(str)
    errors = {"quarter": survey_ec["quarter"].copy()}
    for survey in HORIZONS:
        source = f"{survey}_error"
        if source not in survey_errors.columns:
            logger.warning(f"Missing survey error: {source}")
            continue
        errors[f"{survey}_expected_change_error"] = (
            survey_errors[source].reindex(quarters).to_numpy()
        )

    return pd.DataFrame(errors)


def compute_all_expected_change_targets() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute all expected change gap and error targets.

    Returns
    -------
    tuple
        (gaps_df, errors_df)
    """
    logger.info("Loading survey expected changes...")
    survey_ec = load_survey_expected_changes()
    logger.info(f"  Loaded {len(survey_ec)} observations")

    logger.info("Loading ML Oracle delta forecasts...")
    oracle_delta = load_oracle_delta_forecasts()
    logger.info(f"  Loaded {len(oracle_delta)} forecasts")

    logger.info("Loading realized inflation...")
    inflation = load_realized_inflation()
    logger.info(f"  Loaded {len(inflation)} observations")

    logger.info("Computing realized changes...")
    realized_changes = compute_realized_changes(inflation)

    logger.info("Computing expected change gaps...")
    gaps_df = compute_expected_change_gaps(survey_ec, oracle_delta)

    logger.info("Computing expected change errors...")
    errors_df = compute_expected_change_errors(survey_ec, realized_changes)

    return gaps_df, errors_df


def save_expected_change_targets(
    gaps_df: pd.DataFrame,
    errors_df: pd.DataFrame,
    output_dir: Path = None,
) -> None:
    """Save expected change targets.

    Parameters
    ----------
    gaps_df : pd.DataFrame
        Gap targets
    errors_df : pd.DataFrame
        Error targets
    output_dir : Path
        Output directory (default: DATA_PROCESSED / targets)
    """
    if output_dir is None:
        output_dir = DATA_PROCESSED / "targets"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save combined file
    combined = gaps_df.merge(errors_df, on="quarter", how="outer")
    combined.to_csv(output_dir / "expected_change_targets.csv", index=False)
    logger.info(f"Saved combined targets to {output_dir / 'expected_change_targets.csv'}")

    # Save individual target files
    for col in combined.columns:
        if col == "quarter":
            continue

        target_df = combined[["quarter", col]].dropna()
        target_df.to_csv(output_dir / f"{col}.csv", index=False)
        logger.info(f"  Saved {col}: {len(target_df)} observations")


def main():
    """Run expected change target computation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    print("=" * 60)
    print("COMPUTING EXPECTED CHANGE TARGETS")
    print("=" * 60)
    print()

    try:
        gaps_df, errors_df = compute_all_expected_change_targets()

        print("\nExpected Change Gaps:")
        for col in gaps_df.columns:
            if col != "quarter":
                valid = gaps_df[col].notna().sum()
                print(f"  {col}: {valid} observations")

        print("\nExpected Change Errors:")
        for col in errors_df.columns:
            if col != "quarter":
                valid = errors_df[col].notna().sum()
                print(f"  {col}: {valid} observations")

        save_expected_change_targets(gaps_df, errors_df)

        print("\n" + "=" * 60)
        print("COMPLETE: 8 expected change targets computed")
        print("=" * 60)

    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nTo compute these targets, first run:")
        print("  1. python -m Code.Data_Pipeline.compute_new_targets")
        print("  2. python -m Code.Rationality_Benchmarks.ml_oracle --target-type delta")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
