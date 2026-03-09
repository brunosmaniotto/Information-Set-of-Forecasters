"""Download vintage (real-time) data from ALFRED for feature building.

Downloads all vintage snapshots needed for the forecasting pipeline:
1. Main vintages (45+ series) - for feature building
2. BVAR vintages (7 series) - for BVAR benchmark

For each survey date, creates a snapshot of what data was available at that time.
This ensures features don't have look-ahead bias.

Output:
- Input/Data/raw/vintages/          (main vintage snapshots)
- Input/Data/vintages/bvar/         (BVAR vintage snapshots)

Usage:
    python -m Code.Data_Pipeline.download_alfred              # Download all, skip existing
    python -m Code.Data_Pipeline.download_alfred --overwrite  # Re-download everything
"""

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .config import (
    ALL_FRED_SERIES,
    DATA_BVAR_VINTAGES,
    DATA_RAW,
    CONFIG_DIR,
    SAMPLE_START,
)


# =============================================================================
# BVAR Series Configuration (7 variables for GLP BVAR)
# =============================================================================

BVAR_SERIES = {
    "gdp": {
        "fred_id": "GDPC1",
        "transform": "log_diff",
        "scale": 100,
        "alfred": True,
        "description": "Real GDP growth",
    },
    "consumption": {
        "fred_id": "PCECC96",
        "transform": "log_diff",
        "scale": 100,
        "alfred": True,
        "description": "Real PCE growth",
    },
    "investment": {
        "fred_id": "GPDIC1",
        "transform": "log_diff",
        "scale": 100,
        "alfred": True,
        "description": "Real fixed investment growth",
    },
    "hours": {
        "fred_id": "HOANBS",
        "transform": "log_level",
        "scale": 1,
        "alfred": False,
        "publication_lag": 45,
        "description": "Hours worked (business sector)",
    },
    "wages": {
        "fred_id": "COMPRNFB",
        "transform": "log_diff",
        "scale": 100,
        "alfred": False,
        "publication_lag": 45,
        "description": "Real compensation per hour",
    },
    "inflation": {
        "fred_id": "GDPDEF",
        "transform": "log_diff",
        "scale": 100,
        "alfred": True,
        "description": "GDP deflator inflation",
    },
    "ffr": {
        "fred_id": "FEDFUNDS",
        "transform": "level",
        "scale": 1,
        "alfred": False,
        "publication_lag": 0,
        "description": "Federal funds rate",
    },
}

# Series that are never revised (market prices) - skip ALFRED, use FRED directly
NEVER_REVISED: Set[str] = {
    "DCOILWTICO",  # Oil WTI
    "GASREGCOVW",  # Gas price
    "SP500",       # S&P 500
    "VIXCLS",      # VIX
    "MICH",        # Michigan 1yr expectations
}


# =============================================================================
# Helpers
# =============================================================================

def get_api_key() -> str:
    """Load FRED API key from config."""
    key_path = CONFIG_DIR / "fred_key.json"
    if not key_path.exists():
        raise FileNotFoundError(
            f"FRED API key not found: {key_path}\n"
            'Create fred_key.json with: {"FRED_API_KEY": "your_key"}'
        )
    with open(key_path) as f:
        data = json.load(f)
    return data["FRED_API_KEY"]


def get_survey_dates(start: str = SAMPLE_START, end: Optional[str] = None) -> pd.DatetimeIndex:
    """Generate quarterly survey dates (mid-quarter: Feb/May/Aug/Nov 15)."""
    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")
    quarters = pd.date_range(start=start, end=end, freq="QE")
    survey_dates = []
    for q in quarters:
        survey_month = ((q.month - 1) // 3) * 3 + 2
        survey_dates.append(pd.Timestamp(year=q.year, month=survey_month, day=15))
    return pd.DatetimeIndex(survey_dates)


def _to_monthly_df(data_dict: Dict[str, pd.Series]) -> pd.DataFrame:
    """Convert dict of series to monthly DataFrame (end-of-month aligned)."""
    if not data_dict:
        return pd.DataFrame()
    dfs = []
    for name, series in data_dict.items():
        if series is None or (hasattr(series, 'empty') and series.empty):
            continue
        df = series.to_frame(name=name)
        df = df.resample("ME").last()  # Normalize to month-end
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    result = pd.concat(dfs, axis=1)
    result.index.name = "date"
    return result.reset_index()


def transform_series(series: pd.Series, transform: str, scale: float = 1.0) -> pd.Series:
    """Apply transformation (log_diff, log_level, or level)."""
    if transform == "log_diff":
        return scale * np.log(series).diff()
    elif transform == "log_level":
        return scale * np.log(series)
    else:  # level
        return scale * series


# =============================================================================
# Download Functions
# =============================================================================

def _download_series_for_vintage(fred, series_id: str, vintage_date: str) -> Tuple[Optional[pd.Series], str]:
    """Download a single series as of vintage_date. Returns (series, source)."""
    # Never-revised series: use FRED directly
    if series_id in NEVER_REVISED:
        try:
            series = fred.get_series(series_id)
            if series is not None and not series.empty:
                return series, "fred"
        except Exception:
            pass
        return None, "failed"

    # Try ALFRED first
    try:
        series = fred.get_series(
            series_id,
            realtime_start=vintage_date,
            realtime_end=vintage_date,
        )
        if series is not None and not series.empty:
            return series, "alfred"
    except Exception:
        pass

    # Fall back to FRED
    try:
        series = fred.get_series(series_id)
        if series is not None and not series.empty:
            return series, "fred"
    except Exception:
        pass

    return None, "failed"


def _download_main_vintage(fred, vintage_date: str, output_dir: Path, delay: float) -> bool:
    """Download one main vintage snapshot. Returns True if successful."""
    data = {}
    for category_name, series_dict in ALL_FRED_SERIES.items():
        for name, series_id in series_dict.items():
            series, source = _download_series_for_vintage(fred, series_id, vintage_date)
            if series is not None:
                data[name] = series
            time.sleep(delay)

    if not data:
        return False

    result = _to_monthly_df(data)
    filename = f"vintage_{vintage_date.replace('-', '')}.csv"
    result.to_csv(output_dir / filename, index=False)
    return True


def _download_bvar_vintage(fred, vintage_date: str, output_dir: Path, delay: float) -> bool:
    """Download one BVAR vintage snapshot. Returns True if successful."""
    data = {}
    start_date = "1982-01-01"

    for var_name, config in BVAR_SERIES.items():
        series = None

        if config.get("alfred", True):
            # Try ALFRED
            try:
                series = fred.get_series(
                    config["fred_id"],
                    observation_start=start_date,
                    realtime_start=vintage_date,
                    realtime_end=vintage_date,
                )
            except Exception:
                pass
        else:
            # Use publication lag
            try:
                effective_end = pd.to_datetime(vintage_date) - pd.DateOffset(
                    days=config.get("publication_lag", 30)
                )
                series = fred.get_series(
                    config["fred_id"],
                    observation_start=start_date,
                    observation_end=effective_end.strftime("%Y-%m-%d"),
                )
            except Exception:
                pass

        if series is not None and len(series) > 0:
            transformed = transform_series(series, config["transform"], config.get("scale", 1.0))
            data[var_name] = transformed

        time.sleep(delay)

    if not data:
        return False

    result = pd.DataFrame(data)
    result = result.resample("QE").last().dropna()

    filename = f"vintage_{vintage_date.replace('-', '')}.csv"
    result.to_csv(output_dir / filename)
    return True


def check_vintage_availability(vintage_dir: Optional[Path] = None) -> Dict[str, List[str]]:
    """Check which vintage files exist.

    Returns:
        Dict with 'available' and 'missing' lists of dates.
    """
    if vintage_dir is None:
        vintage_dir = DATA_RAW / "vintages"

    survey_dates = get_survey_dates()
    available = []
    missing = []

    for survey_date in survey_dates:
        vintage_date = (survey_date - timedelta(days=1)).strftime("%Y%m%d")
        filename = f"vintage_{vintage_date}.csv"
        path = vintage_dir / filename

        if path.exists():
            available.append(survey_date.strftime("%Y-%m-%d"))
        else:
            missing.append(survey_date.strftime("%Y-%m-%d"))

    return {"available": available, "missing": missing}


def load_vintage_for_date(
    survey_date: pd.Timestamp,
    vintage_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Load the vintage snapshot for a specific survey date.

    Args:
        survey_date: The survey date.
        vintage_dir: Directory containing vintage files.

    Returns:
        DataFrame with vintage data, or empty DataFrame if not found.
    """
    if vintage_dir is None:
        vintage_dir = DATA_RAW / "vintages"

    vintage_date = (survey_date - timedelta(days=1)).strftime("%Y%m%d")
    filename = f"vintage_{vintage_date}.csv"
    path = vintage_dir / filename

    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    else:
        return pd.DataFrame()


def download_bvar_vintage(
    vintage_date: str,
    api_key: Optional[str] = None,
    output_dir: Optional[Path] = None,
    rate_limit_delay: float = 0.1,
    verbose: bool = True,
) -> pd.DataFrame:
    """Download BVAR-specific series as they were known on a specific date.

    Public API wrapper around _download_bvar_vintage for backwards compatibility.
    """
    try:
        from fredapi import Fred
    except ImportError:
        raise ImportError("Install fredapi: pip install fredapi")

    if api_key is None:
        api_key = get_api_key()
    if output_dir is None:
        output_dir = DATA_BVAR_VINTAGES

    output_dir.mkdir(parents=True, exist_ok=True)
    fred = Fred(api_key=api_key)

    if _download_bvar_vintage(fred, vintage_date, output_dir, rate_limit_delay):
        filename = f"vintage_{vintage_date.replace('-', '')}.csv"
        return pd.read_csv(output_dir / filename, index_col=0, parse_dates=True)
    return pd.DataFrame()


def download_all_bvar_vintages(
    api_key: Optional[str] = None,
    output_dir: Optional[Path] = None,
    rate_limit_delay: float = 0.1,
    verbose: bool = True,
) -> List[Path]:
    """Download BVAR vintage snapshots for all forecast origins.

    Public API wrapper for backwards compatibility.
    """
    try:
        from fredapi import Fred
    except ImportError:
        raise ImportError("Install fredapi: pip install fredapi")

    if api_key is None:
        api_key = get_api_key()
    if output_dir is None:
        output_dir = DATA_BVAR_VINTAGES

    output_dir.mkdir(parents=True, exist_ok=True)
    fred = Fred(api_key=api_key)

    survey_dates = get_survey_dates()
    saved_paths = []

    for survey_date in survey_dates:
        if survey_date.year < 1992:
            continue
        vintage_date = (survey_date - timedelta(days=1)).strftime("%Y-%m-%d")
        vintage_str = vintage_date.replace("-", "")
        bvar_file = output_dir / f"vintage_{vintage_str}.csv"

        if not bvar_file.exists():
            if _download_bvar_vintage(fred, vintage_date, output_dir, rate_limit_delay):
                saved_paths.append(bvar_file)

    return saved_paths


def load_bvar_vintage(vintage_date: str, vintage_dir: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """Load a previously saved BVAR vintage dataset."""
    if vintage_dir is None:
        vintage_dir = DATA_BVAR_VINTAGES

    date_clean = vintage_date.replace("-", "")
    path = vintage_dir / f"vintage_{date_clean}.csv"

    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    return None


def list_bvar_vintages(vintage_dir: Optional[Path] = None) -> List[str]:
    """List all available BVAR vintage dates."""
    if vintage_dir is None:
        vintage_dir = DATA_BVAR_VINTAGES

    if not vintage_dir.exists():
        return []

    files = list(vintage_dir.glob("vintage_*.csv"))
    dates = []

    for f in files:
        date_str = f.stem.replace("vintage_", "")
        try:
            dt = datetime.strptime(date_str, "%Y%m%d")
            dates.append(dt.strftime("%Y-%m-%d"))
        except ValueError:
            continue

    return sorted(dates)


def download_all(overwrite: bool = False, delay: float = 0.1) -> None:
    """Download all vintage data needed for the pipeline.

    Args:
        overwrite: If True, re-download even if files exist. Default False.
        delay: Seconds between API calls (rate limiting). Default 0.1.
    """
    try:
        from fredapi import Fred
    except ImportError:
        raise ImportError("Install fredapi: pip install fredapi")

    api_key = get_api_key()
    fred = Fred(api_key=api_key)

    # Setup directories
    main_dir = DATA_RAW / "vintages"
    bvar_dir = DATA_BVAR_VINTAGES
    main_dir.mkdir(parents=True, exist_ok=True)
    bvar_dir.mkdir(parents=True, exist_ok=True)

    # Get all survey dates
    survey_dates = get_survey_dates()

    print("=" * 60)
    print("DOWNLOADING VINTAGE DATA")
    print("=" * 60)
    print(f"Survey dates: {len(survey_dates)} ({survey_dates[0].strftime('%Y-%m-%d')} to {survey_dates[-1].strftime('%Y-%m-%d')})")
    print(f"Overwrite: {overwrite}")
    print(f"Rate limit delay: {delay}s")
    print()

    start_time = datetime.now()
    main_downloaded, main_skipped = 0, 0
    bvar_downloaded, bvar_skipped = 0, 0

    for i, survey_date in enumerate(survey_dates):
        vintage_date = (survey_date - timedelta(days=1)).strftime("%Y-%m-%d")
        vintage_str = vintage_date.replace("-", "")

        elapsed = (datetime.now() - start_time).total_seconds() / 60
        if i > 0:
            remaining = (elapsed / i) * (len(survey_dates) - i)
        else:
            remaining = 0

        print(f"[{i+1}/{len(survey_dates)}] {vintage_date} (elapsed: {elapsed:.1f}m, remaining: ~{remaining:.1f}m)")

        # Main vintage
        main_file = main_dir / f"vintage_{vintage_str}.csv"
        if main_file.exists() and not overwrite:
            print(f"  Main: skipped (exists)")
            main_skipped += 1
        else:
            if _download_main_vintage(fred, vintage_date, main_dir, delay):
                print(f"  Main: downloaded")
                main_downloaded += 1
            else:
                print(f"  Main: FAILED")

        # BVAR vintage (only from 1992 onward)
        if survey_date.year >= 1992:
            bvar_file = bvar_dir / f"vintage_{vintage_str}.csv"
            if bvar_file.exists() and not overwrite:
                print(f"  BVAR: skipped (exists)")
                bvar_skipped += 1
            else:
                if _download_bvar_vintage(fred, vintage_date, bvar_dir, delay):
                    print(f"  BVAR: downloaded")
                    bvar_downloaded += 1
                else:
                    print(f"  BVAR: FAILED")

    # Summary
    total_time = (datetime.now() - start_time).total_seconds() / 60
    print()
    print("=" * 60)
    print(f"COMPLETE in {total_time:.1f} minutes")
    print("=" * 60)
    print(f"Main vintages: {main_downloaded} downloaded, {main_skipped} skipped")
    print(f"BVAR vintages: {bvar_downloaded} downloaded, {bvar_skipped} skipped")


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Download ALFRED vintage data for the forecasting pipeline"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download all files even if they already exist",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Rate limit delay between API calls in seconds (default: 0.1)",
    )

    args = parser.parse_args()
    download_all(overwrite=args.overwrite, delay=args.delay)
