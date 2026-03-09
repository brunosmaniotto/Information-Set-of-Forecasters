"""Download realized inflation data for forecast error calculation.

Downloads CPI and PCE inflation series from FRED to compute forecast errors.
These are "final" values used as the truth to compare survey forecasts against.

Output: Input/Data/raw/actuals/realized_inflation.csv
"""

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import ACTUALS_SERIES, DATA_ACTUALS, CONFIG_DIR


def get_api_key(key_path: Optional[Path] = None) -> str:
    """Load FRED API key from JSON file.

    Args:
        key_path: Path to JSON file with FRED_API_KEY. Defaults to Input/Config/fred_key.json.

    Returns:
        API key string.

    Raises:
        FileNotFoundError: If key file not found.
        KeyError: If FRED_API_KEY not in file.
    """
    if key_path is None:
        key_path = CONFIG_DIR / "fred_key.json"

    if not key_path.exists():
        raise FileNotFoundError(
            f"FRED API key file not found: {key_path}\n"
            'Create fred_key.json with: {"FRED_API_KEY": "your_key"}'
        )

    with open(key_path) as f:
        data = json.load(f)

    if "FRED_API_KEY" not in data:
        raise KeyError("FRED_API_KEY not found in key file")

    return data["FRED_API_KEY"]


def download_actuals(
    api_key: Optional[str] = None,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Download realized inflation series from FRED.

    Downloads CPI and PCE series used to compute forecast errors.
    These are final (revised) values representing the "truth".

    Args:
        api_key: FRED API key. If None, loads from file.
        output_dir: Directory to save CSV. Defaults to Input/Data/raw/actuals.
        verbose: Whether to print progress.

    Returns:
        DataFrame with inflation series.
    """
    try:
        from fredapi import Fred
    except ImportError:
        raise ImportError("Install fredapi: pip install fredapi")

    if api_key is None:
        api_key = get_api_key()

    if output_dir is None:
        output_dir = DATA_ACTUALS

    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("DOWNLOADING REALIZED INFLATION (ACTUALS)")
        print("=" * 60)
        print("\nThese are final/revised values for computing forecast errors.")
        print(f"\nSeries: {list(ACTUALS_SERIES.keys())}")

    fred = Fred(api_key=api_key)
    data = {}

    for name, series_id in ACTUALS_SERIES.items():
        try:
            s = fred.get_series(series_id)
            if s.empty:
                if verbose:
                    print(f"  {name}: empty")
                continue
            data[name] = s
            if verbose:
                print(f"  {name}: {len(s)} obs ({s.index.min().year}-{s.index.max().year})")
        except Exception as e:
            if verbose:
                print(f"  {name}: FAILED - {str(e)[:40]}")

    if not data:
        raise RuntimeError("No data downloaded")

    # Convert to monthly DataFrame
    dfs = []
    for name, series in data.items():
        df = series.to_frame(name=name)
        # Resample to month-end
        df = df.resample("ME").last()
        dfs.append(df)

    result = pd.concat(dfs, axis=1)
    result.index.name = "date"
    result = result.reset_index()

    # Save
    path = output_dir / "realized_inflation.csv"
    result.to_csv(path, index=False)

    if verbose:
        print(f"\nSaved: {path}")
        print(f"Shape: {result.shape}")
        print(f"Date range: {result['date'].min()} to {result['date'].max()}")
        print("\n" + "=" * 60)
        print("DOWNLOAD COMPLETE")
        print("=" * 60)

    return result


if __name__ == "__main__":
    download_actuals()
