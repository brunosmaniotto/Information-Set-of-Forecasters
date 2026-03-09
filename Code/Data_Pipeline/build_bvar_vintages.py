"""Build BVAR vintage datasets for rationality benchmark estimation.

This module provides a thin wrapper around download_alfred.py to generate
vintage datasets specifically for GLP BVAR estimation.

Usage:
    python -m Code.Data_Pipeline.build_bvar_vintages [--start START] [--end END]

The BVAR requires 7 quarterly macroeconomic variables with specific transformations:
- GDP growth (log-diff of GDPC1)
- Consumption growth (log-diff of PCECC96)
- Investment growth (log-diff of GPDIC1)
- Hours (log-level of HOANBS)
- Wage growth (log-diff of COMPRNFB)
- Inflation (log-diff of GDPDEF)
- Federal Funds Rate (level of FEDFUNDS)

Each vintage represents data as it appeared at a specific forecast origin date,
ensuring no look-ahead bias in the BVAR estimation.
"""

import argparse
import logging
from pathlib import Path
from typing import List, Optional

from .config import DATA_BVAR_VINTAGES, TRAINING_SAMPLE_START, TRAINING_SAMPLE_END
from .download_alfred import (
    BVAR_SERIES,
    download_all_bvar_vintages,
    download_bvar_vintage,
    list_bvar_vintages,
)

logger = logging.getLogger(__name__)


def get_bvar_vintage_dir() -> Path:
    """Get the default BVAR vintage directory."""
    return DATA_BVAR_VINTAGES


def build_all_vintages(
    start_origin: str = TRAINING_SAMPLE_START,
    end_origin: str = TRAINING_SAMPLE_END,
    rate_limit_delay: float = 0.1,
    verbose: bool = True,
) -> List[Path]:
    """Build all BVAR vintage datasets from start to end.

    Args:
        start_origin: First forecast origin date (YYYY-MM-DD)
        end_origin: Last forecast origin date (YYYY-MM-DD)
        rate_limit_delay: Seconds between API calls
        verbose: Print progress

    Returns:
        List of paths to saved vintage files.
    """
    return download_all_bvar_vintages(
        start_origin=start_origin,
        end_origin=end_origin,
        rate_limit_delay=rate_limit_delay,
        verbose=verbose,
    )


def build_vintage(
    vintage_date: str,
    rate_limit_delay: float = 0.1,
    verbose: bool = True,
) -> Optional[Path]:
    """Build a single BVAR vintage dataset.

    Args:
        vintage_date: Date string (YYYY-MM-DD)
        rate_limit_delay: Seconds between API calls
        verbose: Print progress

    Returns:
        Path to saved vintage file, or None if failed.
    """
    df = download_bvar_vintage(
        vintage_date=vintage_date,
        rate_limit_delay=rate_limit_delay,
        verbose=verbose,
    )

    if df.empty:
        return None

    vintage_dir = get_bvar_vintage_dir()
    filename = f"vintage_{vintage_date.replace('-', '')}.csv"
    return vintage_dir / filename


def check_bvar_vintages(verbose: bool = True) -> dict:
    """Check which BVAR vintage files exist.

    Returns:
        Dict with 'available' and 'n_available'.
    """
    available = list_bvar_vintages()

    if verbose:
        print(f"BVAR vintages available: {len(available)}")
        if available:
            print(f"  First: {available[0]}")
            print(f"  Last:  {available[-1]}")

    return {
        "available": available,
        "n_available": len(available),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(
        description="Build BVAR vintage datasets for rationality benchmarks"
    )
    parser.add_argument(
        "--start",
        type=str,
        default=TRAINING_SAMPLE_START,
        help=f"Start date (default: {TRAINING_SAMPLE_START})",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=TRAINING_SAMPLE_END,
        help=f"End date (default: {TRAINING_SAMPLE_END})",
    )
    parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Single vintage date to build (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check available vintages",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Rate limit delay between API calls (seconds)",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("BVAR VINTAGE DATA GENERATION")
    print("=" * 60)
    print(f"\nSeries configuration ({len(BVAR_SERIES)} variables):")
    for name, config in BVAR_SERIES.items():
        print(f"  {name}: {config['fred_id']} ({config['transform']})")
    print()

    if args.check:
        check_bvar_vintages()
    elif args.date:
        build_vintage(args.date, rate_limit_delay=args.delay)
    else:
        build_all_vintages(
            start_origin=args.start,
            end_origin=args.end,
            rate_limit_delay=args.delay,
        )
