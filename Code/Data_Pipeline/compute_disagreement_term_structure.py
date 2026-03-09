"""Compute term structure of inflation expectation disagreement.

Extension: Disagreement across forecast horizons from SPF individual data.

SPF CPI Horizon Naming Convention (per Philadelphia Fed):
- CPI1 = Q-1 (previous quarter, REALIZED - not a forecast, zero disagreement)
- CPI2 = Q+0 (nowcast for current quarter)
- CPI3 = Q+1 (1 quarter ahead)
- CPI4 = Q+2 (2 quarters ahead)
- CPI5 = Q+3 (3 quarters ahead)
- CPI6 = Q+4 (4 quarters ahead = 1 YEAR)
- CPI10 = 10-year average inflation

Key finding: Disagreement varies across horizons:
- CPI1 (Q-1): ~0.00 IQR (realized data, no disagreement)
- CPI2-CPI6: Increasing/varying disagreement
- CPI10: Lower disagreement (anchored long-run expectations)

Phase 1: Disagreement at each horizon (10 new targets)
- spf_cpi1_iqr/std through spf_cpi5_iqr/std (excluding CPI6=1yr, CPI10=10yr which exist)

Phase 2: Disagreement slopes (30 new targets)
- slope = disagreement(short) - disagreement(long)
- 15 horizon pairs x 2 metrics (IQR, STD)

Output: Input/Data/processed/spf_disagreement_term_structure.csv

Usage:
    python -m Code.Data_Pipeline.compute_disagreement_term_structure
"""

import argparse
from pathlib import Path
from itertools import combinations

import pandas as pd

from .config import DATA_RAW, DATA_PROCESSED, TRAINING_SAMPLE_START, TRAINING_SAMPLE_END


# Horizon mapping: CPI variable -> horizon name (per Philadelphia Fed documentation)
# CPI1 = Q-1 (previous quarter, realized), CPI2 = Q+0 (nowcast), ..., CPI6 = Q+4 (1yr)
HORIZONS = {
    "CPI1": "prev",      # Q-1 Previous quarter (realized, NOT a forecast)
    "CPI2": "nowcast",   # Q+0 Current quarter (nowcast)
    "CPI3": "1q",        # Q+1 (1 quarter ahead)
    "CPI4": "2q",        # Q+2 (2 quarters ahead)
    "CPI5": "3q",        # Q+3 (3 quarters ahead)
    "CPI6": "1yr",       # Q+4 (4 quarters ahead = 1 year) - already exists as spf_1yr
    "CPI10": "10yr",     # 10-year average - already exists as spf_10yr
}

# Horizons that already have disagreement targets (skip in Phase 1)
EXISTING_HORIZONS = {"CPI6", "CPI10"}  # spf_1yr_iqr/std, spf_10yr_iqr/std

# Horizon pairs for slopes (Phase 2): short -> long
# Using horizons: nowcast, 1q, 2q, 3q, 1yr, 10yr (excluding CPI1=prev=realized)
SLOPE_HORIZONS = ["CPI2", "CPI3", "CPI4", "CPI5", "CPI6", "CPI10"]


def load_spf_individual_all_horizons(data_dir: Path = None) -> pd.DataFrame:
    """Load individual SPF forecasts for all CPI horizons.

    Args:
        data_dir: Path to raw SPF data directory.

    Returns:
        DataFrame with columns: date, id, CPI1-CPI6, CPI10
    """
    if data_dir is None:
        data_dir = DATA_RAW / "surveys" / "spf"

    # Load CPI1-CPI6
    cpi_path = data_dir / "Individual_CPI.xlsx"
    if not cpi_path.exists():
        raise FileNotFoundError(f"SPF individual CPI data not found: {cpi_path}")

    df_cpi = pd.read_excel(cpi_path)

    # Load CPI10
    cpi10_path = data_dir / "Individual_CPI10.xlsx"
    if not cpi10_path.exists():
        raise FileNotFoundError(f"SPF individual CPI10 data not found: {cpi10_path}")

    df_cpi10 = pd.read_excel(cpi10_path)

    # Merge on YEAR, QUARTER, ID
    df = df_cpi.merge(df_cpi10[["YEAR", "QUARTER", "ID", "CPI10"]],
                      on=["YEAR", "QUARTER", "ID"],
                      how="outer")

    # Create date (end of quarter)
    df["date"] = pd.to_datetime(
        df["YEAR"].astype(str) + "-Q" + df["QUARTER"].astype(str)
    ) + pd.offsets.QuarterEnd(0)

    # Keep only relevant columns
    cols = ["date", "ID", "CPI1", "CPI2", "CPI3", "CPI4", "CPI5", "CPI6", "CPI10"]
    df = df[cols].copy()
    df = df.rename(columns={"ID": "id"})

    return df


def compute_horizon_disagreement(
    spf_individual: pd.DataFrame,
    sample_start: str = TRAINING_SAMPLE_START,
    sample_end: str = TRAINING_SAMPLE_END,
) -> pd.DataFrame:
    """Compute IQR and STD at each horizon.

    Phase 1: Creates 10 new targets (5 horizons x 2 metrics).
    Excludes CPI6 (1yr) and CPI10 (10yr) which already exist as spf_1yr/spf_10yr.

    Args:
        spf_individual: DataFrame with individual forecasts.
        sample_start: Start date for sample.
        sample_end: End date for sample.

    Returns:
        DataFrame with disagreement measures at each horizon.
    """
    # Filter to sample period
    start = pd.Timestamp(sample_start)
    end = pd.Timestamp(sample_end)
    df = spf_individual[(spf_individual["date"] >= start) &
                        (spf_individual["date"] <= end)].copy()

    result = pd.DataFrame()
    result["date"] = df["date"].drop_duplicates().sort_values().reset_index(drop=True)

    # Process each horizon
    for cpi_var in ["CPI1", "CPI2", "CPI3", "CPI4", "CPI5", "CPI6", "CPI10"]:
        horizon_name = HORIZONS[cpi_var]

        # Compute statistics by quarter
        grouped = df.groupby("date")[cpi_var]

        iqr = grouped.apply(lambda x: x.quantile(0.75) - x.quantile(0.25))
        std = grouped.std()

        # Column naming: spf_{horizon}_iqr, spf_{horizon}_std
        # For CPI6 and CPI10, use existing naming convention (spf_1yr, spf_10yr)
        if cpi_var == "CPI6":
            col_prefix = "spf_1yr"
        elif cpi_var == "CPI10":
            col_prefix = "spf_10yr"
        else:
            col_prefix = f"spf_{cpi_var.lower()}"

        # Only add if not already existing
        if cpi_var not in EXISTING_HORIZONS:
            result = result.merge(
                pd.DataFrame({
                    "date": iqr.index,
                    f"{col_prefix}_iqr": iqr.values,
                    f"{col_prefix}_std": std.values,
                }),
                on="date",
                how="left"
            )
        else:
            # Still compute for slopes, but store with internal names
            result = result.merge(
                pd.DataFrame({
                    "date": iqr.index,
                    f"_internal_{cpi_var.lower()}_iqr": iqr.values,
                    f"_internal_{cpi_var.lower()}_std": std.values,
                }),
                on="date",
                how="left"
            )

    return result


def compute_disagreement_slopes(
    disagreement: pd.DataFrame,
) -> pd.DataFrame:
    """Compute all pairwise disagreement slopes.

    Phase 2: Creates 30 new targets (15 pairs x 2 metrics).

    Slope = disagreement(short) - disagreement(long)
    Positive slope = more disagreement at short horizon (well-anchored)

    Args:
        disagreement: DataFrame with disagreement at each horizon.

    Returns:
        DataFrame with slope columns added.
    """
    result = disagreement.copy()

    # Build column name mapping (CPI var -> (column prefix, horizon name for slope))
    # CPI2=nowcast(Q+0), CPI3=1q(Q+1), CPI4=2q(Q+2), CPI5=3q(Q+3), CPI6=1yr(Q+4), CPI10=10yr
    col_map = {
        "CPI2": ("spf_cpi2", "nowcast"),
        "CPI3": ("spf_cpi3", "1q"),
        "CPI4": ("spf_cpi4", "2q"),
        "CPI5": ("spf_cpi5", "3q"),
        "CPI6": ("_internal_cpi6", "1yr"),  # Use internal name, existing target
        "CPI10": ("_internal_cpi10", "10yr"),  # Use internal name, existing target
    }

    # Compute all pairwise slopes
    for (short_cpi, long_cpi) in combinations(SLOPE_HORIZONS, 2):
        short_prefix, short_name = col_map[short_cpi]
        long_prefix, long_name = col_map[long_cpi]

        for metric in ["iqr", "std"]:
            short_col = f"{short_prefix}_{metric}"
            long_col = f"{long_prefix}_{metric}"

            slope_col = f"spf_disag_slope_{short_name}_{long_name}_{metric}"

            if short_col in result.columns and long_col in result.columns:
                result[slope_col] = result[short_col] - result[long_col]

    # Drop internal columns (used only for slope computation)
    internal_cols = [c for c in result.columns if c.startswith("_internal_")]
    result = result.drop(columns=internal_cols)

    return result


def main():
    """Compute term structure of disagreement and save to CSV."""
    parser = argparse.ArgumentParser(
        description="Compute SPF disagreement term structure"
    )
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (default: Input/Data/processed)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Print progress")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else DATA_PROCESSED
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.verbose:
        print("Loading SPF individual data...")

    # Load data
    spf_individual = load_spf_individual_all_horizons()

    if args.verbose:
        print(f"  Loaded {len(spf_individual)} individual forecasts")
        print(f"  Date range: {spf_individual['date'].min()} to {spf_individual['date'].max()}")

    # Phase 1: Compute disagreement at each horizon
    if args.verbose:
        print("\nPhase 1: Computing disagreement at each horizon...")

    disagreement = compute_horizon_disagreement(spf_individual)

    if args.verbose:
        new_cols = [c for c in disagreement.columns
                    if c.startswith("spf_cpi") and not c.startswith("_")]
        print(f"  Created {len(new_cols)} new columns: {new_cols}")

    # Phase 2: Compute disagreement slopes
    if args.verbose:
        print("\nPhase 2: Computing disagreement slopes...")

    result = compute_disagreement_slopes(disagreement)

    if args.verbose:
        slope_cols = [c for c in result.columns if "slope" in c]
        print(f"  Created {len(slope_cols)} slope columns")

    # Summary statistics
    if args.verbose:
        print("\nSummary statistics (mean disagreement by horizon):")
        for col in sorted(result.columns):
            if col != "date" and not col.startswith("_"):
                mean_val = result[col].mean()
                if "iqr" in col and "slope" not in col:
                    print(f"  {col}: {mean_val:.2f}")

    # Save
    output_path = output_dir / "spf_disagreement_term_structure.csv"
    result.to_csv(output_path, index=False)

    if args.verbose:
        print(f"\nSaved to {output_path}")
        print(f"  Shape: {result.shape}")
        print(f"  Columns: {len(result.columns) - 1} targets + date")

    return result


if __name__ == "__main__":
    main()
