"""Compute 31 New Targets for Extended Analysis.

This module computes additional survey expectation targets:
- Section A: Revisions (4 targets)
- Section B: Expected Changes (4 targets)
- Section C: SPF Term Structure Slopes (15 targets)
- Section D: Michigan Term Structure Slope (1 target)
- Section E: SPF 10yr Disagreement (7 targets)

Total: 31 new targets
"""

import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def load_survey_levels(data_dir: Path) -> pd.DataFrame:
    """Load survey levels data."""
    path = data_dir / "processed" / "survey_levels.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    df["quarter"] = pd.PeriodIndex(df["date"], freq="Q")
    return df


def load_realized_inflation(data_dir: Path) -> pd.DataFrame:
    """Load and compute realized CPI YoY inflation.

    Uses CPI headline from raw actuals and computes year-over-year change.
    """
    # Load raw CPI data
    path = data_dir / "raw" / "actuals" / "realized_inflation.csv"
    df = pd.read_csv(path, parse_dates=["date"])

    # Compute YoY inflation from monthly CPI headline
    df = df[["date", "cpi_headline"]].dropna()
    df = df.sort_values("date")

    # Compute YoY change (12-month change)
    df["cpi_headline_yoy"] = df["cpi_headline"].pct_change(12) * 100

    # Resample to quarterly (end of quarter)
    df = df.set_index("date")
    df_quarterly = df["cpi_headline_yoy"].resample("QE").last().reset_index()
    df_quarterly["quarter"] = pd.PeriodIndex(df_quarterly["date"], freq="Q")

    return df_quarterly[["quarter", "cpi_headline_yoy"]]


def load_spf_microdata(data_dir: Path) -> pd.DataFrame:
    """Load SPF individual CPI forecasts."""
    path = data_dir / "raw" / "surveys" / "spf" / "spf_cpi_individual.csv"
    df = pd.read_csv(path)

    # Create quarter period
    df["quarter"] = pd.PeriodIndex(
        df["YEAR"].astype(str) + "Q" + df["QUARTER"].astype(str), freq="Q"
    )

    return df


def load_spf_10yr_microdata(data_dir: Path) -> pd.DataFrame:
    """Load SPF individual 10-year CPI forecasts."""
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)

    path = data_dir / "raw" / "surveys" / "spf" / "Individual_CPI10.xlsx"
    df = pd.read_excel(path)

    # Create quarter period
    df["quarter"] = pd.PeriodIndex(
        df["YEAR"].astype(int).astype(str) + "Q" + df["QUARTER"].astype(int).astype(str),
        freq="Q"
    )

    return df


def load_benchmark_forecasts(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load benchmark forecast files (ML Oracle, PC-BMA, BVAR)."""
    benchmarks = {}

    # ML Oracle
    oracle_path = data_dir / "benchmarks" / "ml_oracle_forecasts.csv"
    if oracle_path.exists():
        df = pd.read_csv(oracle_path, parse_dates=["date"])
        df["quarter"] = pd.PeriodIndex(df["date"], freq="Q")
        benchmarks["oracle"] = df

    # PC-BMA
    pcbma_path = data_dir / "benchmarks" / "pcbma_forecasts.csv"
    if pcbma_path.exists():
        df = pd.read_csv(pcbma_path, parse_dates=["date"])
        df["quarter"] = pd.PeriodIndex(df["date"], freq="Q")
        benchmarks["pcbma"] = df

    # BVAR
    bvar_path = data_dir / "benchmarks" / "bvar_forecasts.csv"
    if bvar_path.exists():
        df = pd.read_csv(bvar_path)
        # BVAR has different format - forecast_origin column
        if "forecast_origin" in df.columns:
            df["quarter"] = pd.PeriodIndex(df["forecast_origin"], freq="Q")
        benchmarks["bvar"] = df

    return benchmarks


def compute_revisions(survey_levels: pd.DataFrame) -> pd.DataFrame:
    """Compute Section A: Forecast Revisions (4 targets).

    Definition: revision_t = F_t - F_{t-1}

    Prepends 1991Q4 survey levels so diff(1) can compute the 1992Q1 revision,
    yielding 132 observations instead of 131.
    Source: Michigan Dec 1991 (michigan_inflation_expectations.xls),
            SPF 1991Q4 (spf_cpi_mean_median.csv CPI6_median, spf10years.xlsx INFCPI1YR)
    """
    df = survey_levels.copy()

    # Prepend 1991Q4 levels so diff(1) can compute the 1992Q1 revision
    q4_1991 = pd.DataFrame({
        "quarter": [pd.Period("1991Q4", freq="Q")],
        "michigan_1yr": [2.7],
        "michigan_5yr": [3.8],
        "spf_1yr": [3.5],
        "spf_10yr": [3.55],
    })

    # Only prepend columns that exist in survey_levels
    common_cols = ["quarter"] + [c for c in q4_1991.columns if c in df.columns and c != "quarter"]
    df = pd.concat([q4_1991[common_cols], df], ignore_index=True)

    revisions = pd.DataFrame({"quarter": df["quarter"]})

    for survey in ["michigan_1yr", "michigan_5yr", "spf_1yr", "spf_10yr"]:
        if survey in df.columns:
            revisions[f"{survey}_revision"] = df[survey].diff(1)

    # Drop the prepended 1991Q4 row
    revisions = revisions[revisions["quarter"] >= "1992Q1"].reset_index(drop=True)

    return revisions


def compute_expected_changes(
    survey_levels: pd.DataFrame,
    realized_inflation: pd.DataFrame,
) -> pd.DataFrame:
    """Compute Section B: Expected Changes (4 targets).

    Definition: expected_change_t = E_t[π_{t+h}] - π_t
    Uses contemporaneous realized inflation.
    """
    # Merge survey levels with realized inflation
    df = survey_levels.merge(realized_inflation, on="quarter", how="inner")

    expected_changes = pd.DataFrame({"quarter": df["quarter"]})

    for survey in ["michigan_1yr", "michigan_5yr", "spf_1yr", "spf_10yr"]:
        expected_changes[f"{survey}_expected_change"] = (
            df[survey] - df["cpi_headline_yoy"]
        )

    return expected_changes


def compute_spf_slopes(spf_micro: pd.DataFrame, spf_10yr_micro: pd.DataFrame) -> pd.DataFrame:
    """Compute Section C: SPF Term Structure Slopes (15 targets).

    Definition: slope = short_horizon - long_horizon
    - Positive slope = expect inflation to fall
    - Negative slope = expect inflation to rise

    SPF Horizon Mapping (per Philadelphia Fed documentation):
    - CPI2: Q+0 nowcast (spf_nowcast)
    - CPI3: Q+1, 1 quarter ahead (spf_1q)
    - CPI4: Q+2, 2 quarters ahead (spf_2q)
    - CPI5: Q+3, 3 quarters ahead (spf_3q)
    - CPI6: Q+4, 4 quarters ahead / 1yr (spf_1yr)
    - CPI10: 10yr average (spf_10yr)
    """
    # Aggregate individual forecasts to medians
    short_medians = spf_micro.groupby("quarter")[["CPI2", "CPI3", "CPI4", "CPI5", "CPI6"]].median()
    long_medians = spf_10yr_micro.groupby("quarter")["CPI10"].median()

    # Combine into single dataframe
    spf_medians = short_medians.join(long_medians, how="outer")
    spf_medians = spf_medians.reset_index()

    # Define horizon mapping (CPI variable -> horizon name)
    # Per Philadelphia Fed: CPI2=Q+0, CPI3=Q+1, CPI4=Q+2, CPI5=Q+3, CPI6=Q+4(1yr)
    horizons = {
        "nowcast": "CPI2",
        "1q": "CPI3",
        "2q": "CPI4",
        "3q": "CPI5",
        "1yr": "CPI6",
        "10yr": "CPI10",
    }
    horizon_list = ["nowcast", "1q", "2q", "3q", "1yr", "10yr"]

    # Compute all 15 slope combinations
    slopes = pd.DataFrame({"quarter": spf_medians["quarter"]})

    for i, short in enumerate(horizon_list):
        for long in horizon_list[i + 1:]:
            target_name = f"spf_slope_{short}_{long}"
            short_col = horizons[short]
            long_col = horizons[long]
            slopes[target_name] = spf_medians[short_col] - spf_medians[long_col]

    return slopes


def compute_michigan_slope(survey_levels: pd.DataFrame) -> pd.DataFrame:
    """Compute Section D: Michigan Term Structure Slope (1 target).

    Definition: michigan_slope_1yr_5yr = michigan_1yr - michigan_5yr
    """
    df = survey_levels.copy()

    slope = pd.DataFrame({
        "quarter": df["quarter"],
        "michigan_slope_1yr_5yr": df["michigan_1yr"] - df["michigan_5yr"],
    })

    return slope


def load_spf_10yr_disagreement(data_dir: Path) -> pd.DataFrame:
    """Load Section E: SPF 10yr Disagreement (7 targets) from existing files.

    These targets were pre-computed during the data pipeline setup:
    E1: Level Disagreement (2)
    - spf_10yr_iqr: IQR of CPI10 responses
    - spf_10yr_std: STD of CPI10 responses

    E2: Error Disagreement (2)
    - spf_error_10yr_iqr: IQR of individual forecast errors
    - spf_error_10yr_std: STD of individual forecast errors

    E3: Gap Disagreement (3)
    - spf_gap_{benchmark}_10yr_iqr: IQR of individual gaps vs benchmark
    """
    processed_dir = data_dir / "processed"

    # Load level and error disagreement from spf_10yr_disagreement.csv
    spf_10yr_path = processed_dir / "spf_10yr_disagreement.csv"
    df_main = pd.read_csv(spf_10yr_path, parse_dates=["date"])
    df_main["quarter"] = pd.PeriodIndex(df_main["date"], freq="Q")

    # Select target columns
    result = df_main[["quarter", "spf_10yr_iqr", "spf_10yr_std",
                       "spf_error_10yr_iqr", "spf_error_10yr_std"]].copy()

    # Load gap disagreement from separate files
    for benchmark in ["oracle", "pcbma", "bvar"]:
        gap_path = processed_dir / f"spf_gap_{benchmark}_10yr_disagreement.csv"
        if gap_path.exists():
            df_gap = pd.read_csv(gap_path, parse_dates=["date"])
            df_gap["quarter"] = pd.PeriodIndex(df_gap["date"], freq="Q")
            target_col = f"spf_gap_{benchmark}_10yr_iqr"
            if target_col in df_gap.columns:
                result = result.merge(
                    df_gap[["quarter", target_col]],
                    on="quarter",
                    how="outer"
                )

    return result


def get_benchmark_10yr_forecast(
    benchmarks: Dict[str, pd.DataFrame],
    benchmark_name: str,
) -> Optional[pd.DataFrame]:
    """Extract 10-year forecast from benchmark data."""
    if benchmark_name not in benchmarks:
        return None

    df = benchmarks[benchmark_name]

    # Filter for 10yr horizon if available
    if "horizon" in df.columns:
        # For ML Oracle and PC-BMA: horizon is in quarters (40 = 10yr)
        df_10yr = df[df["horizon"] == 40].copy()
        if len(df_10yr) > 0:
            return df_10yr[["quarter", "forecast"]]

    return None


def compile_all_new_targets(data_dir: Path) -> pd.DataFrame:
    """Compile all 31 new targets into a single DataFrame.

    Returns DataFrame with quarter as index and all targets as columns.
    """
    logger.info("Loading data sources...")

    # Load data
    survey_levels = load_survey_levels(data_dir)
    realized_inflation = load_realized_inflation(data_dir)
    spf_micro = load_spf_microdata(data_dir)
    spf_10yr_micro = load_spf_10yr_microdata(data_dir)
    benchmarks = load_benchmark_forecasts(data_dir)

    logger.info("Computing revisions...")
    revisions = compute_revisions(survey_levels)

    logger.info("Computing expected changes...")
    expected_changes = compute_expected_changes(survey_levels, realized_inflation)

    logger.info("Computing SPF slopes...")
    spf_slopes = compute_spf_slopes(spf_micro, spf_10yr_micro)

    logger.info("Computing Michigan slope...")
    michigan_slope = compute_michigan_slope(survey_levels)

    logger.info("Loading SPF 10yr disagreement (pre-computed)...")
    spf_10yr_disag = load_spf_10yr_disagreement(data_dir)

    # Merge all targets
    logger.info("Merging all targets...")
    all_targets = revisions.copy()

    for df in [expected_changes, spf_slopes, michigan_slope, spf_10yr_disag]:
        all_targets = all_targets.merge(df, on="quarter", how="outer")

    # Sort by quarter
    all_targets = all_targets.sort_values("quarter")

    # Filter to 1992Q1 onwards for consistency
    all_targets = all_targets[all_targets["quarter"] >= "1992Q1"]

    return all_targets


def save_targets(targets: pd.DataFrame, output_dir: Path) -> None:
    """Save targets to CSV files.

    Creates:
    - new_targets_all.csv: All 31 targets in one file
    - Individual files in targets/ subdirectory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Convert quarter to date for output
    targets_out = targets.copy()
    targets_out["date"] = targets_out["quarter"].dt.end_time.dt.date
    targets_out = targets_out.drop(columns=["quarter"])

    # Reorder columns with date first
    cols = ["date"] + [c for c in targets_out.columns if c != "date"]
    targets_out = targets_out[cols]

    # Filter to training sample period (1992Q1 - 2024Q4)
    targets_out["date"] = pd.to_datetime(targets_out["date"])
    targets_out = targets_out[
        (targets_out["date"] >= "1992-01-01") &
        (targets_out["date"] <= "2024-12-31")
    ]
    logger.info(f"Filtered to training sample: {len(targets_out)} observations")

    # Save all targets to single file
    all_path = output_dir / "new_targets_all.csv"
    targets_out.to_csv(all_path, index=False)
    logger.info(f"Saved all targets to {all_path}")

    # Save individual target files
    targets_dir = output_dir / "targets"
    targets_dir.mkdir(parents=True, exist_ok=True)

    for col in targets_out.columns:
        if col == "date":
            continue
        target_df = targets_out[["date", col]].dropna()
        target_path = targets_dir / f"{col}.csv"
        target_df.to_csv(target_path, index=False)

    logger.info(f"Saved {len(targets_out.columns) - 1} individual target files to {targets_dir}")


def main():
    """Main entry point."""
    import argparse

    parser = argparse.ArgumentParser(description="Compute 31 new targets")
    parser.add_argument(
        "--data-dir",
        type=str,
        default="Input/Data",
        help="Path to data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="Input/Data/processed",
        help="Path to output directory",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    logger.info("Computing 31 new targets...")
    targets = compile_all_new_targets(data_dir)

    # Summary
    logger.info(f"\nComputed {len(targets.columns) - 1} targets:")
    for col in sorted(targets.columns):
        if col != "quarter":
            n_valid = targets[col].notna().sum()
            logger.info(f"  {col}: {n_valid} observations")

    # Save
    save_targets(targets, output_dir)

    logger.info("\nDone!")


if __name__ == "__main__":
    main()
