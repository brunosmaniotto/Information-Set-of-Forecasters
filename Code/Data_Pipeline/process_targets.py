"""Process survey expectation targets from raw files.

All survey data requires manual download from source:
- Michigan 1yr, 5yr: University of Michigan Surveys of Consumers
- SPF 1yr, 10yr: Philadelphia Fed Survey of Professional Forecasters

Processes:
- Michigan 1yr: from michigan_inflation_expectations.xls (or FRED MICH if downloaded)
- Michigan 5yr: from michigan_inflation_expectations.xls
- SPF 1yr (4Q ahead): from spf_cpi_mean_median.csv
- SPF 10yr: from spf10years.xlsx
- SPF disagreement (IQR, STD): from individual forecasts

Output: Input/Data/processed/survey_levels.csv
"""

from pathlib import Path
from typing import Optional

import pandas as pd

from .config import DATA_RAW, DATA_PROCESSED, TRAINING_SAMPLE_START, TRAINING_SAMPLE_END


def _month_to_num(month_str: str) -> Optional[int]:
    """Convert month name to number."""
    months = {
        "January": 1, "February": 2, "March": 3, "April": 4,
        "May": 5, "June": 6, "July": 7, "August": 8,
        "September": 9, "October": 10, "November": 11, "December": 12,
    }
    return months.get(str(month_str).strip())


def load_michigan_1yr(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load Michigan 1-year expectations from manual download.

    Looks for data in:
    1. surveys/michigan/michigan_1yr_median.csv (preferred)
    2. surveys/michigan/michigan_inflation_expectations.xls (same file as 5yr)

    Args:
        data_dir: Path to raw data directory.

    Returns:
        DataFrame with date and michigan_1yr columns.
    """
    if data_dir is None:
        data_dir = DATA_RAW

    michigan_dir = data_dir / "surveys" / "michigan"

    # Try CSV first (preferred format)
    csv_path = michigan_dir / "michigan_1yr_median.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path, parse_dates=["date"])
        if "michigan_1yr" in df.columns:
            df = df[["date", "michigan_1yr"]].dropna()
            print(f"  Michigan 1yr: {len(df)} obs ({df['date'].min().year}-{df['date'].max().year})")
            return df

    # Fall back to XLS file (same as 5yr data)
    xls_path = michigan_dir / "michigan_inflation_expectations.xls"
    if not xls_path.exists():
        print(f"  Michigan 1yr: File not found. Download from University of Michigan.")
        return pd.DataFrame(columns=["date", "michigan_1yr"])

    try:
        df = pd.read_excel(xls_path, header=None)
    except Exception as e:
        print(f"  Michigan 1yr: Error reading file - {e}")
        return pd.DataFrame(columns=["date", "michigan_1yr"])

    # Find the header row (contains "NEXT YEAR" or "NEXT 5 YEARS")
    header_row = None
    for i, row in df.iterrows():
        row_str = " ".join(str(v) for v in row.values)
        if "NEXT YEAR" in row_str.upper() or "NEXT 5 YEARS" in row_str.upper():
            header_row = i
            break

    if header_row is None:
        print("  Michigan 1yr: Could not find header row")
        return pd.DataFrame(columns=["date", "michigan_1yr"])

    # Parse data starting after header - column 2 is "NEXT YEAR"
    data_rows = []
    for i in range(header_row + 2, len(df)):
        row = df.iloc[i]
        month = row.iloc[0]
        year = row.iloc[1]
        val_1yr = row.iloc[2] if len(row) > 2 else None  # "NEXT YEAR" column

        if pd.notna(year) and pd.notna(month):
            try:
                month_num = _month_to_num(month)
                if month_num is None:
                    continue
                date = pd.Timestamp(year=int(year), month=month_num, day=1)
                if pd.notna(val_1yr):
                    data_rows.append({"date": date, "michigan_1yr": float(val_1yr)})
            except (ValueError, TypeError):
                continue

    df_out = pd.DataFrame(data_rows)
    if len(df_out) > 0:
        print(f"  Michigan 1yr: {len(df_out)} obs ({df_out['date'].min().year}-{df_out['date'].max().year})")
    else:
        print("  Michigan 1yr: No data parsed")
    return df_out


def load_michigan_5yr(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load Michigan 5-year expectations from manual download.

    Args:
        data_dir: Path to raw data directory.

    Returns:
        DataFrame with date and michigan_5yr columns.
    """
    if data_dir is None:
        data_dir = DATA_RAW

    path = data_dir / "surveys" / "michigan" / "michigan_inflation_expectations.xls"
    if not path.exists():
        print(f"  Michigan 5yr: File not found ({path})")
        return pd.DataFrame(columns=["date", "michigan_5yr"])

    try:
        df = pd.read_excel(path, header=None)
    except Exception as e:
        print(f"  Michigan 5yr: Error reading file - {e}")
        return pd.DataFrame(columns=["date", "michigan_5yr"])

    # Find the header row (contains "NEXT YEAR" or "NEXT 5 YEARS")
    header_row = None
    for i, row in df.iterrows():
        row_str = " ".join(str(v) for v in row.values)
        if "NEXT YEAR" in row_str.upper() or "NEXT 5 YEARS" in row_str.upper():
            header_row = i
            break

    if header_row is None:
        print("  Michigan 5yr: Could not find header row")
        return pd.DataFrame(columns=["date", "michigan_5yr"])

    # Parse data starting after header
    data_rows = []
    for i in range(header_row + 2, len(df)):
        row = df.iloc[i]
        month = row.iloc[0]
        year = row.iloc[1]
        val_5yr = row.iloc[3] if len(row) > 3 else None  # "NEXT 5 YEARS" column

        if pd.notna(year) and pd.notna(month):
            try:
                month_num = _month_to_num(month)
                if month_num is None:
                    continue
                date = pd.Timestamp(year=int(year), month=month_num, day=1)
                if pd.notna(val_5yr):
                    data_rows.append({"date": date, "michigan_5yr": float(val_5yr)})
            except (ValueError, TypeError):
                continue

    df_out = pd.DataFrame(data_rows)
    if len(df_out) > 0:
        print(f"  Michigan 5yr: {len(df_out)} obs ({df_out['date'].min().year}-{df_out['date'].max().year})")
    else:
        print("  Michigan 5yr: No data parsed")
    return df_out


def load_spf_1yr(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load SPF 4-quarter ahead (1-year) expectations.

    Args:
        data_dir: Path to raw data directory.

    Returns:
        DataFrame with date and spf_1yr columns.
    """
    if data_dir is None:
        data_dir = DATA_RAW

    path = data_dir / "surveys" / "spf" / "spf_cpi_mean_median.csv"
    if not path.exists():
        print(f"  SPF 1yr: File not found ({path})")
        return pd.DataFrame(columns=["date", "spf_1yr"])

    df = pd.read_csv(path)

    # SPF format has YEAR, QUARTER columns
    if "YEAR" not in df.columns or "QUARTER" not in df.columns:
        print("  SPF 1yr: Missing YEAR/QUARTER columns")
        return pd.DataFrame(columns=["date", "spf_1yr"])

    df["date"] = pd.to_datetime(
        df["YEAR"].astype(str) + "-Q" + df["QUARTER"].astype(str)
    )

    # Find CPI6 column (4-quarter ahead = 1yr forecast)
    # Per Philadelphia Fed: CPI1=Q-1(realized), CPI2=Q+0, CPI3=Q+1, CPI4=Q+2, CPI5=Q+3, CPI6=Q+4(1yr)
    cpi6_cols = [c for c in df.columns if "CPI6" in c.upper()]
    if not cpi6_cols:
        print("  SPF 1yr: No CPI6 column found")
        return pd.DataFrame(columns=["date", "spf_1yr"])

    # Prefer mean if available
    mean_cols = [c for c in cpi6_cols if "mean" in c.lower()]
    col = mean_cols[0] if mean_cols else cpi6_cols[0]

    df_out = df[["date", col]].rename(columns={col: "spf_1yr"}).dropna()
    print(f"  SPF 1yr: {len(df_out)} obs ({df_out['date'].min().year}-{df_out['date'].max().year})")
    return df_out


def load_spf_10yr(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load SPF 10-year expectations.

    Args:
        data_dir: Path to raw data directory.

    Returns:
        DataFrame with date and spf_10yr columns.
    """
    if data_dir is None:
        data_dir = DATA_RAW

    path = data_dir / "surveys" / "spf" / "spf10years.xlsx"
    if not path.exists():
        print(f"  SPF 10yr: File not found ({path})")
        return pd.DataFrame(columns=["date", "spf_10yr"])

    try:
        df = pd.read_excel(path)
    except Exception as e:
        print(f"  SPF 10yr: Error reading file - {e}")
        return pd.DataFrame(columns=["date", "spf_10yr"])

    if "YEAR" not in df.columns or "QUARTER" not in df.columns:
        print("  SPF 10yr: Missing YEAR/QUARTER columns")
        return pd.DataFrame(columns=["date", "spf_10yr"])

    df["date"] = pd.to_datetime(
        df["YEAR"].astype(str) + "-Q" + df["QUARTER"].astype(str)
    )

    # Find the 10-year CPI column
    cpi_cols = [c for c in df.columns if "CPI" in c.upper() or "INFLATION" in c.upper()]
    if not cpi_cols:
        print("  SPF 10yr: No CPI column found")
        return pd.DataFrame(columns=["date", "spf_10yr"])

    # The file holds INFPGDP1YR, INFCPI1YR and INFCPI10YR. Taking the first
    # column with "CPI" in its name returned the one-year forecast under the
    # ten-year label, so the ten-year column is asked for by name.
    ten_year = [c for c in cpi_cols if "10YR" in c.upper()]
    col = ten_year[0] if ten_year else cpi_cols[0]
    df_out = df[["date", col]].rename(columns={col: "spf_10yr"}).dropna()
    print(f"  SPF 10yr: {len(df_out)} obs ({df_out['date'].min().year}-{df_out['date'].max().year})")
    return df_out


def compute_spf_disagreement(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Compute SPF disagreement (IQR and STD) from individual forecasts.

    Args:
        data_dir: Path to raw data directory.

    Returns:
        DataFrame with date, spf_iqr, spf_std columns.
    """
    if data_dir is None:
        data_dir = DATA_RAW

    path = data_dir / "surveys" / "spf" / "spf_cpi_individual.csv"
    if not path.exists():
        print(f"  SPF Disagreement: File not found ({path})")
        return pd.DataFrame(columns=["date", "spf_iqr", "spf_std"])

    df = pd.read_csv(path)

    if "YEAR" not in df.columns or "QUARTER" not in df.columns:
        print("  SPF Disagreement: Missing YEAR/QUARTER columns")
        return pd.DataFrame(columns=["date", "spf_iqr", "spf_std"])

    # Find CPI6 column (1yr ahead = Q+4)
    # Per Philadelphia Fed: CPI1=Q-1(realized), CPI2=Q+0, CPI3=Q+1, CPI4=Q+2, CPI5=Q+3, CPI6=Q+4(1yr)
    cpi6_cols = [c for c in df.columns if c.upper() == "CPI6"]
    if not cpi6_cols:
        cpi6_cols = [c for c in df.columns if "CPI" in c.upper() and "6" in c]
    if not cpi6_cols:
        print("  SPF Disagreement: No CPI6 column found")
        return pd.DataFrame(columns=["date", "spf_iqr", "spf_std"])

    col = cpi6_cols[0]

    # Group by quarter and compute disagreement
    grouped = df.groupby(["YEAR", "QUARTER"])[col]

    disagreement = pd.DataFrame({
        "year": df.groupby(["YEAR", "QUARTER"])["YEAR"].first(),
        "quarter": df.groupby(["YEAR", "QUARTER"])["QUARTER"].first(),
        "spf_iqr": grouped.quantile(0.75) - grouped.quantile(0.25),
        "spf_std": grouped.std(),
    }).reset_index(drop=True)

    disagreement["date"] = pd.to_datetime(
        disagreement["year"].astype(str) + "-Q" + disagreement["quarter"].astype(str)
    )

    df_out = disagreement[["date", "spf_iqr", "spf_std"]].dropna()
    print(f"  SPF IQR/STD: {len(df_out)} obs ({df_out['date'].min().year}-{df_out['date'].max().year})")
    return df_out


def process_all_targets(
    data_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Process all survey targets and save combined file.

    Args:
        data_dir: Path to raw data directory.
        output_dir: Path to save processed data.
        verbose: Whether to print progress.

    Returns:
        DataFrame with all survey levels.
    """
    if data_dir is None:
        data_dir = DATA_RAW
    if output_dir is None:
        output_dir = DATA_PROCESSED

    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("PROCESSING SURVEY LEVELS")
        print("=" * 60)
        print("\nLoading targets...")

    # Load all targets
    michigan_1yr = load_michigan_1yr(data_dir)
    michigan_5yr = load_michigan_5yr(data_dir)
    spf_1yr = load_spf_1yr(data_dir)
    spf_10yr = load_spf_10yr(data_dir)
    spf_disagree = compute_spf_disagreement(data_dir)

    # Merge all on date
    if verbose:
        print("\nMerging targets...")

    # Start with a date range covering all possible dates
    all_dates = set()
    for df in [michigan_1yr, michigan_5yr, spf_1yr, spf_10yr, spf_disagree]:
        if not df.empty:
            all_dates.update(df["date"].tolist())

    if not all_dates:
        if verbose:
            print("No data found!")
        return pd.DataFrame()

    targets = pd.DataFrame({"date": sorted(all_dates)})

    for df in [michigan_1yr, michigan_5yr, spf_1yr, spf_10yr, spf_disagree]:
        if not df.empty:
            targets = targets.merge(df, on="date", how="left")

    targets = targets.sort_values("date").reset_index(drop=True)

    # Convert to quarterly (last value of quarter)
    targets["date"] = pd.to_datetime(targets["date"])
    targets = targets.set_index("date")
    targets = targets.resample("QE").last().reset_index()

    # Filter to training sample (1992Q1 to 2024Q4)
    targets = targets[
        (targets["date"] >= TRAINING_SAMPLE_START) &
        (targets["date"] <= TRAINING_SAMPLE_END)
    ]

    # Save
    path = output_dir / "survey_levels.csv"
    targets.to_csv(path, index=False)

    if verbose:
        print(f"\nSaved: {path}")
        print(f"Shape: {targets.shape}")
        print(f"Columns: {targets.columns.tolist()}")
        print(f"Date range: {targets['date'].min()} to {targets['date'].max()}")
        print("\nMissing values:")
        for col in targets.columns:
            if col != "date":
                missing = targets[col].isna().sum()
                print(f"  {col}: {missing}/{len(targets)} ({100*missing/len(targets):.1f}%)")
        print("\n" + "=" * 60)
        print("PROCESSING COMPLETE")
        print("=" * 60)

    return targets


if __name__ == "__main__":
    process_all_targets()
