"""Compute inter-survey heterogeneity measures.

Inter-survey heterogeneity = Survey_A - Survey_B

This captures differences between forecaster types (household vs professional)
and term structure effects (short vs long horizon).

Includes:
- Level heterogeneity (expectation differences)
- Error heterogeneity (forecast error differences)
- Gap heterogeneity (rationality gap differences)
- Disagreement heterogeneity (IQR/STD differences) [NEW]

Output: Input/Data/processed/intersurvey_heterogeneity.csv
"""

from pathlib import Path
from typing import Optional

import pandas as pd

from .config import DATA_PROCESSED


def load_survey_levels(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load survey expectation levels."""
    if data_dir is None:
        data_dir = DATA_PROCESSED
    path = data_dir / "survey_levels.csv"
    return pd.read_csv(path, parse_dates=["date"])


def load_survey_errors(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load survey forecast errors."""
    if data_dir is None:
        data_dir = DATA_PROCESSED
    path = data_dir / "survey_errors.csv"
    return pd.read_csv(path, parse_dates=["date"])


def compute_level_heterogeneity(levels: pd.DataFrame) -> pd.DataFrame:
    """Compute inter-survey heterogeneity for expectation levels.

    Targets:
    - household_vs_professional_1yr: michigan_1yr - spf_1yr
    - household_vs_professional_long: michigan_5yr - spf_10yr
    - term_structure_household: michigan_5yr - michigan_1yr
    - term_structure_professional: spf_10yr - spf_1yr
    """
    df = levels[["date"]].copy()

    # Household vs Professional
    if "michigan_1yr" in levels.columns and "spf_1yr" in levels.columns:
        df["household_vs_professional_1yr"] = levels["michigan_1yr"] - levels["spf_1yr"]

    if "michigan_5yr" in levels.columns and "spf_10yr" in levels.columns:
        df["household_vs_professional_long"] = levels["michigan_5yr"] - levels["spf_10yr"]

    # Term structure
    if "michigan_5yr" in levels.columns and "michigan_1yr" in levels.columns:
        df["term_structure_household"] = levels["michigan_5yr"] - levels["michigan_1yr"]

    if "spf_10yr" in levels.columns and "spf_1yr" in levels.columns:
        df["term_structure_professional"] = levels["spf_10yr"] - levels["spf_1yr"]

    return df


def compute_error_heterogeneity(errors: pd.DataFrame) -> pd.DataFrame:
    """Compute inter-survey heterogeneity for forecast errors.

    Targets:
    - error_diff_household_vs_professional_1yr: michigan_1yr_error - spf_1yr_error
    - error_diff_household_vs_professional_long: michigan_5yr_error - spf_10yr_error
    """
    df = errors[["date"]].copy()

    # Household vs Professional error differences
    if "michigan_1yr_error" in errors.columns and "spf_1yr_error" in errors.columns:
        df["error_diff_household_vs_professional_1yr"] = (
            errors["michigan_1yr_error"] - errors["spf_1yr_error"]
        )

    if "michigan_5yr_error" in errors.columns and "spf_10yr_error" in errors.columns:
        df["error_diff_household_vs_professional_long"] = (
            errors["michigan_5yr_error"] - errors["spf_10yr_error"]
        )

    return df


def compute_gap_heterogeneity(gaps: pd.DataFrame) -> pd.DataFrame:
    """Compute inter-survey heterogeneity for rationality gaps.

    Targets (6): Michigan_gap - SPF_gap for each benchmark × horizon
    Short horizon (1yr):
    - gap_diff_bvar_1yr: michigan_1yr_gap_bvar - spf_1yr_gap_bvar
    - gap_diff_pcbma_1yr: michigan_1yr_gap_pcbma - spf_1yr_gap_pcbma
    - gap_diff_oracle_1yr: michigan_1yr_gap_oracle - spf_1yr_gap_oracle
    Long horizon (5yr/10yr):
    - gap_diff_bvar_long: michigan_5yr_gap_bvar - spf_10yr_gap_bvar
    - gap_diff_pcbma_long: michigan_5yr_gap_pcbma - spf_10yr_gap_pcbma
    - gap_diff_oracle_long: michigan_5yr_gap_oracle - spf_10yr_gap_oracle
    """
    df = gaps[["date"]].copy()

    benchmarks = ["bvar", "pcbma", "oracle"]

    for benchmark in benchmarks:
        # Short horizon (1yr)
        mich_1yr = f"michigan_1yr_gap_{benchmark}"
        spf_1yr = f"spf_1yr_gap_{benchmark}"
        if mich_1yr in gaps.columns and spf_1yr in gaps.columns:
            df[f"gap_diff_{benchmark}_1yr"] = gaps[mich_1yr] - gaps[spf_1yr]

        # Long horizon (5yr vs 10yr)
        mich_5yr = f"michigan_5yr_gap_{benchmark}"
        spf_10yr = f"spf_10yr_gap_{benchmark}"
        if mich_5yr in gaps.columns and spf_10yr in gaps.columns:
            df[f"gap_diff_{benchmark}_long"] = gaps[mich_5yr] - gaps[spf_10yr]

    return df


def load_rationality_gaps(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load rationality gaps if available."""
    if data_dir is None:
        data_dir = DATA_PROCESSED
    path = data_dir / "rationality_gaps.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    return pd.DataFrame()


def load_disagreement_data(data_dir: Optional[Path] = None) -> tuple:
    """Load SPF and Michigan disagreement data."""
    if data_dir is None:
        data_dir = DATA_PROCESSED

    spf_path = data_dir / "spf_disagreement.csv"
    michigan_path = data_dir / "michigan_disagreement.csv"

    spf_disagree = pd.DataFrame()
    michigan_disagree = pd.DataFrame()

    if spf_path.exists():
        spf_disagree = pd.read_csv(spf_path, parse_dates=["date"])
    if michigan_path.exists():
        michigan_disagree = pd.read_csv(michigan_path, parse_dates=["date"])

    return spf_disagree, michigan_disagree


def compute_disagreement_heterogeneity(
    spf: pd.DataFrame,
    michigan: pd.DataFrame
) -> pd.DataFrame:
    """Compute cross-survey disagreement heterogeneity.

    Compares household (Michigan) vs professional (SPF) disagreement.

    Targets:
    - disagreement_ratio_1yr: Michigan 1yr IQR / SPF 1yr IQR
    - disagreement_diff_1yr: Michigan 1yr IQR - SPF 1yr IQR
    - disagreement_ratio_std_1yr: Michigan 1yr STD / SPF 1yr STD

    Note: Only 1-year comparison possible (SPF has no 10yr individual data).
    """
    if spf.empty or michigan.empty:
        return pd.DataFrame()

    # Merge on date
    merged = michigan.merge(spf, on="date", how="inner", suffixes=("_mich", "_spf"))

    if merged.empty:
        return pd.DataFrame()

    df = merged[["date"]].copy()

    # IQR comparison (1-year only - SPF doesn't have long-horizon individual data)
    if "michigan_1yr_iqr" in merged.columns and "spf_1yr_iqr" in merged.columns:
        # Ratio: how many times more do households disagree?
        df["disagreement_ratio_1yr"] = merged["michigan_1yr_iqr"] / merged["spf_1yr_iqr"]
        # Difference: absolute difference in IQR
        df["disagreement_diff_1yr"] = merged["michigan_1yr_iqr"] - merged["spf_1yr_iqr"]

    # STD comparison
    if "michigan_1yr_std" in merged.columns and "spf_1yr_std" in merged.columns:
        df["disagreement_ratio_std_1yr"] = merged["michigan_1yr_std"] / merged["spf_1yr_std"]
        df["disagreement_diff_std_1yr"] = merged["michigan_1yr_std"] - merged["spf_1yr_std"]

    return df


def compute_all_heterogeneity(
    data_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute all inter-survey heterogeneity measures.

    Includes:
    - Level heterogeneity (household vs professional, term structure)
    - Error heterogeneity (whose errors are bigger?)
    - Gap heterogeneity (whose gaps from benchmarks are bigger?)
    - Disagreement heterogeneity (whose forecasters disagree more?)

    Args:
        data_dir: Path to processed data.
        output_dir: Path to save results.
        verbose: Whether to print progress.

    Returns:
        DataFrame with all heterogeneity measures.
    """
    if data_dir is None:
        data_dir = DATA_PROCESSED
    if output_dir is None:
        output_dir = DATA_PROCESSED

    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("COMPUTING INTER-SURVEY HETEROGENEITY")
        print("=" * 60)

    # Load data
    if verbose:
        print("\nLoading data...")
    levels = load_survey_levels(data_dir)
    errors = load_survey_errors(data_dir)
    gaps = load_rationality_gaps(data_dir)
    spf_disagree, michigan_disagree = load_disagreement_data(data_dir)

    if verbose:
        print(f"  Survey levels: {levels.shape}")
        print(f"  Survey errors: {errors.shape}")
        print(f"  Rationality gaps: {gaps.shape if not gaps.empty else 'not available'}")
        print(f"  SPF disagreement: {spf_disagree.shape if not spf_disagree.empty else 'not available'}")
        print(f"  Michigan disagreement: {michigan_disagree.shape if not michigan_disagree.empty else 'not available'}")

    # Compute heterogeneity measures
    if verbose:
        print("\nComputing level heterogeneity...")
    level_het = compute_level_heterogeneity(levels)

    if verbose:
        print("\nComputing error heterogeneity...")
    error_het = compute_error_heterogeneity(errors)

    # Merge level and error heterogeneity
    result = level_het.merge(error_het, on="date", how="outer")

    # Add gap heterogeneity if gaps are available
    if not gaps.empty:
        if verbose:
            print("\nComputing gap heterogeneity...")
        gap_het = compute_gap_heterogeneity(gaps)
        result = result.merge(gap_het, on="date", how="outer")

    # Add disagreement heterogeneity if both surveys available
    if not spf_disagree.empty and not michigan_disagree.empty:
        if verbose:
            print("\nComputing disagreement heterogeneity...")
        disagree_het = compute_disagreement_heterogeneity(spf_disagree, michigan_disagree)
        if not disagree_het.empty:
            result = result.merge(disagree_het, on="date", how="outer")

    result = result.sort_values("date").reset_index(drop=True)

    # Save
    path = output_dir / "intersurvey_heterogeneity.csv"
    result.to_csv(path, index=False)

    if verbose:
        print(f"\nSaved: {path}")
        print(f"Shape: {result.shape}")
        print(f"Date range: {result['date'].min()} to {result['date'].max()}")

        # Summary statistics
        print("\nHeterogeneity summary (mean, std):")
        for col in result.columns:
            if col != "date":
                mean = result[col].mean()
                std = result[col].std()
                n = result[col].notna().sum()
                print(f"  {col}: mean={mean:.2f}, std={std:.2f}, n={n}")

        print("\n" + "=" * 60)
        print("COMPUTATION COMPLETE")
        print("=" * 60)

    return result


if __name__ == "__main__":
    compute_all_heterogeneity()
