"""Wave Manager for Main Forecasting Pipeline.

Manages the 125 SURVEY TARGETS for the main forecasting pipeline.
This pipeline predicts survey expectations using macro features.

Target Breakdown:
- Section 2: Levels & Errors (20 targets)
  - Levels (4), Errors (4), Revisions (4), Expected Changes (4), Expected Change Errors (4)
- Section 3: Rationality Gaps (16 targets)
  - Level Gaps (12), Expected Change Gaps (4)
- Section 4: Disagreement (33 targets)
  - Level Disagreement (8), Error Disagreement (8), Gap Disagreement (12), Inter-Survey (5)
- Section 5: Term Structure (16 targets)
  - Michigan Slope (1), SPF Slopes (15)
- Section 6: Term Structure of Disagreement (40 targets)
  - Disagreement at Each Horizon (10), Disagreement Slopes (30)

=============================================================================
WAVE STRUCTURE
=============================================================================

Wave 1 - Data Preparation (creates all 125 target data files):
  1.1: Download data (ALFRED vintages, surveys, actuals)
  1.2: Build features + imputation
  1.3: Compute survey targets (levels, errors, revisions)
  1.4: Compute disagreement (microdata, IQR/STD, term structure, inter-survey)
  1.5: Run benchmarks (PC-BMA, BVAR, ML Oracle for levels and delta)
  1.6: Benchmark-dependent targets (expected change targets, gaps, gap disagreement)

Wave 2 - Main Forecasting (125 targets):
  - Run 18 models on each target using full feature set
  - Expanding window CV with hyperparameter tuning

Wave 3 - Post-Forecasting Analysis (125 targets):
  - Interpretability (SHAP, LIME, permutation, PDP/ALE)
  - Statistical tests (DM, MCS)
  - Dynamics (TVP, memory, persistence)
  - Break detection (Bai-Perron, Qu-Perron)

Wave 4 - Private Information Tests (28 tests):
  - Survey Value Tests: Does survey add predictive value? (4 surveys × 3 benchmarks = 12)
  - Orthogonalized Tests: Does unexplained gap predict inflation? (4 surveys × 3 benchmarks = 12)
  - Cross-Survey Tests: Do SPF and Michigan have different info? (4)

Wave 5 - Factor Sufficiency Tests (8 tests):
  - Tests whether k factors predict as well as 200+ features
  - 4 survey levels + 4 errors

=============================================================================
WORKFLOW
=============================================================================

1. Run Wave 1 (data preparation):
   bash Code/Scripts/wave1_full.sh
   # Or: sbatch Code/Scripts/wave1_full.sh

2. Run Wave 2 (main forecasting):
   sbatch Code/Scripts/wave2_array.sh

3. Run Wave 3 (post-forecasting analysis):
   sbatch Code/Scripts/wave3_array.sh

4. Run Wave 4 (private info tests):
   sbatch Code/Scripts/wave4_private_info.sh

5. Run Wave 5 (factor sufficiency):
   sbatch Code/Scripts/wave5_factors.sh

Each wave checks for existing outputs and skips if data already exists.
"""

from dataclasses import dataclass
from typing import Dict, List, Set



@dataclass
class Target:
    """Target definition."""

    name: str
    section: int
    wave: int
    description: str = ""
    requires_benchmarks: bool = False  # True if needs benchmark files
    test_type: str = "forecast"  # "forecast" for Wave 2, "private_info" for Wave 3

    def __post_init__(self):
        pass


# All 125 survey targets
# Column names must match exactly what's in the processed data files
# Gap targets have requires_benchmarks=True (need ML Oracle/PCBMA/BVAR files)
ALL_TARGETS = [
    # =========================================================================
    # Section 2 - Levels & Errors (20 targets)
    # =========================================================================

    # --- Levels (4) - from survey_levels.csv ---
    Target("michigan_1yr", section=2, wave=2, description="Michigan 1yr expectations"),
    Target("michigan_5yr", section=2, wave=2, description="Michigan 5yr expectations"),
    Target("spf_1yr", section=2, wave=2, description="SPF 1yr expectations"),
    Target("spf_10yr", section=2, wave=2, description="SPF 10yr expectations"),

    # --- Errors (4) - from survey_errors.csv ---
    Target("michigan_1yr_error", section=2, wave=2, description="Michigan 1yr forecast error"),
    Target("michigan_5yr_error", section=2, wave=2, description="Michigan 5yr forecast error"),
    Target("spf_1yr_error", section=2, wave=2, description="SPF 1yr forecast error"),
    Target("spf_10yr_error", section=2, wave=2, description="SPF 10yr forecast error"),

    # --- Revisions (4) - from new_targets_all.csv ---
    Target("michigan_1yr_revision", section=2, wave=2,
           description="Michigan 1yr forecast revision (F_t - F_{t-1})"),
    Target("michigan_5yr_revision", section=2, wave=2,
           description="Michigan 5yr forecast revision"),
    Target("spf_1yr_revision", section=2, wave=2,
           description="SPF 1yr forecast revision"),
    Target("spf_10yr_revision", section=2, wave=2,
           description="SPF 10yr forecast revision"),

    # --- Expected Changes (4) - from new_targets_all.csv ---
    Target("michigan_1yr_expected_change", section=2, wave=2,
           description="Michigan 1yr expected change (E_t[pi_{t+h}] - pi_t)"),
    Target("michigan_5yr_expected_change", section=2, wave=2,
           description="Michigan 5yr expected change"),
    Target("spf_1yr_expected_change", section=2, wave=2,
           description="SPF 1yr expected change"),
    Target("spf_10yr_expected_change", section=2, wave=2,
           description="SPF 10yr expected change"),

    # --- Expected Change Errors (4) - from expected_change_targets.csv ---
    Target("michigan_1yr_expected_change_error", section=2, wave=2,
           description="Michigan 1yr expected change error"),
    Target("michigan_5yr_expected_change_error", section=2, wave=2,
           description="Michigan 5yr expected change error"),
    Target("spf_1yr_expected_change_error", section=2, wave=2,
           description="SPF 1yr expected change error"),
    Target("spf_10yr_expected_change_error", section=2, wave=2,
           description="SPF 10yr expected change error"),

    # =========================================================================
    # Section 3 - Rationality Gaps (16 targets)
    # =========================================================================

    # --- Level Gaps (12) - from rationality_gaps.csv ---
    Target("michigan_1yr_gap_oracle", section=3, wave=2, requires_benchmarks=True,
           description="Michigan 1yr gap vs ML Oracle"),
    Target("michigan_1yr_gap_pcbma", section=3, wave=2, requires_benchmarks=True,
           description="Michigan 1yr gap vs PC-BMA"),
    Target("michigan_1yr_gap_bvar", section=3, wave=2, requires_benchmarks=True,
           description="Michigan 1yr gap vs BVAR"),
    Target("michigan_5yr_gap_oracle", section=3, wave=2, requires_benchmarks=True,
           description="Michigan 5yr gap vs ML Oracle"),
    Target("michigan_5yr_gap_pcbma", section=3, wave=2, requires_benchmarks=True,
           description="Michigan 5yr gap vs PC-BMA"),
    Target("michigan_5yr_gap_bvar", section=3, wave=2, requires_benchmarks=True,
           description="Michigan 5yr gap vs BVAR"),
    Target("spf_1yr_gap_oracle", section=3, wave=2, requires_benchmarks=True,
           description="SPF 1yr gap vs ML Oracle"),
    Target("spf_1yr_gap_pcbma", section=3, wave=2, requires_benchmarks=True,
           description="SPF 1yr gap vs PC-BMA"),
    Target("spf_1yr_gap_bvar", section=3, wave=2, requires_benchmarks=True,
           description="SPF 1yr gap vs BVAR"),
    Target("spf_10yr_gap_oracle", section=3, wave=2, requires_benchmarks=True,
           description="SPF 10yr gap vs ML Oracle"),
    Target("spf_10yr_gap_pcbma", section=3, wave=2, requires_benchmarks=True,
           description="SPF 10yr gap vs PC-BMA"),
    Target("spf_10yr_gap_bvar", section=3, wave=2, requires_benchmarks=True,
           description="SPF 10yr gap vs BVAR"),

    # --- Expected Change Gaps (4) - from expected_change_targets.csv ---
    # Gap = E_t[Δπ_{t+h}]^survey - E_t[Δπ_{t+h}]^oracle
    Target("michigan_1yr_expected_change_gap_oracle", section=3, wave=2, requires_benchmarks=True,
           description="Michigan 1yr expected change gap vs Oracle"),
    Target("michigan_5yr_expected_change_gap_oracle", section=3, wave=2, requires_benchmarks=True,
           description="Michigan 5yr expected change gap vs Oracle"),
    Target("spf_1yr_expected_change_gap_oracle", section=3, wave=2, requires_benchmarks=True,
           description="SPF 1yr expected change gap vs Oracle"),
    Target("spf_10yr_expected_change_gap_oracle", section=3, wave=2, requires_benchmarks=True,
           description="SPF 10yr expected change gap vs Oracle"),

    # =========================================================================
    # Section 4 - Disagreement (33 targets)
    # =========================================================================

    # --- Level Disagreement (8) ---
    # From michigan_disagreement.csv, spf_disagreement.csv, spf_10yr_disagreement.csv
    Target("michigan_1yr_iqr", section=4, wave=2, description="Michigan 1yr IQR"),
    Target("michigan_1yr_std", section=4, wave=2, description="Michigan 1yr STD"),
    Target("michigan_5yr_iqr", section=4, wave=2, description="Michigan 5yr IQR"),
    Target("michigan_5yr_std", section=4, wave=2, description="Michigan 5yr STD"),
    Target("spf_1yr_iqr", section=4, wave=2, description="SPF 1yr IQR"),
    Target("spf_1yr_std", section=4, wave=2, description="SPF 1yr STD"),
    Target("spf_10yr_iqr", section=4, wave=2, description="SPF 10yr IQR"),
    Target("spf_10yr_std", section=4, wave=2, description="SPF 10yr STD"),

    # --- Error Disagreement (8) ---
    # Note: Data uses "michigan_error_1yr" not "michigan_1yr_error" for columns
    Target("michigan_error_1yr_iqr", section=4, wave=2, description="Michigan 1yr error IQR"),
    Target("michigan_error_1yr_std", section=4, wave=2, description="Michigan 1yr error STD"),
    Target("michigan_error_5yr_iqr", section=4, wave=2, description="Michigan 5yr error IQR"),
    Target("michigan_error_5yr_std", section=4, wave=2, description="Michigan 5yr error STD"),
    Target("spf_error_1yr_iqr", section=4, wave=2, description="SPF 1yr error IQR"),
    Target("spf_error_1yr_std", section=4, wave=2, description="SPF 1yr error STD"),
    Target("spf_error_10yr_iqr", section=4, wave=2, description="SPF 10yr error IQR"),
    Target("spf_error_10yr_std", section=4, wave=2, description="SPF 10yr error STD"),

    # --- Gap Disagreement (12) ---
    # From gap disagreement files: michigan_gap_oracle_1yr_disagreement.csv, etc.
    # Note: Column format is "michigan_gap_oracle_1yr_iqr" (benchmark before horizon)
    Target("michigan_gap_oracle_1yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="Michigan 1yr gap vs Oracle IQR"),
    Target("michigan_gap_pcbma_1yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="Michigan 1yr gap vs PCBMA IQR"),
    Target("michigan_gap_bvar_1yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="Michigan 1yr gap vs BVAR IQR"),
    Target("michigan_gap_oracle_5yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="Michigan 5yr gap vs Oracle IQR"),
    Target("michigan_gap_pcbma_5yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="Michigan 5yr gap vs PCBMA IQR"),
    Target("michigan_gap_bvar_5yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="Michigan 5yr gap vs BVAR IQR"),
    Target("spf_gap_oracle_1yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="SPF 1yr gap vs Oracle IQR"),
    Target("spf_gap_pcbma_1yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="SPF 1yr gap vs PCBMA IQR"),
    Target("spf_gap_bvar_1yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="SPF 1yr gap vs BVAR IQR"),
    Target("spf_gap_oracle_10yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="SPF 10yr gap vs Oracle IQR"),
    Target("spf_gap_pcbma_10yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="SPF 10yr gap vs PCBMA IQR"),
    Target("spf_gap_bvar_10yr_iqr", section=4, wave=2, requires_benchmarks=True,
           description="SPF 10yr gap vs BVAR IQR"),

    # --- Inter-Survey (5) ---
    # From intersurvey_heterogeneity.csv
    Target("household_vs_professional_1yr", section=4, wave=2,
           description="Michigan-SPF level diff (1yr)"),
    Target("error_diff_household_vs_professional_1yr", section=4, wave=2,
           description="Michigan-SPF error diff (1yr)"),
    Target("gap_diff_oracle_1yr", section=4, wave=2, requires_benchmarks=True,
           description="Michigan-SPF gap diff vs Oracle (1yr)"),
    Target("gap_diff_pcbma_1yr", section=4, wave=2, requires_benchmarks=True,
           description="Michigan-SPF gap diff vs PCBMA (1yr)"),
    Target("gap_diff_bvar_1yr", section=4, wave=2, requires_benchmarks=True,
           description="Michigan-SPF gap diff vs BVAR (1yr)"),

    # =========================================================================
    # Section 5 - Term Structure (16 targets)
    # From new_targets_all.csv
    # Horizon mapping: CPI2=nowcast(Q+0), CPI3=1q(Q+1), CPI4=2q(Q+2), CPI5=3q(Q+3), CPI6=1yr(Q+4)
    # =========================================================================

    # --- Michigan Slope (1) ---
    Target("michigan_slope_1yr_5yr", section=5, wave=2,
           description="Michigan term structure slope (1yr - 5yr)"),

    # --- SPF Slopes (15) ---
    # Nowcast (CPI2) vs longer horizons
    Target("spf_slope_nowcast_1q", section=5, wave=2,
           description="SPF slope (nowcast - 1Q)"),
    Target("spf_slope_nowcast_2q", section=5, wave=2,
           description="SPF slope (nowcast - 2Q)"),
    Target("spf_slope_nowcast_3q", section=5, wave=2,
           description="SPF slope (nowcast - 3Q)"),
    Target("spf_slope_nowcast_1yr", section=5, wave=2,
           description="SPF slope (nowcast - 1yr)"),
    Target("spf_slope_nowcast_10yr", section=5, wave=2,
           description="SPF slope (nowcast - 10yr)"),
    # 1Q (CPI3) vs longer horizons
    Target("spf_slope_1q_2q", section=5, wave=2,
           description="SPF slope (1Q - 2Q)"),
    Target("spf_slope_1q_3q", section=5, wave=2,
           description="SPF slope (1Q - 3Q)"),
    Target("spf_slope_1q_1yr", section=5, wave=2,
           description="SPF slope (1Q - 1yr)"),
    Target("spf_slope_1q_10yr", section=5, wave=2,
           description="SPF slope (1Q - 10yr)"),
    # 2Q (CPI4) vs longer horizons
    Target("spf_slope_2q_3q", section=5, wave=2,
           description="SPF slope (2Q - 3Q)"),
    Target("spf_slope_2q_1yr", section=5, wave=2,
           description="SPF slope (2Q - 1yr)"),
    Target("spf_slope_2q_10yr", section=5, wave=2,
           description="SPF slope (2Q - 10yr)"),
    # 3Q (CPI5) vs longer horizons
    Target("spf_slope_3q_1yr", section=5, wave=2,
           description="SPF slope (3Q - 1yr)"),
    Target("spf_slope_3q_10yr", section=5, wave=2,
           description="SPF slope (3Q - 10yr)"),
    # 1yr (CPI6) vs 10yr
    Target("spf_slope_1yr_10yr", section=5, wave=2,
           description="SPF slope (1yr - 10yr)"),

    # =========================================================================
    # Section 6 - Term Structure of Disagreement (40 targets)
    # Extension: Disagreement across forecast horizons
    # From spf_disagreement_term_structure.csv
    # =========================================================================

    # --- Phase 1: Disagreement at Each Horizon (10 targets) ---
    # IQR and STD at horizons not already covered (CPI1-CPI5)
    # Note: CPI6=1yr and CPI10=10yr already exist as spf_1yr_iqr/std, spf_10yr_iqr/std
    # Per Philadelphia Fed: CPI1=Q-1(realized), CPI2=Q+0(nowcast), CPI3=Q+1, CPI4=Q+2, CPI5=Q+3
    Target("spf_cpi1_iqr", section=6, wave=2,
           description="SPF Q-1 (realized) disagreement IQR"),
    Target("spf_cpi1_std", section=6, wave=2,
           description="SPF Q-1 (realized) disagreement STD"),
    Target("spf_cpi2_iqr", section=6, wave=2,
           description="SPF nowcast (Q+0) disagreement IQR"),
    Target("spf_cpi2_std", section=6, wave=2,
           description="SPF nowcast (Q+0) disagreement STD"),
    Target("spf_cpi3_iqr", section=6, wave=2,
           description="SPF 1Q ahead (Q+1) disagreement IQR"),
    Target("spf_cpi3_std", section=6, wave=2,
           description="SPF 1Q ahead (Q+1) disagreement STD"),
    Target("spf_cpi4_iqr", section=6, wave=2,
           description="SPF 2Q ahead (Q+2) disagreement IQR"),
    Target("spf_cpi4_std", section=6, wave=2,
           description="SPF 2Q ahead (Q+2) disagreement STD"),
    Target("spf_cpi5_iqr", section=6, wave=2,
           description="SPF 3Q ahead (Q+3) disagreement IQR"),
    Target("spf_cpi5_std", section=6, wave=2,
           description="SPF 3Q ahead (Q+3) disagreement STD"),

    # --- Phase 2: Disagreement Slopes (30 targets) ---
    # slope = disagreement(short) - disagreement(long)
    # Positive slope = more short-term disagreement (well-anchored long-term)
    # Horizon mapping: CPI2=nowcast, CPI3=1q, CPI4=2q, CPI5=3q, CPI6=1yr, CPI10=10yr
    # Nowcast (CPI2) vs longer horizons (5 pairs)
    Target("spf_disag_slope_nowcast_1q_iqr", section=6, wave=2,
           description="Disagreement slope nowcast-1Q IQR"),
    Target("spf_disag_slope_nowcast_1q_std", section=6, wave=2,
           description="Disagreement slope nowcast-1Q STD"),
    Target("spf_disag_slope_nowcast_2q_iqr", section=6, wave=2,
           description="Disagreement slope nowcast-2Q IQR"),
    Target("spf_disag_slope_nowcast_2q_std", section=6, wave=2,
           description="Disagreement slope nowcast-2Q STD"),
    Target("spf_disag_slope_nowcast_3q_iqr", section=6, wave=2,
           description="Disagreement slope nowcast-3Q IQR"),
    Target("spf_disag_slope_nowcast_3q_std", section=6, wave=2,
           description="Disagreement slope nowcast-3Q STD"),
    Target("spf_disag_slope_nowcast_1yr_iqr", section=6, wave=2,
           description="Disagreement slope nowcast-1yr IQR"),
    Target("spf_disag_slope_nowcast_1yr_std", section=6, wave=2,
           description="Disagreement slope nowcast-1yr STD"),
    Target("spf_disag_slope_nowcast_10yr_iqr", section=6, wave=2,
           description="Disagreement slope nowcast-10yr IQR"),
    Target("spf_disag_slope_nowcast_10yr_std", section=6, wave=2,
           description="Disagreement slope nowcast-10yr STD"),
    # 1Q (CPI3) vs longer horizons (4 pairs)
    Target("spf_disag_slope_1q_2q_iqr", section=6, wave=2,
           description="Disagreement slope 1Q-2Q IQR"),
    Target("spf_disag_slope_1q_2q_std", section=6, wave=2,
           description="Disagreement slope 1Q-2Q STD"),
    Target("spf_disag_slope_1q_3q_iqr", section=6, wave=2,
           description="Disagreement slope 1Q-3Q IQR"),
    Target("spf_disag_slope_1q_3q_std", section=6, wave=2,
           description="Disagreement slope 1Q-3Q STD"),
    Target("spf_disag_slope_1q_1yr_iqr", section=6, wave=2,
           description="Disagreement slope 1Q-1yr IQR"),
    Target("spf_disag_slope_1q_1yr_std", section=6, wave=2,
           description="Disagreement slope 1Q-1yr STD"),
    Target("spf_disag_slope_1q_10yr_iqr", section=6, wave=2,
           description="Disagreement slope 1Q-10yr IQR"),
    Target("spf_disag_slope_1q_10yr_std", section=6, wave=2,
           description="Disagreement slope 1Q-10yr STD"),
    # 2Q (CPI4) vs longer horizons (3 pairs)
    Target("spf_disag_slope_2q_3q_iqr", section=6, wave=2,
           description="Disagreement slope 2Q-3Q IQR"),
    Target("spf_disag_slope_2q_3q_std", section=6, wave=2,
           description="Disagreement slope 2Q-3Q STD"),
    Target("spf_disag_slope_2q_1yr_iqr", section=6, wave=2,
           description="Disagreement slope 2Q-1yr IQR"),
    Target("spf_disag_slope_2q_1yr_std", section=6, wave=2,
           description="Disagreement slope 2Q-1yr STD"),
    Target("spf_disag_slope_2q_10yr_iqr", section=6, wave=2,
           description="Disagreement slope 2Q-10yr IQR"),
    Target("spf_disag_slope_2q_10yr_std", section=6, wave=2,
           description="Disagreement slope 2Q-10yr STD"),
    # 3Q (CPI5) vs longer horizons (2 pairs)
    Target("spf_disag_slope_3q_1yr_iqr", section=6, wave=2,
           description="Disagreement slope 3Q-1yr IQR"),
    Target("spf_disag_slope_3q_1yr_std", section=6, wave=2,
           description="Disagreement slope 3Q-1yr STD"),
    Target("spf_disag_slope_3q_10yr_iqr", section=6, wave=2,
           description="Disagreement slope 3Q-10yr IQR"),
    Target("spf_disag_slope_3q_10yr_std", section=6, wave=2,
           description="Disagreement slope 3Q-10yr STD"),
    # 1yr (CPI6) vs 10yr (1 pair)
    Target("spf_disag_slope_1yr_10yr_iqr", section=6, wave=2,
           description="Disagreement slope 1yr-10yr IQR"),
    Target("spf_disag_slope_1yr_10yr_std", section=6, wave=2,
           description="Disagreement slope 1yr-10yr STD"),
]

# =========================================================================
# Wave 4 - Private Information Tests (28 tests)
# Uses full forecasting pipeline + interpretability to test for private info
# Runs after Wave 3 (post-forecasting analysis) completes
# =========================================================================

SURVEYS_FOR_PRIVATE_INFO = ["michigan_1yr", "michigan_5yr", "spf_1yr", "spf_10yr"]
BENCHMARKS_FOR_PRIVATE_INFO = ["oracle", "pcbma", "bvar"]

WAVE_4_TARGETS = [
    # --- Survey Value Tests (12) ---
    # Does adding survey forecast to features improve predictions?
    Target("private_info_value_michigan_1yr_oracle", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: Michigan 1yr vs Oracle"),
    Target("private_info_value_michigan_1yr_pcbma", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: Michigan 1yr vs PC-BMA"),
    Target("private_info_value_michigan_1yr_bvar", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: Michigan 1yr vs BVAR"),
    Target("private_info_value_michigan_5yr_oracle", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: Michigan 5yr vs Oracle"),
    Target("private_info_value_michigan_5yr_pcbma", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: Michigan 5yr vs PC-BMA"),
    Target("private_info_value_michigan_5yr_bvar", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: Michigan 5yr vs BVAR"),
    Target("private_info_value_spf_1yr_oracle", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: SPF 1yr vs Oracle"),
    Target("private_info_value_spf_1yr_pcbma", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: SPF 1yr vs PC-BMA"),
    Target("private_info_value_spf_1yr_bvar", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: SPF 1yr vs BVAR"),
    Target("private_info_value_spf_10yr_oracle", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: SPF 10yr vs Oracle"),
    Target("private_info_value_spf_10yr_pcbma", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: SPF 10yr vs PC-BMA"),
    Target("private_info_value_spf_10yr_bvar", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Survey value test: SPF 10yr vs BVAR"),

    # --- Orthogonalized Tests (12) ---
    # Does the unexplained gap (residualized from public features) predict inflation?
    Target("private_info_orthog_michigan_1yr_oracle", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: Michigan 1yr vs Oracle"),
    Target("private_info_orthog_michigan_1yr_pcbma", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: Michigan 1yr vs PC-BMA"),
    Target("private_info_orthog_michigan_1yr_bvar", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: Michigan 1yr vs BVAR"),
    Target("private_info_orthog_michigan_5yr_oracle", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: Michigan 5yr vs Oracle"),
    Target("private_info_orthog_michigan_5yr_pcbma", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: Michigan 5yr vs PC-BMA"),
    Target("private_info_orthog_michigan_5yr_bvar", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: Michigan 5yr vs BVAR"),
    Target("private_info_orthog_spf_1yr_oracle", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: SPF 1yr vs Oracle"),
    Target("private_info_orthog_spf_1yr_pcbma", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: SPF 1yr vs PC-BMA"),
    Target("private_info_orthog_spf_1yr_bvar", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: SPF 1yr vs BVAR"),
    Target("private_info_orthog_spf_10yr_oracle", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: SPF 10yr vs Oracle"),
    Target("private_info_orthog_spf_10yr_pcbma", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: SPF 10yr vs PC-BMA"),
    Target("private_info_orthog_spf_10yr_bvar", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Orthogonalized test: SPF 10yr vs BVAR"),

    # --- Cross-Survey Tests (4) ---
    # Do SPF and Michigan have different/complementary private info?
    Target("private_info_cross_spf_value_1yr", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Cross-survey: SPF 1yr value"),
    Target("private_info_cross_michigan_value_1yr", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Cross-survey: Michigan 1yr value"),
    Target("private_info_cross_spf_beyond_michigan_1yr", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Cross-survey: SPF adds beyond Michigan 1yr"),
    Target("private_info_cross_michigan_beyond_spf_1yr", section=3, wave=4, test_type="private_info",
           requires_benchmarks=True, description="Cross-survey: Michigan adds beyond SPF 1yr"),
]

# =========================================================================
# Wave 5 - Factor Sufficiency Tests (8 tests)
# Tests whether k factors predict as well as 200+ features
# Runs after Wave 2 completes (needs full-feature RMSE for comparison)
# =========================================================================

WAVE_5_TARGETS = [
    # --- Survey Level Sufficiency Tests (4) ---
    Target("factor_sufficiency_michigan_1yr", section=2, wave=5, test_type="factor",
           description="Factor sufficiency: Michigan 1yr"),
    Target("factor_sufficiency_michigan_5yr", section=2, wave=5, test_type="factor",
           description="Factor sufficiency: Michigan 5yr"),
    Target("factor_sufficiency_spf_1yr", section=2, wave=5, test_type="factor",
           description="Factor sufficiency: SPF 1yr"),
    Target("factor_sufficiency_spf_10yr", section=2, wave=5, test_type="factor",
           description="Factor sufficiency: SPF 10yr"),

    # --- Error Sufficiency Tests (4) ---
    Target("factor_sufficiency_michigan_1yr_error", section=2, wave=5, test_type="factor",
           description="Factor sufficiency: Michigan 1yr error"),
    Target("factor_sufficiency_michigan_5yr_error", section=2, wave=5, test_type="factor",
           description="Factor sufficiency: Michigan 5yr error"),
    Target("factor_sufficiency_spf_1yr_error", section=2, wave=5, test_type="factor",
           description="Factor sufficiency: SPF 1yr error"),
    Target("factor_sufficiency_spf_10yr_error", section=2, wave=5, test_type="factor",
           description="Factor sufficiency: SPF 10yr error"),
]

# Backwards compatibility
BENCHMARK_TARGETS = []  # No longer managed here
WAVE_1_TARGETS = BENCHMARK_TARGETS
WAVE_2_TARGETS = ALL_TARGETS
# Wave 3 is post-forecasting analysis (interp, stat, dynamics, breaks) - handled by wave3_array.sh
# Wave 4 is private info tests
# Wave 5 is factor sufficiency tests
ALL_TARGETS_WITH_WAVE4 = ALL_TARGETS + WAVE_4_TARGETS
ALL_TARGETS_WITH_WAVE5 = ALL_TARGETS + WAVE_4_TARGETS + WAVE_5_TARGETS


class WaveManager:
    """Manages pipeline execution for survey targets."""

    def __init__(self, include_wave4: bool = True, include_wave5: bool = True):
        """Initialize wave manager.

        Args:
            include_wave4: Whether to include Wave 4 (private info tests).
            include_wave5: Whether to include Wave 5 (factor sufficiency tests).
        """
        self.benchmarks = BENCHMARK_TARGETS
        self.wave_1 = WAVE_1_TARGETS
        self.wave_2 = WAVE_2_TARGETS
        # Wave 3 is post-forecasting analysis - handled by wave3_array.sh, not managed here
        self.wave_4 = WAVE_4_TARGETS
        self.wave_5 = WAVE_5_TARGETS

        if include_wave5:
            self.all_targets = ALL_TARGETS_WITH_WAVE5
        elif include_wave4:
            self.all_targets = ALL_TARGETS_WITH_WAVE4
        else:
            self.all_targets = ALL_TARGETS

        self._completed_targets: Set[str] = set()
        self._failed_targets: Set[str] = set()

    def get_wave_targets(self, wave: int) -> List[Target]:
        """Get targets for a specific wave.

        Args:
            wave: Wave number (1 for benchmarks [empty], 2 for survey targets,
                  3 for post-forecasting analysis [not managed here],
                  4 for private info tests, 5 for factor sufficiency tests).

        Returns:
            List of targets for that wave.
        """
        if wave == 1:
            return self.benchmarks
        elif wave == 2:
            return self.wave_2
        elif wave == 3:
            # Wave 3 is post-forecasting analysis, runs on Wave 2 targets
            # Not a separate target list - handled by wave3_array.sh
            return self.wave_2  # Same targets, different analysis
        elif wave == 4:
            return self.wave_4
        elif wave == 5:
            return self.wave_5
        else:
            raise ValueError(f"Invalid wave: {wave}. Use 1-5.")

    def get_wave_target_names(self, wave: int) -> List[str]:
        """Get target names for a wave."""
        return [t.name for t in self.get_wave_targets(wave)]

    def get_ready_targets(self) -> List[Target]:
        """Get targets ready to run.

        Returns:
            List of targets that can be executed.
        """
        ready = []
        for target in self.all_targets:
            if target.name in self._completed_targets:
                continue
            if target.name in self._failed_targets:
                continue
            ready.append(target)
        return ready

    def get_targets_requiring_benchmarks(self) -> List[Target]:
        """Get targets that require benchmark files."""
        return [t for t in self.all_targets if t.requires_benchmarks]

    def get_section_targets(self, section: int) -> List[Target]:
        """Get targets for a specific section."""
        return [t for t in self.all_targets if t.section == section]

    def get_section_summary(self) -> Dict[int, Dict]:
        """Get summary of targets by section."""
        summary = {}
        for section in [2, 3, 4, 5, 6]:
            targets = self.get_section_targets(section)
            forecast_targets = [t for t in targets if t.test_type == "forecast"]
            private_info_targets = [t for t in targets if t.test_type == "private_info"]
            summary[section] = {
                "count": len(targets),
                "forecast_targets": len(forecast_targets),
                "private_info_targets": len(private_info_targets),
                "requires_benchmarks": sum(1 for t in targets if t.requires_benchmarks),
                "targets": [t.name for t in targets],
            }
        return summary

    def get_private_info_targets(self) -> List[Target]:
        """Get all private info test targets (Wave 3)."""
        return [t for t in self.all_targets if t.test_type == "private_info"]

    def mark_completed(self, target_name: str) -> None:
        """Mark a target as completed."""
        self._completed_targets.add(target_name)

    def mark_failed(self, target_name: str) -> None:
        """Mark a target as failed."""
        self._failed_targets.add(target_name)

    def is_wave_complete(self, wave: int) -> bool:
        """Check if all targets in a wave are done."""
        wave_names = set(self.get_wave_target_names(wave))
        done = self._completed_targets | self._failed_targets
        return wave_names.issubset(done)

    def get_progress_summary(self) -> Dict:
        """Get progress summary."""
        return {
            "total": len(self.all_targets),
            "completed": len(self._completed_targets),
            "failed": len(self._failed_targets),
            "remaining": len(self.all_targets) - len(self._completed_targets) - len(self._failed_targets),
            "wave_1_complete": self.is_wave_complete(1),
            "wave_2_complete": self.is_wave_complete(2),
            "wave_4_complete": self.is_wave_complete(4),
            "wave_5_complete": self.is_wave_complete(5),
            "wave_2_targets": len(self.wave_2),
            "wave_4_targets": len(self.wave_4),
            "wave_5_targets": len(self.wave_5),
        }

    def get_factor_targets(self) -> List[Target]:
        """Get all factor sufficiency test targets (Wave 5)."""
        return [t for t in self.all_targets if t.test_type == "factor"]

    def get_target(self, name: str) -> Target:
        """Get target by name."""
        for target in self.all_targets:
            if target.name == name:
                return target
        raise KeyError(f"Target '{name}' not found")

    def prioritize_targets(self, targets: List[Target]) -> List[Target]:
        """Sort targets by priority (non-benchmark targets first).

        Args:
            targets: List of targets to prioritize.

        Returns:
            Prioritized list (targets without benchmark requirements first).
        """
        def priority_key(t):
            if t.requires_benchmarks:
                return 1
            return 0
        return sorted(targets, key=priority_key)
