"""Rationality Benchmarks Configuration."""

from pathlib import Path

# =============================================================================
# Paths
# =============================================================================

SCRIPT_DIR = Path(__file__).parent
CODE_DIR = SCRIPT_DIR.parent
PROJECT_DIR = CODE_DIR.parent
DATA_DIR = PROJECT_DIR / "Input" / "Data"
DATA_PROCESSED = DATA_DIR / "processed"
DATA_BENCHMARKS = DATA_DIR / "benchmarks"
OUTPUT_DIR = PROJECT_DIR / "Output"
VINTAGE_DIR = DATA_DIR / "vintages"

# Pre-computed BVAR forecasts (generated via R on cloud)
BVAR_FORECASTS_PATH = DATA_BENCHMARKS / "bvar_forecasts.csv"

# =============================================================================
# ML Oracle Settings
# =============================================================================
#
# The ML Oracle is an ensemble of ML models applied to predicting actual
# inflation. It represents the upper bound on forecastability using publicly
# available macro data.

ORACLE_CV_METHOD = "expanding"
ORACLE_METRIC = "rmse"
ORACLE_TARGET_COLUMN = "cpi_headline_yoy"
ORACLE_MIN_OBS = 60
ORACLE_N_CV_SPLITS = 5
ORACLE_FORECAST_HORIZONS = [4, 20, 40]

# Pre-computed ML Oracle forecasts
ML_ORACLE_FORECASTS_PATH = DATA_BENCHMARKS / "ml_oracle_forecasts.csv"

# =============================================================================
# Phillips Curve Settings
# =============================================================================

PC_HORIZONS = {"1q": 1, "4q": 4}
PC_MIN_OBS = 20
PC_LAGS_INFLATION = 2
PC_HORIZON_DEFAULT = 4

# 6 Phillips Curve specifications
PC_SPECIFICATIONS = {
    "PC1": {
        "slack": "unemployment_gap",
        "inflation": "cpi_headline_yoy",
        "description": "Unemployment gap + Headline CPI",
    },
    "PC2": {
        "slack": "unemployment_gap",
        "inflation": "cpi_core_yoy",
        "description": "Unemployment gap + Core CPI",
    },
    "PC3": {
        "slack": "output_gap",
        "inflation": "cpi_headline_yoy",
        "description": "Output gap + Headline CPI",
    },
    "PC4": {
        "slack": "output_gap",
        "inflation": "pce_core_yoy",
        "description": "Output gap + Core PCE",
    },
    "PC5": {
        "slack": "labor_tightness",
        "inflation": "cpi_headline_yoy",
        "description": "Labor tightness + Headline CPI",
    },
    "PC6": {
        "slack": "capacity_gap",
        "inflation": "cpi_core_yoy",
        "description": "Capacity utilization gap + Core CPI",
    },
}

# =============================================================================
# BVAR Settings (GLP 2015)
# =============================================================================
#
# Pre-computed: 137 vintages × 3 horizons = 411 rows

BVAR_LAGS = 4

BVAR_VARIABLES = [
    "gdp_growth",
    "consumption_growth",
    "investment_growth",
    "hours",
    "wages",
    "inflation",
    "ffr",
]

# Minnesota prior hyperparameters
BVAR_LAMBDA1 = 0.2
BVAR_LAMBDA2 = 1.0
BVAR_LAMBDA3 = 1.0

# MCMC settings
BVAR_N_DRAW = 20000
BVAR_N_BURN = 10000

# =============================================================================
# Survey Horizon Mapping
# =============================================================================

SURVEY_HORIZONS = {
    "michigan_1yr": 4,
    "michigan_5yr": 20,
    "spf_1yr": 4,
    "spf_10yr": 40,
}

# =============================================================================
# Random Seed
# =============================================================================

RANDOM_SEED = 42
