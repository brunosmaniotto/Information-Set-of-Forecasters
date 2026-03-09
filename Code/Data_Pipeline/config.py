"""Data Pipeline Configuration."""

from pathlib import Path

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DATA_RAW = PROJECT_ROOT / "Input" / "Data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "Input" / "Data" / "processed"
DATA_BENCHMARKS = PROJECT_ROOT / "Input" / "Data" / "benchmarks"
CONFIG_DIR = PROJECT_ROOT / "Input" / "Config"

# Purpose-based raw data paths
DATA_VINTAGES = DATA_RAW / "vintages"    # Real-time macro snapshots for features
DATA_SURVEYS = DATA_RAW / "surveys"       # Survey expectations (targets)
DATA_ACTUALS = DATA_RAW / "actuals"       # Realized values for error calculation

# BVAR vintages are in a separate location (Input/Data/vintages/bvar/, not raw/)
# This matches the existing Rationality_Benchmarks structure
DATA_BVAR_VINTAGES = PROJECT_ROOT / "Input" / "Data" / "vintages" / "bvar"

# Survey Targets (all require manual download from source)
# Michigan: University of Michigan Surveys of Consumers
# SPF: Philadelphia Fed Survey of Professional Forecasters
TARGETS = {
    "michigan_1yr": "MICH",       # Manual: U of M (also available as FRED MICH)
    "michigan_5yr": "N/A",        # Manual: U of M
    "spf_1yr": "N/A",             # Manual: Philadelphia Fed
    "spf_10yr": "N/A",            # Manual: Philadelphia Fed
}

INFLATION = {
    "cpi_headline": "CPIAUCSL",
    "cpi_core": "CPILFESL",
    "cpi_food": "CPIUFDSL",
    "cpi_energy": "CPIENGSL",
    "cpi_gasoline": "CUSR0000SETB01",
    "cpi_shelter": "CUSR0000SAH1",
    "cpi_vehicles": "CUSR0000SETA01",
    "cpi_medical": "CPIMEDSL",
    "pce_headline": "PCEPI",
    "pce_core": "PCEPILFE",
    "ppi_commodities": "PPIACO",
    "oil_wti": "DCOILWTICO",
    "gas_price": "GASREGCOVW",
}

LABOR = {
    "unrate": "UNRATE",
    "u6": "U6RATE",
    "nairu": "NROU",
    "nonfarm_payrolls": "PAYEMS",
    "initial_claims": "ICSA",
    "eci": "ECIALLCIV",
    "avg_hourly_earnings": "CES0500000003",
    "productivity": "OPHNFB",
    "unit_labor_costs": "ULCNFB",
}

# Labor series used only by Rationality_Benchmarks (PC-BMA, Phillips curve),
# NOT by build_features.py. Kept separate to avoid counting them as feature inputs.
LABOR_BENCHMARKS_ONLY = {
    "jolts_openings": "JTSJOL",
    "help_wanted_index": "LMJVTTUVUSM647S",
}

ACTIVITY = {
    "real_gdp": "GDPC1",
    "potential_gdp": "GDPPOT",
    "industrial_production": "INDPRO",
    "capacity_utilization": "TCU",
    "retail_sales": "RSXFS",
    "real_pce": "PCEC96",
    "durable_goods": "DGORDER",
    "personal_income": "PI",
    "lei": "USSLIND",
}

FINANCIAL = {
    "fed_funds": "FEDFUNDS",
    "treasury_2y": "DGS2",
    "treasury_10y": "DGS10",
    "baa_yield": "BAA",
    "hy_spread": "BAMLH0A0HYM2",
    "sp500": "SP500",
    "vix": "VIXCLS",
    "dollar_index": "DTWEXBGS",
    "m2": "M2SL",
}

SENTIMENT = {
    "consumer_sentiment": "UMCSENT",
    "policy_uncertainty": "USEPUINDXD",
}

HOUSING = {
    "case_shiller": "CSUSHPINSA",
    "fhfa": "USSTHPI",
    "housing_starts": "HOUST",
    "mortgage_rate": "MORTGAGE30US",
}

EXTERNAL = {
    "import_prices": "IR",
    "trade_balance": "BOPGSTB",
}

# All FRED series grouped (used by download_alfred.py for vintages)
# Includes LABOR_BENCHMARKS_ONLY so those series are still downloaded
ALL_FRED_SERIES = {
    "inflation": INFLATION,
    "labor": {**LABOR, **LABOR_BENCHMARKS_ONLY},
    "activity": ACTIVITY,
    "financial": FINANCIAL,
    "sentiment": SENTIMENT,
    "housing": HOUSING,
    "external": EXTERNAL,
}

# Series needed for actuals (realized inflation for error calculation)
ACTUALS_SERIES = {
    "cpi_headline": "CPIAUCSL",
    "cpi_core": "CPILFESL",
    "pce_headline": "PCEPI",
    "pce_core": "PCEPILFE",
}

# Series for rolling transforms (15 per Paper_Plan.md)
# Note: Some are derived features (yield_curve, unemployment_gap, real_fed_funds)
# so they must be built after build_derived_features()
ROLLING_TRANSFORM_SERIES = [
    "cpi_headline",
    "cpi_core",
    "oil_wti",
    "unrate",
    "fed_funds",
    "treasury_10y",
    "sp500",
    "vix",
    "real_gdp",
    "industrial_production",
    "consumer_sentiment",
    "policy_uncertainty",
    "yield_curve_10y_2y",     # Derived: 10Y Treasury - 2Y Treasury
    "unemployment_gap",        # Derived: UNRATE - NAIRU
    "real_fed_funds",          # Derived: Fed Funds - Core CPI YoY
]

# Quarterly series - use quarterly rolling windows (4Q, 20Q) instead of monthly (12M, 60M)
# These series are natively quarterly and cannot be meaningfully computed with monthly windows
QUARTERLY_SERIES = [
    "real_gdp",           # BEA GDP, quarterly
    "potential_gdp",      # CBO potential GDP, quarterly
    "nairu",              # CBO NAIRU, quarterly
    "eci",                # Employment Cost Index, quarterly
    "productivity",       # BLS productivity, quarterly
    "unit_labor_costs",   # BLS ULC, quarterly
    "fhfa",               # FHFA House Price Index, quarterly
    "unemployment_gap",   # Derived from NAIRU (quarterly)
]

# Sample start date for FEATURES
# Extended to 1981Q4 so ML Oracle can start at 1992Q1 (aligning with BVAR)
# With MIN_TRAIN_OBS=40 and CV_GAP=1, first prediction is at index 41
# 1981Q4=0, 1982Q1=1, ..., 1991Q4=40, 1992Q1=41
SAMPLE_START = "1981-10-01"

# Training sample start date for TARGETS
# All target files (survey_levels, survey_errors, disagreement, gaps) start here
# Features file keeps pre-1992 data for lag computation
TRAINING_SAMPLE_START = "1992-01-01"

# Training sample end date for TARGETS
# All target files end here to ensure balanced samples across all targets
# Michigan microdata ends 2024-12, ML Oracle extended to 2024Q4
TRAINING_SAMPLE_END = "2024-12-31"

# Michigan Microdata Configuration
MICHIGAN_MICRODATA = {
    "file": "michigan_individual.csv",
    "variables": {
        "inflation_1yr": "PX1",   # 1-year inflation expectation
        "inflation_5yr": "PX5",   # 5-10 year inflation expectation
        "weight": "WT",           # Household weight (mean=1)
    },
    "missing_codes": [-97, 96, 97, 98, 99],  # DK/NA codes
    "use_end_of_quarter_only": True,  # Use Mar, Jun, Sep, Dec for quarterly stats
    "use_weights": True,              # Use weighted median
    "min_respondents": 30,            # Minimum per quarter
    "sample_start": "1992-01-01",     # Michigan microdata starts 1992
    "data_quality_notes": {
        "2001Q4": "Median drops to 0% - post-9/11 deflation fears",
        "2024Q2+": "Sample size jumps ~2700 - web interviewing started",
        "2024_5yr": "Mean elevated (4.5-5.5%) but median stable at 3%",
    },
}
