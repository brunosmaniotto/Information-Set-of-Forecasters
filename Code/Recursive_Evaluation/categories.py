"""Economic categories of the macro features.

Used to ask which kind of information carries predictive content: the engine
is run with one category at a time, which gives an answer in forecast accuracy
and does not depend on any attribution method.
"""

from dataclasses import replace
from typing import Dict, List

from .design import TargetData

CATEGORY_PREFIXES: Dict[str, List[str]] = {
    "consumer_prices": [
        "cpi_headline", "cpi_core", "cpi_food", "cpi_shelter", "cpi_vehicles",
        "cpi_medical", "pce_headline", "pce_core", "pce_vs_target",
    ],
    "energy_commodities": [
        "cpi_energy", "cpi_gasoline", "oil_wti", "gas_price", "ppi_commodities",
        "import_prices",
    ],
    "labor": [
        "unrate", "u6", "nairu", "nonfarm_payrolls", "initial_claims", "eci",
        "avg_hourly_earnings", "productivity", "unit_labor_costs",
        "unemployment_gap", "real_wage_growth",
    ],
    "activity": [
        "real_gdp", "potential_gdp", "industrial_production",
        "capacity_utilization", "retail_sales", "real_pce", "durable_goods",
        "personal_income", "lei", "output_gap", "trade_balance",
    ],
    "financial_policy": [
        "fed_funds", "treasury_2y", "treasury_10y", "baa_yield", "hy_spread",
        "sp500", "vix", "dollar_index", "m2", "yield_curve", "real_fed_funds",
        "real_10y", "mortgage_rate", "policy_uncertainty",
    ],
    "sentiment_housing": [
        "consumer_sentiment", "case_shiller", "fhfa", "housing_starts",
    ],
}


def feature_category(name: str) -> str:
    """Category of a feature, matched on the longest base-series prefix."""
    best, best_len = "other", 0
    for category, prefixes in CATEGORY_PREFIXES.items():
        for prefix in prefixes:
            if name.startswith(prefix) and len(prefix) > best_len:
                best, best_len = category, len(prefix)
    return best


def restrict_to_category(data: TargetData, category: str) -> TargetData:
    """Copy of the data that keeps only one category of macro features."""
    cols = [j for j, n in enumerate(data.feature_names) if feature_category(n) == category]
    if not cols:
        raise ValueError(f"no features in category {category}")
    return replace(data, X=data.X[:, cols],
                   feature_names=[data.feature_names[j] for j in cols])
