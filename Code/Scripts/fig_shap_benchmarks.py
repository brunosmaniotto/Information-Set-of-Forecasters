"""Figure 6: SHAP comparison across benchmarks — Oracle gap vs BVAR gap for SPF 1-Year."""

import sys
import pickle
import matplotlib.pyplot as plt
import matplotlib as mpl
import os
import numpy as np
from matplotlib.ticker import MaxNLocator

np.random.seed(42)

# Add project root to path so pickle can resolve Code.* modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

mpl.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8.5,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

LABELS = {
    "retail_sales_yoy": "Retail sales",
    "personal_income_yoy_L1Q": "Personal income",
    "nonfarm_payrolls_mom_L1Q": "Nonfarm payrolls",
    "mortgage_rate_L4Q": "Mortgage rate",
    "cpi_shelter_yoy_L4Q": "CPI shelter",
    "cpi_shelter_yoy": "CPI shelter",
    "policy_uncertainty_vol_12m": "Policy uncert. vol.",
    "cpi_energy_yoy": "CPI energy",
    "cpi_vehicles_yoy": "CPI vehicles",
    "oil_wti_yoy": "Oil (WTI)",
    "oil_wti_yoy_L1Q": "Oil (WTI, L1Q)",
    "oil_wti_ma_12m": "Oil (WTI, 12m MA)",
    "real_fed_funds_L4Q": "Real fed funds",
    "cpi_food_yoy": "CPI food",
    "food_cpi_yoy": "CPI food",
    "initial_claims_L1Q": "Initial claims",
    "trade_balance_L1Q": "Trade balance",
    "import_prices_yoy": "Import prices",
    "high_yield_spread": "High-yield spread",
    "case_shiller_yoy_L4Q": "Case-Shiller",
    "vix_ma_12m": "VIX (12m MA)",
    "unit_labor_costs_yoy": "Unit labor costs",
    "m2_yoy": "M2 growth",
    "m2_yoy_L1Q": "M2 growth (L1Q)",
    "real_gdp_ma_4q": "Real GDP (4q MA)",
    "nairu_L12Q": "NAIRU (L12Q)",
    "fed_funds_L1Q": "Fed funds (L1Q)",
    "eci_yoy_L1Q": "Empl. cost index",
    "lei_L4Q": "Leading index",
    "real_gdp_yoy_L1Q": "Real GDP",
}

def label(feat):
    return LABELS.get(feat, feat.replace("_", " ").title())

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHAP = os.path.join(BASE, "Output", "Interpretability", "shap")

def load_top_shap(target, n=7):
    """Load SHAP from top model and return top-n features by importance."""
    target_dir = os.path.join(SHAP, target)
    if not os.path.exists(target_dir):
        return []
    pkl_files = [f for f in os.listdir(target_dir) if f.endswith("_shap.pkl")]
    if not pkl_files:
        return []
    with open(os.path.join(target_dir, pkl_files[0]), "rb") as f:
        result = pickle.load(f)
    imp = result.feature_importance
    top = sorted(imp.items(), key=lambda x: abs(x[1]), reverse=True)[:n]
    return top

oracle = load_top_shap("spf_1yr_gap_oracle", 7)
bvar = load_top_shap("spf_1yr_gap_bvar", 7)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

c_oracle = "#333333"  # near-black for Oracle
c_bvar = "#999999"    # medium grey for BVAR

for ax, data, color, title in [
    (axes[0], oracle, c_oracle, "Oracle Gap ($R^2$ = 0.80)"),
    (axes[1], bvar, c_bvar, "BVAR Gap ($R^2$ $\\approx$ 0)"),
]:
    labs = [label(f) for f, _ in data][::-1]
    vals = [v for _, v in data][::-1]
    ax.barh(range(len(labs)), vals, color=color, edgecolor="white", height=0.65)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs)
    ax.set_xlabel("Mean |SHAP|")
    ax.set_title(title)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    xmax = ax.get_xlim()[1]
    ax.set_xlim(0, xmax * 1.15)
    if title.startswith("BVAR"):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

plt.tight_layout()

out = os.path.join(BASE, "Output", "Figures", "shap_oracle_vs_bvar_gap.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print(f"Saved: {out}")
plt.close()
