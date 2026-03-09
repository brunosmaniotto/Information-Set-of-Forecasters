"""Figure 10: Information channel rotation across SPF forecast horizons."""

import sys
import pickle
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import os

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
    "nonfarm_payrolls_mom_L1Q": "Nonfarm payrolls",
    "personal_income_yoy_L1Q": "Personal income",
    "oil_wti_vol_12m": "Oil price vol.",
    "oil_wti_yoy": "Oil (WTI)",
    "oil_wti_yoy_L1Q": "Oil (WTI, L1Q)",
    "cpi_energy_yoy": "CPI energy",
    "cpi_food_yoy": "CPI food",
    "consumer_sentiment": "Consumer sentiment",
    "consumer_sentiment_vol_12m": "Cons. sentiment vol.",
    "case_shiller_yoy_L4Q": "Case-Shiller",
    "mortgage_rate_L4Q": "Mortgage rate",
    "policy_uncertainty_vol_12m": "Policy uncert. vol.",
    "vix_ma_12m": "VIX (12m MA)",
    "gas_price_qoq_L1Q": "Gasoline price",
    "fed_funds_qoq": "Fed funds",
    "ppi_commodities_yoy_L1Q": "PPI commodities",
    "ppi_commodities_yoy": "PPI commodities",
}

def label(feat):
    return LABELS.get(feat, feat.replace("_", " ").title())

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHAP = os.path.join(BASE, "Output", "Interpretability", "shap")

def load_top_features(target, n=3):
    """Load top-n features by SHAP importance for a target."""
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

# Load SHAP for each horizon (STD targets)
horizons = ["spf_cpi2_std", "spf_cpi3_std", "spf_cpi4_std", "spf_cpi5_std"]
horizon_labels = ["CPI2\n(nowcast)", "CPI3\n(1Q ahead)", "CPI4\n(2Q ahead)", "CPI5\n(3Q ahead)"]

data = {}
for h in horizons:
    top = load_top_features(h, 3)
    if top:
        data[h] = top

# Category assignments (print-friendly: black/dark grey/light grey)
ENERGY_FEATS = {
    "oil_wti_vol_12m", "cpi_energy_yoy", "gas_price_qoq_L1Q", "oil_wti_yoy",
    "oil_wti_yoy_L1Q", "ppi_commodities_yoy_L1Q", "ppi_commodities_yoy",
}
DEMAND_FEATS = {
    "retail_sales_yoy", "nonfarm_payrolls_mom_L1Q", "personal_income_yoy_L1Q",
    "consumer_sentiment", "consumer_sentiment_vol_12m", "fed_funds_qoq",
}
FOOD_HOUSING_FEATS = {
    "cpi_food_yoy", "case_shiller_yoy_L4Q", "mortgage_rate_L4Q",
}

# Print-friendly greys + one accent
CAT_COLORS = {
    "energy": "#333333",       # near-black
    "demand": "#888888",       # medium grey
    "food_housing": "#cccccc", # light grey
    "other": "#aaaaaa",        # fallback grey
}

def get_cat(feat):
    if feat in ENERGY_FEATS:
        return "energy"
    elif feat in DEMAND_FEATS:
        return "demand"
    elif feat in FOOD_HOUSING_FEATS:
        return "food_housing"
    return "other"

fig, axes = plt.subplots(1, 4, figsize=(11, 3.5))

for i, (h, hlabel) in enumerate(zip(horizons, horizon_labels)):
    ax = axes[i]
    items = data[h]
    labs = [label(f) for f, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    colors = [CAT_COLORS[get_cat(f)] for f, _ in items][::-1]

    ax.barh(range(len(labs)), vals, color=colors, edgecolor="white", height=0.55)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs)
    ax.set_title(hlabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if i == 0:
        ax.set_xlabel("Mean |SHAP|")
    xmax = ax.get_xlim()[1]
    ax.set_xlim(0, xmax * 1.2)

# Legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=CAT_COLORS["energy"], label="Energy/Commodities"),
    Patch(facecolor=CAT_COLORS["demand"], label="Demand/Labor"),
    Patch(facecolor=CAT_COLORS["food_housing"], label="Food/Housing"),
]
fig.legend(handles=legend_elements, loc="lower center", ncol=3, frameon=False,
           fontsize=8, bbox_to_anchor=(0.5, -0.02))

plt.tight_layout(rect=[0, 0.05, 1, 1])

out = os.path.join(BASE, "Output", "Figures", "channel_rotation_horizons.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print(f"Saved: {out}")
plt.close()
