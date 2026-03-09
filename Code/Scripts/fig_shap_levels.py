"""Generate SHAP bar chart: 2x2 grid, Michigan 1yr vs SPF 10yr, levels + expected changes."""

import os
import pickle
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

np.random.seed(42)

# Add project root to path so pickle can resolve Code.* modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# --- Human-readable label mapping ---
LABELS = {
    "retail_sales_yoy": "Retail sales",
    "personal_income_yoy_L1Q": "Personal income",
    "mortgage_rate_L4Q": "Mortgage rate",
    "fed_funds_qoq": "Fed funds",
    "cpi_energy_yoy": "CPI energy",
    "policy_uncertainty_vol_12m": "Policy uncert. vol.",
    "vix_ma_12m": "VIX (12m MA)",
    "cpi_shelter_yoy_L4Q": "CPI shelter",
    "nonfarm_payrolls_mom_L1Q": "Nonfarm payrolls",
    "real_fed_funds_L4Q": "Real fed funds",
    "case_shiller_yoy_L4Q": "Case-Shiller",
    "unemployment_gap_ma_4q": "Unemployment gap",
    "avg_hourly_earnings_yoy_L4Q": "Avg. hourly earnings",
    "policy_uncertainty_ma_12m": "Policy uncert. (MA)",
    "policy_uncertainty_L4Q": "Policy uncert.",
    "cpi_headline_ma_12m": "CPI headline (MA)",
    "cpi_headline_yoy": "CPI headline",
    "cpi_headline_yoy_L1Q": "CPI headline (L1Q)",
    "gas_price_qoq_L1Q": "Gasoline price",
}

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHAP_DIR = os.path.join(BASE, "Output", "Interpretability", "shap")


def label(feat):
    return LABELS.get(feat, feat.replace("_", " ").title())


def load_consensus_shap(target, n=7):
    """Load SHAP from all available models for a target and return consensus top-n."""
    target_dir = os.path.join(SHAP_DIR, target)
    if not os.path.exists(target_dir):
        return []
    pkl_files = sorted(f for f in os.listdir(target_dir) if f.endswith("_shap.pkl"))
    if not pkl_files:
        return []
    # Average feature importance across all available models
    all_importances = {}
    n_models = 0
    for pkl_file in pkl_files:
        with open(os.path.join(target_dir, pkl_file), "rb") as f:
            result = pickle.load(f)
        for feat, imp in result.feature_importance.items():
            all_importances[feat] = all_importances.get(feat, 0.0) + abs(imp)
        n_models += 1
    if n_models > 0:
        all_importances = {k: v / n_models for k, v in all_importances.items()}
    top = sorted(all_importances.items(), key=lambda x: x[1], reverse=True)[:n]
    return top


# --- Load data from pipeline output ---
levels = {
    "Michigan 1yr": load_consensus_shap("michigan_1yr", 7),
    "SPF 10yr": load_consensus_shap("spf_10yr", 7),
}

changes = {
    "Michigan 1yr": load_consensus_shap("michigan_1yr_expected_change", 7),
    "SPF 10yr": load_consensus_shap("spf_10yr_expected_change", 7),
}

# --- Style ---
mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 11,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "text.usetex": False,
})

c_mich = "#2166ac"
c_spf = "#b2182b"

fig, axes = plt.subplots(2, 2, figsize=(8, 5))

targets = ["Michigan 1yr", "SPF 10yr"]
colors = [c_mich, c_spf]

for row, (data, row_label) in enumerate([(levels, "Levels"), (changes, "Expected Changes")]):
    for col, tgt in enumerate(targets):
        ax = axes[row, col]
        items = data[tgt]
        labs = [label(f) for f, _ in items][::-1]
        vals = [v for _, v in items][::-1]
        ax.barh(range(len(labs)), vals, color=colors[col], edgecolor="white",
                height=0.65, alpha=0.85 if row == 0 else 0.65)
        ax.set_yticks(range(len(labs)))
        ax.set_yticklabels(labs)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if row == 0:
            ax.set_title(tgt, fontweight="bold")
        if row == 1:
            ax.set_xlabel("Mean |SHAP|")

        # Set individual x-limits
        xmax = ax.get_xlim()[1]
        ax.set_xlim(0, xmax * 1.10)

plt.tight_layout(w_pad=2.5, h_pad=3.0)

# Row labels
top_a = axes[0, 0].get_position().y1
top_b = axes[1, 0].get_position().y1
fig.text(0.5, top_a + 0.04, "Panel A: Levels", fontsize=10, fontstyle="italic",
         ha="center", va="bottom")
fig.text(0.5, top_b + 0.04, "Panel B: Expected Changes", fontsize=10, fontstyle="italic",
         ha="center", va="bottom")

out = os.path.join(BASE, "Output", "Figures", "shap_levels_michigan_vs_spf.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
fig.savefig(out.replace(".png", ".pdf"))
print(f"Saved: {out}")
plt.close()
