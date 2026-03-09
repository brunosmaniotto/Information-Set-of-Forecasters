"""Figure 2: TVP coefficient paths for Michigan vs SPF top features."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.dates as mdates
import os

np.random.seed(42)

mpl.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8.5,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

c_mich = "#2166ac"
c_spf = "#b2182b"

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DYN = os.path.join(BASE, "Output", "Dynamics")

# Load Kalman TVP coefficients
mich = pd.read_csv(os.path.join(DYN, "michigan_1yr", "tvp", "kalman_coefs.csv"),
                    index_col=0, parse_dates=True)
spf = pd.read_csv(os.path.join(DYN, "spf_10yr", "tvp", "kalman_coefs.csv"),
                   index_col=0, parse_dates=True)

LABELS = {
    "cpi_energy_yoy": "CPI energy",
    "real_wage_growth": "Real wage growth",
    "cpi_vehicles_yoy": "CPI vehicles",
    "cpi_vehicles_yoy_L1Q": "CPI vehicles (L1Q)",
    "cpi_headline_yoy": "CPI headline",
    "cpi_core_vol_12m": "Core CPI volatility",
    "ppi_commodities_yoy": "PPI commodities",
    "ppi_commodities_yoy_L1Q": "PPI commodities (L1Q)",
    "pce_headline_yoy": "PCE headline",
    "import_prices_yoy": "Import prices",
    "pce_vs_target": "PCE core dev. from 2%",
    "pce_core_yoy": "PCE core",
    "cpi_core_ma_12m": "Core CPI (12m MA)",
    "mortgage_rate_L4Q": "Mortgage rate",
    "dgs10_L4Q": "10-yr Treasury",
    "real_fed_funds_L4Q": "Real fed funds",
}

def label(feat):
    return LABELS.get(feat, feat.replace("_", " ").title())

# Top 3 by mean absolute coefficient (excluding intercept)
mich_feats = mich.drop(columns=["intercept"], errors="ignore")
spf_feats = spf.drop(columns=["intercept"], errors="ignore")
mich_top3 = mich_feats.abs().mean().nlargest(3).index.tolist()
spf_top3 = spf_feats.abs().mean().nlargest(3).index.tolist()

fig, axes = plt.subplots(2, 3, figsize=(10, 5.5), sharex=True)

# Reduce x-axis year ticks
for ax_row in axes:
    for ax in ax_row:
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

# Add row labels as text above each row
fig.text(0.01, 0.97, "Panel A: Michigan 1-Year", fontsize=10,
         fontstyle="italic", ha="left", va="top", transform=fig.transFigure)
fig.text(0.01, 0.49, "Panel B: SPF 10-Year", fontsize=10,
         fontstyle="italic", ha="left", va="top", transform=fig.transFigure)

for i, feat in enumerate(mich_top3):
    ax = axes[0, i]
    ax.plot(mich.index, mich[feat], color=c_mich, linewidth=1.0)
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_title(label(feat))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if i == 0:
        ax.set_ylabel("TVP coefficient")

for i, feat in enumerate(spf_top3):
    ax = axes[1, i]
    ax.plot(spf.index, spf[feat], color=c_spf, linewidth=1.0)
    ax.axhline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_title(label(feat))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if i == 0:
        ax.set_ylabel("TVP coefficient")

plt.tight_layout(rect=[0, 0, 1, 0.95])
fig.subplots_adjust(hspace=0.45)

out = os.path.join(BASE, "Output", "Figures", "tvp_coefficient_paths.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print(f"Saved: {out}")
plt.close()
