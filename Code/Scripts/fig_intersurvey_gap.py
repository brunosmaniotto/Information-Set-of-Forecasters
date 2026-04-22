"""Figure 8: Inter-survey gap time series with structural break dates."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import os

np.random.seed(42)

mpl.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 11, "xtick.labelsize": 8, "ytick.labelsize": 8.5,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load inter-survey data
inter = pd.read_csv(
    os.path.join(BASE, "Input", "Data", "processed", "inter_disagreement.csv"),
    parse_dates=["date"], index_col="date"
)

# Also load oil price for overlay
features = pd.read_csv(
    os.path.join(BASE, "Input", "Data", "processed", "features_imputed.csv"),
    parse_dates=["date"], index_col="date"
)

fig, ax1 = plt.subplots(figsize=(8, 3.5))

# Plot inter-survey gap (Michigan - SPF, 1-year)
gap = inter["inter_level_short"]
ax1.plot(gap.index, gap.values, color="#333333", linewidth=1.2, label="Michigan $-$ SPF (1-Year)")
ax1.axhline(0, color="grey", linewidth=0.5, linestyle="--")
ax1.set_ylabel("Expectation gap (pp)")

# Structural break at 2008Q3
ax1.axvline(pd.Timestamp("2008-07-01"), color="#888888", linewidth=1.0, linestyle="--",
            alpha=0.8, label="Break: 2008Q3 (GFC)")

# Oil price overlay
if "oil_wti_yoy" in features.columns:
    ax2 = ax1.twinx()
    oil = features["oil_wti_yoy"].loc[gap.index[0]:gap.index[-1]]
    ax2.plot(oil.index, oil.values, color="#bbbbbb", linewidth=0.8, alpha=0.6,
             label="Oil price (YoY %)")
    ax2.set_ylabel("Oil price change (%)", color="#888888")
    ax2.tick_params(axis="y", labelcolor="#888888")
    ax2.spines["top"].set_visible(False)

ax1.spines["top"].set_visible(False)

# Combine handles from both axes and place the legend above the plot
h1, l1 = ax1.get_legend_handles_labels()
if "oil_wti_yoy" in features.columns:
    h2, l2 = ax2.get_legend_handles_labels()
else:
    h2, l2 = [], []
ax1.legend(h1 + h2, l1 + l2, frameon=False,
           loc="lower center", bbox_to_anchor=(0.5, 1.02),
           ncol=len(h1 + h2), fontsize=8)

plt.tight_layout()

out = os.path.join(BASE, "Output", "Figures", "intersurvey_gap_regimes.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print(f"Saved: {out}")
plt.close()
