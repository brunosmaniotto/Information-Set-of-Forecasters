"""Figure 9: Hump-shaped disagreement across SPF forecast horizons."""

import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

np.random.seed(42)

mpl.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 11, "xtick.labelsize": 8, "ytick.labelsize": 8.5,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
})

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FORECASTING = os.path.join(BASE, "Output", "Forecasting")


def best_r2(target):
    """Load the best model's R² from summary.json for a given target."""
    path = os.path.join(FORECASTING, target, "summary.json")
    with open(path) as f:
        data = json.load(f)
    best_model = min(data["models"].items(), key=lambda x: x[1]["eval_rmse"])
    return best_model[1]["eval_r2"]


# Load term structure disagreement
ts = pd.read_csv(
    os.path.join(BASE, "Input", "Data", "processed", "spf_disagreement_term_structure.csv"),
    parse_dates=["date"], index_col="date"
)

# Compute mean IQR and STD at each horizon
horizons = ["CPI1", "CPI2", "CPI3", "CPI4", "CPI5"]
horizon_labels = ["CPI1\n(realized)", "CPI2\n(nowcast)", "CPI3\n(1Q ahead)",
                  "CPI4\n(2Q ahead)", "CPI5\n(3Q ahead)"]

mean_iqr = [ts[f"spf_{h.lower()}_iqr"].mean() for h in horizons]
mean_std = [ts[f"spf_{h.lower()}_std"].mean() for h in horizons]

# R² at each horizon (loaded from pipeline output)
r2_iqr = [best_r2(f"spf_{h.lower()}_iqr") for h in horizons]
r2_std = [best_r2(f"spf_{h.lower()}_std") for h in horizons]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))

x = np.arange(len(horizons))

# Panel A: Mean disagreement level (hump shape)
ax1.plot(x, mean_iqr, "o-", color="#333333", linewidth=1.5, markersize=6, label="IQR")
ax1.plot(x, mean_std, "s--", color="#999999", linewidth=1.5, markersize=6, label="STD")
ax1.set_xticks(x)
ax1.set_xticklabels(horizon_labels)
ax1.set_ylabel("Mean disagreement (pp)")
ax1.set_title("Level of Disagreement", fontweight="bold")
ax1.legend(frameon=False)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Panel B: R² (predictability across horizons)
ax2.plot(x, r2_iqr, "o-", color="#333333", linewidth=1.5, markersize=6, label="IQR")
ax2.plot(x, r2_std, "s--", color="#999999", linewidth=1.5, markersize=6, label="STD")
ax2.axhline(0, color="grey", linewidth=0.5, linestyle="--")
ax2.set_xticks(x)
ax2.set_xticklabels(horizon_labels)
ax2.set_ylabel("Out-of-sample $R^2$")
ax2.set_title("Predictability of Disagreement", fontweight="bold")
ax2.legend(frameon=False)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

plt.tight_layout()

out = os.path.join(BASE, "Output", "Figures", "hump_disagreement_term_structure.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print(f"Saved: {out}")
plt.close()
