"""Figure 5: Benchmark hierarchy — R² across Oracle, PC-BMA, BVAR for each survey target."""

import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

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


targets = ["Michigan\n1-Year", "Michigan\n5-Year", "SPF\n1-Year", "SPF\n10-Year"]

surveys = ["michigan_1yr", "michigan_5yr", "spf_1yr", "spf_10yr"]
oracle = [best_r2(f"{s}_gap_oracle") for s in surveys]
pcbma = [best_r2(f"{s}_gap_pcbma") for s in surveys]
bvar = [best_r2(f"{s}_gap_bvar") for s in surveys]

x = np.arange(len(targets))
w = 0.25

fig, ax = plt.subplots(figsize=(7, 4))

ax.bar(x - w, oracle, w, label="ML Oracle", color="#333333", edgecolor="white")
ax.bar(x, pcbma, w, label="PC-BMA", color="#888888", edgecolor="white")
ax.bar(x + w, bvar, w, label="BVAR", color="#cccccc", edgecolor="white")

ax.set_ylabel("Out-of-sample $R^2$")
ax.set_xticks(x)
ax.set_xticklabels(targets)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_ylim(-0.25, 0.95)
ax.legend(frameon=False, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

out = os.path.join(BASE, "Output", "Figures", "benchmark_hierarchy_r2.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print(f"Saved: {out}")
plt.close()
