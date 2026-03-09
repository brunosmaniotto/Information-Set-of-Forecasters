"""Figure 7: Disagreement asymmetry — R² for Michigan vs SPF disagreement targets."""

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


c_mich = "#2166ac"
c_spf = "#b2182b"

targets = ["1-Year IQR", "1-Year STD", "Long IQR", "Long STD"]
michigan_r2 = [
    best_r2("michigan_1yr_iqr"), best_r2("michigan_1yr_std"),
    best_r2("michigan_5yr_iqr"), best_r2("michigan_5yr_std"),
]
spf_r2 = [
    best_r2("spf_1yr_iqr"), best_r2("spf_1yr_std"),
    best_r2("spf_10yr_iqr"), best_r2("spf_10yr_std"),
]

x = np.arange(len(targets))
w = 0.35

fig, ax = plt.subplots(figsize=(6, 4))

ax.bar(x - w/2, michigan_r2, w, label="Michigan (Household)", color="#333333",
       edgecolor="white")
ax.bar(x + w/2, spf_r2, w, label="SPF (Professional)", color="#bbbbbb",
       edgecolor="white")

ax.set_ylabel("Out-of-sample $R^2$")
ax.set_xticks(x)
ax.set_xticklabels(targets)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_ylim(-0.1, 1.0)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

out = os.path.join(BASE, "Output", "Figures", "disagreement_asymmetry_r2.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print(f"Saved: {out}")
plt.close()
