"""Figure 3: R² comparison — levels vs errors vs revisions for all 4 survey targets."""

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

levels = [
    best_r2("michigan_1yr"), best_r2("michigan_5yr"),
    best_r2("spf_1yr"), best_r2("spf_10yr"),
]
errors = [
    best_r2("michigan_1yr_error"), best_r2("michigan_5yr_error"),
    best_r2("spf_1yr_error"), best_r2("spf_10yr_error"),
]
revisions = [
    best_r2("michigan_1yr_revision"), best_r2("michigan_5yr_revision"),
    best_r2("spf_1yr_revision"), best_r2("spf_10yr_revision"),
]

x = np.arange(len(targets))
w = 0.25

fig, ax = plt.subplots(figsize=(7, 4))

bars1 = ax.bar(x - w, levels, w, label="Levels", color="#333333", edgecolor="white")
bars2 = ax.bar(x, errors, w, label="Errors", color="#888888", edgecolor="white")
bars3 = ax.bar(x + w, revisions, w, label="Revisions", color="#cccccc", edgecolor="white")

ax.set_ylabel("Out-of-sample $R^2$")
ax.set_xticks(x)
ax.set_xticklabels(targets)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_ylim(-0.1, 1.05)
ax.legend(frameon=False, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Annotate notable values
ax.annotate(f"{errors[1]:.2f}", xy=(1, errors[1]), ha="center", va="bottom",
            fontsize=7.5, fontweight="bold", color="#555555")
ax.annotate(f"{revisions[0]:.2f}", xy=(x[0] + w, revisions[0]), ha="center",
            va="bottom", fontsize=7.5, fontweight="bold", color="#555555")
ax.annotate(f"{revisions[1]:.2f}", xy=(x[1] + w, max(revisions[1], 0)), ha="center",
            va="bottom", fontsize=7.5, fontweight="bold", color="#555555")

plt.tight_layout()

out = os.path.join(BASE, "Output", "Figures", "r2_levels_errors_revisions.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print(f"Saved: {out}")
plt.close()
