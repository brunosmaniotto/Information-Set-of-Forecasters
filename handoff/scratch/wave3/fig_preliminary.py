import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#cccccc", "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
d = pd.read_csv("Output/Preliminary/revisions.csv", index_col=0)
d = d[(d["filter"] == "moving variance, pump") & (d.index >= "2002-01") & (d.index <= "2024-12")]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
for ax, (name, title) in zip(axes, (("michigan_5yr", "Five to ten years ahead"), ("michigan_1yr", "One year ahead"))):
    g = d[d.target == name].copy()
    g["predicted"] = g.forecast - g.preliminary
    g["bin"] = pd.qcut(g.predicted, 8, labels=False)
    b = g.groupby("bin").agg(x=("predicted", "mean"), y=("revision", "mean"), se=("revision", "sem"), n=("revision", "size"))
    lim = 1.25 * max(abs(b.x).max(), (abs(b.y) + b.se).max())
    ax.axhline(0, color="#bbbbbb", lw=0.8); ax.plot([-lim, lim], [-lim, lim], color="#999999", lw=1.0, ls=(0, (4, 3)))
    ax.errorbar(b.x, b.y, yerr=b.se, fmt="none", ecolor=BLUE, elinewidth=1.2, capsize=0, alpha=0.55)
    ax.plot(b.x, b.y, "o", ms=8, color=BLUE, markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_title(f"{title}  ({len(g)} months)", loc="left", fontsize=10, color=INK, pad=8)
    ax.grid(color="#eeeeee", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("revision forecast when the preliminary is out (points)"); ax.set_ylabel("average revision that followed (points)")
    ax.text(lim * 0.97, -lim * 0.93, "dashed line: revised exactly as forecast", ha="right", va="bottom", fontsize=8, color=MUTED)
    ax.text(-lim * 0.97, lim * 0.04, "flat line: the preliminary\ncannot be improved", ha="left", va="bottom", fontsize=8, color=MUTED)
fig.suptitle("Michigan expected inflation: the revision from preliminary to final against its real-time forecast, 2002 to 2024", x=0.05, ha="left", fontsize=10.5, color=INK)
fig.text(0.05, 0.012, "Each dot is an eighth of the months, grouped by the forecast revision; bars are one standard error. Forecast: the preliminary moved toward the filtered\nsignal by the weight the filter implies with 60% of the sample in the preliminary. No coefficient is estimated on the revisions.", fontsize=7.5, color=MUTED, va="bottom")
fig.tight_layout(rect=(0.02, 0.08, 1, 0.94))
fig.savefig("/mnt/project-files/forecasters-rebuild/wave3/michigan_preliminary_revisions.png", dpi=200)
