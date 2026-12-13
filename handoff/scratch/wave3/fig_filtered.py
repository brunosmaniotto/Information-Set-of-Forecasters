import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#cccccc", "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(2, 1, figsize=(8.2, 6.6), sharex=True)
for ax, (name, title) in zip(axes, (("michigan_5yr", "Five to ten years ahead"), ("michigan_1yr", "One year ahead"))):
    f = pd.read_csv(f"Output/NoiseFilter/ucsv_{name}_pump.csv", index_col=0)["2002-01":"2026-10"]
    t = pd.PeriodIndex(f.index, freq="M").to_timestamp()
    ax.plot(t, f.published, color=ORANGE, lw=1.0, solid_capstyle="round")
    ax.plot(t, f.filtered, color=BLUE, lw=2.0, solid_capstyle="round")
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=6)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(length=0); ax.set_ylabel("percent")
    hi = f.published.iloc[-1] >= f.filtered.iloc[-1]
    end = t[-1] + pd.Timedelta(days=60)
    d = 0.12 * (f.published.max() - f.published.min()) / 3
    ax.text(end, f.published.iloc[-1] + (d if hi else -d), "published", color=INK, va="center", fontsize=8.5)
    ax.text(end, f.filtered.iloc[-1] + (-d if hi else d), "filtered", color=INK, va="center", fontsize=8.5)
    ax.plot([end - pd.Timedelta(days=45)], [f.published.iloc[-1] + (d if hi else -d)], marker="o", ms=4, color=ORANGE, clip_on=False)
    ax.plot([end - pd.Timedelta(days=45)], [f.filtered.iloc[-1] + (-d if hi else d)], marker="o", ms=4, color=BLUE, clip_on=False)
    ax.set_xlim(t[0], t[-1] + pd.Timedelta(days=700))
fig.suptitle("Michigan median expected inflation: published and filtered in real time, 2002 to October 2026", x=0.07, ha="left", fontsize=11, color=INK)
fig.text(0.07, 0.015, "Filtered: sampling variance taken from the individual answers, signal with a pump-price term and a moving variance, nothing estimated.\nNo individual answers after 2024 in our file, so the sampling variance of 2025 and 2026 is the last one known.", fontsize=7.5, color=MUTED, va="bottom")
fig.tight_layout(rect=(0.03, 0.06, 1, 0.96))
fig.savefig("/mnt/project-files/forecasters-rebuild/wave3/michigan_published_and_filtered.png", dpi=200)
