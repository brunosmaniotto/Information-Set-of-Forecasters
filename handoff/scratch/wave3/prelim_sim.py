"""Once a preliminary reading is out, does the filter still help forecast the final one?

No file of preliminary readings exists here, so a preliminary is rebuilt from
the individual answers: a random share phi of the month's respondents. The
final reading is the published one (all respondents). This ignores that the
real preliminary sample is the early interviews of the month.

Forecasts of the final reading of month t:
  no change      final of t-1
  nowcast        the filter's forecast before any answer of month t (day 21 information)
  preliminary    the preliminary median itself
  combined       preliminary + (1-phi)(1-K_P)(nowcast - preliminary), where
                 K_P = P/(P + r/phi) is the filter's gain for an observation with
                 the preliminary's sampling variance. Nothing is estimated.
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
from Code.Recursive_Evaluation import noise_filter as nf

raw = Path("Input/Data/raw")
micro = nf.load_michigan_micro(raw)
W3 = Path("/mnt/project-files/forecasters-rebuild/wave3")
rows, series = [], []
for var, name in [("PX1", "michigan_1yr"), ("PX5", "michigan_5yr")]:
    ans = nf.valid_answers(micro, var)
    boot = pd.read_csv(f"Output/NoiseFilter/bootstrap_{name}_median.csv", index_col=0)
    boot.index = pd.PeriodIndex(boot.index, freq="M")
    r = nf.trailing_variance(boot["se"])
    final = boot["value"]
    filters = {
        "fixed": pd.read_csv(f"Output/NoiseFilter/filter_{name}_median_pump.csv", index_col=0),
        "moving": pd.read_csv(W3 / f"filtered_{name}_moving_variance_pump.csv", index_col=0),
    }
    for f in filters.values():
        f.index = pd.PeriodIndex(f.index, freq="M")
    groups = {m: (g["x"].to_numpy(float), g["w"].to_numpy(float)) for m, g in ans.groupby("month", sort=True)}
    for phi in (0.6, 0.4):
        for seed in range(20):
            rng = np.random.default_rng(1000 * seed + int(phi * 10))
            prelim = {}
            for m, (x, w) in groups.items():
                if m not in final.index:
                    continue
                k = int(round(phi * len(x)))
                i = rng.permutation(len(x))[:k]
                prelim[m] = nf.weighted_quantile(x[i], w[i], 0.5)
            prelim = pd.Series(prelim)
            for fname, f in filters.items():
                d = pd.DataFrame({"final": final, "prev": final.shift(1), "prelim": prelim, "r": r,
                                  "nowcast": f["forecast"].astype(float), "K": f["gain"].astype(float)}).loc["2002-01":"2024-12"].dropna()
                P = d.K * d.r / (1 - d.K)                    # prior variance of the signal
                KP = P / (P + d.r / phi)
                d["combined"] = d.prelim + (1 - phi) * (1 - KP) * (d.nowcast - d.prelim)
                d["weight"] = (1 - phi) * (1 - KP)
                d["toward_prev"] = d.prelim + (1 - phi) * (1 - KP) * (d.prev - d.prelim)   # same weight, last final as the prior
                d["mix_raw"] = d.prelim + (1 - phi) * (d.nowcast - d.prelim)                # rest of sample = nowcast, no update
                for per, (a, b) in {"2002-24": ("2002", "2024"), "2002-07": ("2002", "2007"), "2008-14": ("2008", "2014"),
                                    "2015-19": ("2015", "2019"), "2020-24": ("2020", "2024")}.items():
                    g = d.loc[a:b]
                    mse = {c: float(((g.final - g[c]) ** 2).mean()) for c in ["prev", "nowcast", "prelim", "combined", "toward_prev", "mix_raw"]}
                    # revision regression: final - prelim on nowcast - prelim (in sample, for the slope only)
                    xx, yy = g.nowcast - g.prelim, g.final - g.prelim
                    rows.append(dict(target=name, phi=phi, seed=seed, filter=fname, period=per, n=len(g), **{"mse_" + k: v for k, v in mse.items()},
                                     slope=float((xx * yy).sum() / (xx ** 2).sum()), weight=float(g.weight.mean()),
                                     corr=float(np.corrcoef(xx, yy)[0, 1]), sd_revision=float(yy.std())))
out = pd.DataFrame(rows)
out.to_csv("/tmp/scratch/prelim_sim.csv", index=False)
a = out.groupby(["target", "phi", "filter", "period"], sort=False).mean(numeric_only=True)
a["prelim_vs_nochange"] = 1 - a.mse_prelim / a.mse_prev
a["nowcast_vs_nochange"] = 1 - a.mse_nowcast / a.mse_prev
a["combined_vs_prelim"] = 1 - a.mse_combined / a.mse_prelim
a["towardprev_vs_prelim"] = 1 - a.mse_toward_prev / a.mse_prelim
a["combined_vs_towardprev"] = 1 - a.mse_combined / a.mse_toward_prev
wins = out.assign(win=out.mse_combined < out.mse_prelim).groupby(["target", "phi", "filter", "period"], sort=False).win.sum()
a["wins_of_20"] = wins
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
a=a.reset_index(); a=a[a.period.isin(["2002-24"])]
print(a[["target","phi","filter","prelim_vs_nochange", "combined_vs_prelim", "towardprev_vs_prelim","combined_vs_towardprev", "wins_of_20", "weight", "slope", "corr"]].round(3).to_string())
a.to_csv("/tmp/scratch/prelim_sim_summary.csv",index=False)
