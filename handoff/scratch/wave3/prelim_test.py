"""Real preliminary readings: is the revision from preliminary to final predictable?"""
import numpy as np, pandas as pd, sys
from pathlib import Path
from scipy import stats as st
from Code.Recursive_Evaluation import noise_filter as nf, survey_date as sd

raw = Path("Input/Data/raw"); W3 = Path("/mnt/project-files/forecasters-rebuild/wave3")
pre = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "/tmp/prelim/prelim_clean.csv")
pre.index = pd.PeriodIndex(pre.month, freq="M")
fin = sd.load_michigan_monthly(str(raw)); fin.index = pd.PeriodIndex(fin.index, freq="M")
gas = sd._eia(str(raw), "eia_gasoline_regular_weekly.xls")
within = {}
for m in fin.index:
    a = m.to_timestamp(how="start") - pd.Timedelta(days=1)
    early = sd._mean_between(gas, a - pd.Timedelta(days=5), a + pd.Timedelta(days=12))
    late = sd._mean_between(gas, a + pd.Timedelta(days=12), a + pd.Timedelta(days=26))
    within[m] = 100 * np.log(late / early) if early and late else np.nan
within = pd.Series(within)

def dm(e1, e2, h=1):
    d = e1 ** 2 - e2 ** 2; n = len(d)
    t = d.mean() / np.sqrt(d.var(ddof=1) / n)
    return float(1 - st.t.cdf(t, n - 1))          # one-sided: forecast 2 better than forecast 1

def ols(y, X):
    X = np.column_stack([np.ones(len(y))] + list(X)); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b; n, k = X.shape
    # Newey-West, 3 lags
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, 4):
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None]); S += (1 - L / 4) * (G + G.T)
    V = np.linalg.inv(X.T @ X) @ S @ np.linalg.inv(X.T @ X)
    return b, b / np.sqrt(np.diag(V)), 1 - e.var() / y.var()

rows = []
for col, name, var in [("prelim_1yr", "michigan_1yr", "PX1"), ("prelim_5yr", "michigan_5yr", "PX5")]:
    boot = pd.read_csv(f"Output/NoiseFilter/bootstrap_{name}_median.csv", index_col=0); boot.index = pd.PeriodIndex(boot.index, freq="M")
    r = nf.trailing_variance(boot["se"]); r = r.reindex(fin.index).ffill()
    for fname, path in [("fixed", f"Output/NoiseFilter/filter_{name}_median_pump.csv"), ("moving", W3 / f"filtered_{name}_moving_variance_pump.csv"), ("fixed_nopump", f"Output/NoiseFilter/filter_{name}_median_level.csv"), ("moving_nopump", W3 / f"filtered_{name}_moving_variance_level.csv")]:
        f = pd.read_csv(path, index_col=0); f.index = pd.PeriodIndex(f.index, freq="M")
        d = pd.DataFrame({"final": fin[name], "prev": fin[name].shift(1), "prelim": pre[col], "r": r, "within": within,
                          "nowcast": f["forecast"].astype(float), "K": f["gain"].astype(float)})
        d["rev"] = d.final - d.prelim
        if name == "michigan_5yr" and fname in ("fixed", "moving_nopump"):
            P_ = d.K * d.r / (1 - d.K); KP_ = P_ / (P_ + d.r / 0.6)
            x = (d.prelim + 0.4 * (1 - KP_) * (d.nowcast - d.prelim))
            print(fname, "June 2022:", d.loc["2022-06", ["prev", "prelim", "nowcast", "final"]].round(2).to_dict(), "combined", round(x["2022-06"], 2))
            big = d.loc["2002":"2026"]; big = big[(big.prelim - big.prev).abs() >= 0.25]
            print(pd.DataFrame({"prev": big.prev, "prelim": big.prelim, "combined": x.reindex(big.index).round(2), "final": big.final}).to_string())
        d["gap_now"] = d.nowcast - d.prelim; d["gap_prev"] = d.prev - d.prelim
        full = d.dropna(subset=["final", "prev", "prelim"])
        if fname == "fixed":
            for per, (a, b) in {"1994-2001": ("1994", "2001"), "2002-2024": ("2002", "2024"), "2002-2019": ("2002", "2019"), "2020-2024": ("2020", "2024"), "2025-2026": ("2025", "2026")}.items():
                g = full.loc[a:b]
                if len(g) < 6: continue
                print(f"{name} {per}: n={len(g)} sd(rev)={g.rev.std():.3f} mean={g.rev.mean():+.3f} zero={np.mean(g.rev.abs()<0.05):.2f} mean|rev|={g.rev.abs().mean():.3f} "
                      f"prelim gain vs no-change={1-(g.rev**2).mean()/((g.final-g.prev)**2).mean():.2f} implied phi={(g.r.mean()/(g.r.mean()+(g.rev**2).mean())):.2f} corr(rev, prev-prelim)={np.corrcoef(g.rev,g.gap_prev)[0,1]:.2f}")
        for per, (a, b) in {"2002-2024": ("2002", "2024"), "2002-2019": ("2002", "2019"), "2020-2024": ("2020", "2024"), "2002-2026": ("2002", "2026")}.items():
            g = d.loc[a:b].dropna(subset=["rev", "gap_now", "gap_prev", "r", "K"])
            if len(g) < 20: continue
            b1, t1, r1 = ols(g.rev.to_numpy(), [g.gap_now.to_numpy()])
            b0, t0, r0 = ols(g.rev.to_numpy(), [g.gap_prev.to_numpy()])
            gw = g.dropna(subset=["within"]); b2, t2, r2 = ols(gw.rev.to_numpy(), [gw.gap_now.to_numpy(), gw.within.to_numpy()])
            out = dict(target=name, filter=fname, period=per, n=len(g), slope_now=b1[1], t_now=t1[1], r2_now=r1, slope_prev=b0[1], t_prev=t0[1], r2_prev=r0,
                       slope_within=b2[2], t_within=t2[2], const=b1[0], t_const=t1[0])
            for phi in (0.5, 0.6):
                P = g.K * g.r / (1 - g.K); KP = P / (P + g.r / phi)
                comb = g.prelim + (1 - phi) * (1 - KP) * g.gap_now
                comb_prev = g.prelim + (1 - phi) * (1 - KP) * g.gap_prev
                e0, e1, e2 = g.final - g.prelim, g.final - comb, g.final - comb_prev
                out[f"gain_phi{phi}"] = 1 - (e1 ** 2).mean() / (e0 ** 2).mean(); out[f"p_phi{phi}"] = dm(e0, e1)
                out[f"gain_prev_phi{phi}"] = 1 - (e2 ** 2).mean() / (e0 ** 2).mean()
                out[f"w_phi{phi}"] = float(((1 - phi) * (1 - KP)).mean())
            # weight estimated on past revisions only (expanding, from the first available)
            allg = d.dropna(subset=["rev", "gap_now"]); fc = {}
            for m in g.index:
                past = allg.loc["2002-01":m - 1]
                if len(past) < 36: continue
                w = float((past.gap_now * past.rev).sum() / (past.gap_now ** 2).sum()); fc[m] = g.prelim[m] + w * g.gap_now[m]
            fc = pd.Series(fc); gg = g.loc[fc.index]
            out["gain_recursive"] = 1 - ((gg.final - fc) ** 2).mean() / ((gg.final - gg.prelim) ** 2).mean(); out["p_recursive"] = dm(gg.final - gg.prelim, gg.final - fc); out["n_recursive"] = len(gg)
            rows.append(out)
res = pd.DataFrame(rows); res.to_csv("/tmp/scratch/prelim_real_results.csv", index=False)
pd.set_option("display.width", 280); pd.set_option("display.max_columns", 40)
print(res.round(3).to_string())
