"""Exploratory: can a machine beat the surveys for year-ahead CPI inflation in real time?
Every forecast is dated to the survey (Michigan: day 21 of the month; SPF: the deadline) and uses only
data and vintages of that date. Scratch, not in the repo."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from Code.Recursive_Evaluation import survey_date as sd, stats
from Code.Recursive_Evaluation.engine import N_TRIALS, recursive_predict, tune

DATA, RAW, OUT = "Input/Data", "Input/Data/raw", Path("/tmp/sections")
PC = {"pc_headline_unemployment": ["cpi_yoy", "unrate_level"], "pc_core_unemployment": ["core_yoy", "unrate_level"],
      "pc_headline_unemployment_change": ["cpi_yoy", "unrate_chg_12m"], "pc_headline_employment": ["cpi_yoy", "cpi_3m_ann", "unrate_level", "emp_yoy"]}
ML = ["ridge", "elastic_net", "random_forest", "lightgbm"]


def engine_forecast(freq, model, columns):
    """Direct forecast of realized inflation from features of the survey date (no survey among them)."""
    s, real, feats, delay, start, step = setup(freq)
    zero = pd.Series(0.0, index=s.index)
    d = sd._error_target_data("inflation", "inflation", zero, real, feats, delay, start, None, columns)
    params = {} if model == "ols" else tune(d, "macro", model, n_trials=N_TRIALS[model], cv_step=2 * step if freq == "M" else step, seed=42)
    p = recursive_predict(d, "macro", model, params, refit_every=step, seed=42)
    return pd.Series(-p, index=d.quarters[d.eval_start:])


def setup(freq):
    real_m, real_q = sd.realized_inflation(RAW)
    if freq == "M":
        return (sd.load_michigan_monthly(RAW)["michigan_1yr"].dropna(), real_m, sd.michigan_features(DATA, 21, "1992-01", "2026-10"), 13,
                pd.Period("2002-01", freq="M"), 3)
    return sd.load_spf_levels(RAW)["spf_1yr"].dropna(), real_q, sd.spf_features(DATA), 5, pd.Period("2002Q1", freq="Q"), 4


def monthly_data(asof):
    cpi = np.log(sd._vintage(sd._rtdsm(RAW, "rtdsm_pcpimvmd.xlsx"), "PCPI", asof, False))
    ip = np.log(sd._vintage(sd._rtdsm(RAW, "rtdsm_iptmvmd.xlsx"), "IPT", asof, False))
    emp = np.log(sd._vintage(sd._rtdsm(RAW, "rtdsm_employmvmd.xlsx"), "EMPLOY", asof, False))
    u = sd._alfred_asof(RAW, "UNRATE", asof)
    d = pd.DataFrame({"infl": 1200 * cpi.diff(), "u": u, "ip": 1200 * ip.diff(), "emp": 1200 * emp.diff()}).dropna()
    return cpi, d["1985-01":]


def bvar_path(d, steps, lags=6, lam=0.2, theta=0.5):
    """Minnesota-prior VAR, posterior mean equation by equation, iterated."""
    Y = d.to_numpy(float); n, k = Y.shape
    X = np.column_stack([np.ones(n - lags)] + [Y[lags - l:n - l] for l in range(1, lags + 1)]); T = Y[lags:]
    sig = np.array([np.std(np.diff(Y[:, j])) if j == 1 else np.std(Y[1:, j] - np.polyval(np.polyfit(Y[:-1, j], Y[1:, j], 1), Y[:-1, j])) for j in range(k)])
    B = np.zeros((X.shape[1], k))
    for i in range(k):
        b0 = np.zeros(X.shape[1]); prec = np.zeros(X.shape[1]); prec[0] = 1e-8
        if i == 1: b0[1 + i] = 1.0                                   # unemployment: random walk prior; growth rates: zero
        for l in range(1, lags + 1):
            for j in range(k):
                sdv = lam / l if j == i else lam * theta * sig[i] / sig[j] / l
                prec[1 + (l - 1) * k + j] = 1 / sdv ** 2
        A = X.T @ X / sig[i] ** 2 + np.diag(prec)
        B[:, i] = np.linalg.solve(A, X.T @ T[:, i] / sig[i] ** 2 + prec * b0)
    hist = list(Y[-lags:]); out = []
    for _ in range(steps):
        x = np.concatenate([[1.0]] + [hist[-l] for l in range(1, lags + 1)]); y = x @ B
        out.append(y); hist.append(y)
    return np.array(out)[:, 0]


def ima_level(x):
    """Exponential smoothing of monthly inflation, gain chosen on the last ten years (reduced form of the trend model)."""
    best = None
    for g in (0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.24, 0.32):
        lev = x.iloc[:24].mean(); err = []
        for v in x.iloc[24:]:
            err.append(v - lev); lev += g * (v - lev)
        sse = np.sum(np.square(err[-120:]))
        if best is None or sse < best[0]: best = (sse, lev)
    return best[1]


def year_ahead(cpi_log, monthly_forecast, period):
    """Inflation of the survey's target period from known log prices and forecast monthly inflation (annual rate)."""
    last = cpi_log.index[-1]
    path = cpi_log.copy()
    lv = path.iloc[-1]
    for h, v in enumerate(monthly_forecast, 1):
        lv += v / 1200; path.loc[last + h] = lv
    P = np.exp(path)
    if period.freqstr.startswith("M"):
        return 100 * (P[period + 12] / P[period] - 1)
    a = P[(period + 4).asfreq("M", how="start"):(period + 4).asfreq("M", how="end")].mean()
    b = P[period.asfreq("M", how="start"):period.asfreq("M", how="end")].mean()
    return 100 * (a / b - 1)


def structural(freq):
    s, real, feats, delay, start, step = setup(freq)
    deadlines = sd.load_spf_deadlines(RAW)["deadline"]
    lev10 = sd.load_spf_levels(RAW)["spf_10yr"]
    rows = {}
    for t in feats.index[feats.index >= start]:
        asof = t.to_timestamp() + pd.Timedelta(days=20) if freq == "M" else deadlines[t]
        cpi, d = monthly_data(asof)
        steps = 30
        var = year_ahead(cpi, bvar_path(d, steps), t)
        ima = year_ahead(cpi, np.repeat(ima_level(d["infl"]), steps), t)
        tau = feats.loc[t, "spf_10yr_latest"] if freq == "M" else lev10.shift(1).get(t, np.nan)
        glide = tau + 0.196 * (feats.loc[t, "cpi_3m_ann"] - tau)
        rows[t] = {"small VAR (Minnesota prior)": var, "smoothed inflation (IMA)": ima, "glide path to SPF ten-year": glide,
                   "past-year inflation": feats.loc[t, "cpi_yoy"]}
    return pd.DataFrame(rows).T


def nw(y, X, lags):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; e = y - X @ b
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None]); S += (1 - L / (lags + 1)) * (G + G.T)
    V = np.linalg.inv(X.T @ X) @ S @ np.linalg.inv(X.T @ X)
    return b, np.sqrt(np.diag(V))


if __name__ == "__main__":
    tasks = [(f, "ols", cols, name) for f in "MQ" for name, cols in PC.items()] + [(f, m, None, "ml_" + m) for f in "MQ" for m in ML]
    res = Parallel(n_jobs=4, verbose=5)(delayed(engine_forecast)(f, m, c) for f, m, c, _ in tasks)
    err = pd.read_csv("Output/SurveyDate_errors_v3/forecasts.csv"); err = err[(err.feature_set == "all") & (err.model == "median_of_models")]
    out = []
    for freq, label, tgt in (("M", "Michigan", "michigan_1yr_error"), ("Q", "SPF", "spf_1yr_error")):
        s, real, feats, delay, start, step = setup(freq)
        F = structural(freq)
        eng = {name: r for (f, m, c, name), r in zip(tasks, res) if f == freq}
        F["Phillips curves (average of four)"] = pd.DataFrame({k: v for k, v in eng.items() if k.startswith("pc_")}).mean(axis=1)
        F["machine learning, no survey"] = pd.DataFrame({k: v for k, v in eng.items() if k.startswith("ml_")}).median(axis=1)
        g = err[err.target == tgt].copy(); g.index = pd.PeriodIndex(g.period, freq=freq)
        F["machine learning correcting the survey"] = s.reindex(g.index) - g.forecast
        F["average of all models"] = F[["small VAR (Minnesota prior)", "smoothed inflation (IMA)", "glide path to SPF ten-year", "Phillips curves (average of four)", "machine learning, no survey"]].mean(axis=1)
        F["survey"] = s; F["realized"] = real
        e = (s - real); known = e.shift(delay)
        F["survey, past bias removed"] = s - known.expanding(min_periods=24).mean().reindex(F.index)
        F.to_csv(OUT / f"race_forecasts_{label}.csv")
        h = delay
        for per, (a, z) in {"2002-2024": ("2002", "2024"), "2002-2019": ("2002", "2019"), "2020-2024": ("2020", "2024")}.items():
            m = F[a:z].dropna()
            y, sv = m["realized"].to_numpy(), m["survey"].to_numpy()
            for c in F.columns:
                if c in ("realized",): continue
                p = m[c].to_numpy()
                row = {"survey": label, "period": per, "n": len(m), "forecast": c, "rmse": stats.rmse(y, p), "bias": float((p - y).mean())}
                if c != "survey":
                    row["rmse_ratio_to_survey"] = row["rmse"] / stats.rmse(y, sv)
                    row["p_model_beats_survey"] = stats.diebold_mariano(y, p, sv, h)["p_value"]
                    row["p_survey_beats_model"] = stats.diebold_mariano(y, sv, p, h)["p_value"]
                    b, se = nw(y - p, np.column_stack([np.ones(len(y)), sv - p]), h - 1)
                    row["weight_on_survey"] = b[1]; row["t_weight_zero"] = b[1] / se[1]; row["t_weight_one"] = (b[1] - 1) / se[1]
                out.append(row)
    t = pd.DataFrame(out); t.to_csv(OUT / "race_scores.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
