"""Nowcast the SPF medians with the composition of the panel held fixed.

Targets: the published median, and an index that cumulates the change of the
median among forecasters who answered both this quarter and the last one
(`matched`), and one that cumulates the median individual revision (`revision`).
"""
import warnings; warnings.filterwarnings("ignore")
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from Code.Recursive_Evaluation import survey_date as sd, run_survey_date as rs, stats
from Code.Recursive_Evaluation.engine import N_TRIALS, recursive_predict, tune

raw = "Input/Data/raw"
ORIGINAL = sd.load_spf_levels
def patch():
    if getattr(sd, "_patched", False): return
    panel = pd.read_csv("/tmp/spf_panel_noise.csv", header=[0, 1], index_col=0)
    panel.index = pd.PeriodIndex(panel.index, freq="Q")
    levels = ORIGINAL(raw).copy()
    for name in ("spf_1yr", "spf_10yr"):
        base = levels[name]["1991Q4"]
        for kind, col in (("matched", "change_stayers"), ("revision", "median_revision")):
            levels[f"{name}_{kind}"] = base + panel[(name, col)].cumsum()
    sd.load_spf_levels = lambda raw_dir: levels          # build_spf_deadline reads the module attribute
    sd._patched = True
OUT = Path("Output/SPF_matched"); (OUT / "tasks").mkdir(parents=True, exist_ok=True)

def task(target, feature_set, model, seed=42):
    cache = OUT / "tasks" / f"{target}__{feature_set}__{model}.json"
    if cache.exists(): return json.loads(cache.read_text())
    patch()
    kw = {}
    if feature_set == "pump": kw["columns"] = ["gas_chg"]
    elif feature_set not in ("all", "own"): kw["categories"] = [feature_set]
    data = sd.build_spf_deadline(target, Path("Input/Data"), **kw)
    if model in ("no_change", "ar_direct"):
        p = recursive_predict(data, "own", model, refit_every=1)
    else:
        params = {} if model == "ols" else tune(data, "macro_own", model, n_trials=N_TRIALS[model], cv_step=4, seed=seed)
        p = recursive_predict(data, "macro_own", model, params, refit_every=4, seed=seed)
    out = {"target": target, "feature_set": feature_set, "model": model, "forecasts": [float(v) for v in p],
           "periods": [str(q) for q in data.quarters[data.eval_start:]], "actual": [float(v) for v in data.y[data.eval_start:]]}
    cache.write_text(json.dumps(out)); return out

targets = [f"{n}{k}" for n in ("spf_1yr", "spf_10yr") for k in ("", "_matched", "_revision")]
tasks = []
for t in targets:
    tasks += [(t, "own", "no_change"), (t, "own", "ar_direct"), (t, "pump", "ols")]
    tasks += [(t, fs, m) for fs in ("energy", "consumer_prices", "financial", "other_survey") for m in rs.SMALL_MODELS]
    tasks += [(t, "all", m) for m in rs.ALL_MODELS]
res = Parallel(n_jobs=4, verbose=1)(delayed(task)(*t) for t in tasks)
rows = []
for t in targets:
    r = {(x["feature_set"], x["model"]): x for x in res if x["target"] == t}
    y = np.array(r[("own", "no_change")]["actual"]); nc = np.array(r[("own", "no_change")]["forecasts"])
    idx = pd.PeriodIndex(r[("own", "no_change")]["periods"], freq="Q")
    sets = {"own past": np.array(r[("own", "ar_direct")]["forecasts"]), "pump": np.array(r[("pump", "ols")]["forecasts"])}
    for fs in ("energy", "consumer_prices", "financial", "other_survey", "all"):
        sets[fs] = np.median([np.array(v["forecasts"]) for (f, m), v in r.items() if f == fs], axis=0)
    for fs, p in sets.items():
        row = {"target": t, "set": fs, "sd_change": np.sqrt(((y - nc) ** 2).mean()), "r2": stats.oos_r2(y, p, nc), "dm_p": stats.diebold_mariano(y, p, nc)["p_value"]}
        for lab, (a, z) in {"02-07": (2002, 2007), "08-14": (2008, 2014), "15-19": (2015, 2019), "20-": (2020, 2030)}.items():
            m = (idx.year >= a) & (idx.year <= z); row[lab] = stats.oos_r2(y[m], p[m], nc[m])
        rows.append(row)
tab = pd.DataFrame(rows); tab.to_csv(OUT / "results.csv", index=False)
pd.set_option("display.width", 200); print(tab.round(3).to_string(index=False))
