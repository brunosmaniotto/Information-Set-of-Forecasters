"""Which kind of macro information carries predictive content?

Re-runs the recursive evaluation with one category of features at a time
(consumer prices, energy and commodities, labor, activity, financial and
policy, sentiment and housing). The answer is in out-of-sample accuracy
against the benchmark of the same information set, so it does not rest on an
attribution method.

    python -m Code.Recursive_Evaluation.run_categories --jobs 4

Writes Output/Recursive/categories.csv.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .categories import CATEGORY_PREFIXES, restrict_to_category
from .design import HEADLINE_TARGETS, TARGETS, build_target_data
from .engine import N_TRIALS, recursive_predict, tune
from . import stats

MODELS = ["ridge", "elastic_net", "lightgbm", "random_forest"]


def _task(target, info_set, category, model, data_dir, out_dir, seed, eval_start=None,
          feature_lead=0):
    cache = Path(out_dir) / target / "category_tasks" / f"{info_set}__{category}__{model}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    t0 = time.time()
    data = build_target_data(TARGETS[target], Path(data_dir), eval_start=eval_start,
                             feature_lead=feature_lead)
    full = data
    if category != "all":
        data = restrict_to_category(data, category)
    y = full.y[full.eval_start:]
    d = full.spec.delay
    out = {"target": target, "kind": full.spec.kind, "info_set": info_set,
           "category": category, "model": model, "n_features": data.X.shape[1]}
    try:
        params = tune(data, info_set, model, n_trials=N_TRIALS[model], seed=seed)
        p = recursive_predict(data, info_set, model, params, seed=seed)
        no_change = recursive_predict(full, "own", "no_change", refit_every=1)
        hist_mean = recursive_predict(full, "own", "hist_mean", refit_every=1)
        out["rmse"] = stats.rmse(y, p)
        for name, b in (("no_change", no_change), ("hist_mean", hist_mean)):
            out[f"r2_vs_{name}"] = stats.oos_r2(y, p, b)
            out[f"dm_p_vs_{name}"] = stats.diebold_mariano(y, p, b, d)["p_value"]
            out[f"cw_p_vs_{name}"] = stats.clark_west(y, p, b, d)["p_value"]
        if full.spec.kind == "error":
            zero = np.zeros_like(y)
            out["r2_vs_zero"] = stats.oos_r2(y, p, zero)
            out["cw_p_vs_zero"] = stats.clark_west(y, p, zero, d)["p_value"]
        out["forecasts"] = [float(v) for v in p]
        out["error"] = None
    except Exception as exc:
        out["error"] = repr(exc)[:300]
    out["seconds"] = round(time.time() - t0, 1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", nargs="*", default=[t.name for t in HEADLINE_TARGETS])
    ap.add_argument("--info-sets", nargs="*", default=["macro", "macro_own"])
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--out-dir", default="Output/Recursive")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-start", default=None)
    ap.add_argument("--feature-lead", type=int, default=0,
                    help="DIAGNOSTIC: use features dated this many quarters later")
    args = ap.parse_args()
    categories = ["all"] + list(CATEGORY_PREFIXES)
    tasks = [(t, i, c, m) for t in args.targets for i in args.info_sets
             for c in categories for m in args.models]
    print(f"{len(tasks)} tasks", flush=True)
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(_task)(t, i, c, m, args.data_dir, args.out_dir, args.seed, args.eval_start,
                       args.feature_lead)
        for t, i, c, m in tasks)
    frame = pd.DataFrame([{k: v for k, v in r.items() if k != "forecasts"} for r in results])
    path = Path(args.out_dir) / "categories.csv"
    frame.to_csv(path, index=False)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
