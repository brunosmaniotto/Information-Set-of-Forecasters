"""Run the recursive evaluation.

    python -m Code.Recursive_Evaluation.run --jobs 4
    python -m Code.Recursive_Evaluation.run --targets michigan_1yr spf_1yr --jobs 2

Writes, under Output/Recursive/<target>/:
    forecasts.csv   realized values and every forecast for the evaluation sample
    metrics.csv     accuracy and tests for every (information set, model)
    params.json     tuned hyperparameters
and Output/Recursive/summary.csv with all targets stacked.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .design import HEADLINE_TARGETS, TARGETS, build_target_data
from .engine import models_for, recursive_predict, tune
from . import stats

INFO_SETS = ["own", "macro", "macro_own"]


def _task(target, info_set, model, data_dir, out_dir, refit_every, trial_scale, seed,
          eval_start=None, feature_lead=0):
    cache = Path(out_dir) / target / "tasks" / f"{info_set}__{model}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    t0 = time.time()
    data = build_target_data(TARGETS[target], Path(data_dir), eval_start=eval_start,
                             feature_lead=feature_lead)
    result = {"target": target, "info_set": info_set, "model": model}
    try:
        from .engine import N_TRIALS
        n_trials = max(2, int(round(N_TRIALS.get(model, 10) * trial_scale)))
        params = tune(data, info_set, model, n_trials=n_trials, seed=seed)
        preds = recursive_predict(
            data, info_set, model, params,
            refit_every=1 if info_set == "own" else refit_every, seed=seed)
        result.update(params=params, forecasts=[float(v) for v in preds], error=None)
    except Exception as exc:  # recorded, never silently replaced by another model
        result.update(params={}, forecasts=None, error=repr(exc)[:500])
    result["seconds"] = round(time.time() - t0, 1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(result))
    return result


def _summarise(target, results, data_dir, out_dir, eval_start=None):
    data = build_target_data(TARGETS[target], Path(data_dir), eval_start=eval_start)
    spec = data.spec
    y = data.y[data.eval_start:]
    quarters = data.quarters[data.eval_start:]
    frame = pd.DataFrame({"quarter": quarters.astype(str), "realized": y})
    by_key = {(r["info_set"], r["model"]): r for r in results}
    for (info, model), r in by_key.items():
        if r["forecasts"] is not None:
            frame[f"{info}__{model}"] = r["forecasts"]
    bench = {name: frame.get(f"own__{name}") for name in ("no_change", "hist_mean", "zero")}
    rows = []
    for (info, model), r in by_key.items():
        row = {"target": target, "kind": spec.kind, "delay": spec.delay,
               "info_set": info, "model": model, "n_eval": len(y),
               "eval_start": str(quarters[0]), "eval_end": str(quarters[-1]),
               "sd_realized": float(np.std(y)), "error": r["error"], "seconds": r["seconds"]}
        if r["forecasts"] is not None:
            p = np.asarray(r["forecasts"])
            row["rmse"] = stats.rmse(y, p)
            row["mae"] = float(np.mean(np.abs(y - p)))
            for name, b in bench.items():
                if b is None or f"{info}__{model}" == f"own__{name}":
                    continue
                b = b.to_numpy()
                row[f"r2_vs_{name}"] = stats.oos_r2(y, p, b)
                row[f"dm_p_vs_{name}"] = stats.diebold_mariano(y, p, b, spec.delay)["p_value"]
                row[f"cw_p_vs_{name}"] = stats.clark_west(y, p, b, spec.delay)["p_value"]
        rows.append(row)
    metrics = pd.DataFrame(rows).sort_values(["info_set", "rmse"])
    tdir = Path(out_dir) / target
    tdir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(tdir / "forecasts.csv", index=False)
    metrics.to_csv(tdir / "metrics.csv", index=False)
    (tdir / "params.json").write_text(json.dumps(
        {f"{k[0]}__{k[1]}": r["params"] for k, r in by_key.items()}, indent=1))
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", nargs="*", default=[t.name for t in HEADLINE_TARGETS])
    ap.add_argument("--info-sets", nargs="*", default=INFO_SETS)
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--out-dir", default="Output/Recursive")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--refit-every", type=int, default=4)
    ap.add_argument("--trial-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-start", default=None,
                    help="first evaluation quarter, e.g. 2002Q1 (default: last 30 percent)")
    ap.add_argument("--models", nargs="*", default=None, help="restrict to these models")
    ap.add_argument("--feature-lead", type=int, default=0,
                    help="DIAGNOSTIC: use features dated this many quarters later")
    args = ap.parse_args()

    tasks = [(t, i, m) for t in args.targets for i in args.info_sets
             for m in models_for(i, TARGETS[t].kind)
             if args.models is None or i == "own" or m in args.models]
    print(f"{len(tasks)} tasks on {args.jobs} workers", flush=True)
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(_task)(t, i, m, args.data_dir, args.out_dir, args.refit_every,
                       args.trial_scale, args.seed, args.eval_start, args.feature_lead)
        for t, i, m in tasks)
    all_metrics = []
    for target in args.targets:
        mine = [r for r in results if r["target"] == target]
        all_metrics.append(_summarise(target, mine, args.data_dir, args.out_dir, args.eval_start))
    summary_path = Path(args.out_dir) / "summary.csv"
    new = pd.concat(all_metrics, ignore_index=True)
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        old = old[~old["target"].isin(args.targets)]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(summary_path, index=False)
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
