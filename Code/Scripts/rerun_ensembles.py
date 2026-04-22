"""Re-run ensemble methods on existing checkpoints.

Loads each target's checkpoint, strips old ensemble results, re-fits all 7
ensembles (including the updated BMA EM implementation), saves updated
checkpoints and summary.json files, and prints a comparison of old vs new
BMA RMSE for verification.

Usage:
    cd Current/
    python -m Code.Scripts.rerun_ensembles
    python -m Code.Scripts.rerun_ensembles --target michigan_1yr  # single target
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from Code.Forecasting_Pipeline.ensemble import get_ensemble
from Code.Forecasting_Pipeline.evaluation.metrics import evaluate
from Code.Orchestration.checkpoint import (
    ModelResult,
    TargetCheckpoint,
    save_checkpoint,
    finalize_checkpoint,
)
from Code.Orchestration.run_all import (
    ENSEMBLES_TO_RUN,
    TUNING_END_RATIO,
    load_data,
    prepare_data_for_target,
)
from Code.Utils.io import save_json


def rerun_ensembles_for_target(
    target_name: str,
    features: pd.DataFrame,
    targets: pd.DataFrame,
    output_dir: Path,
) -> dict:
    """Re-run ensembles for a single target.

    Returns dict with old and new BMA eval RMSE for comparison.
    """
    target_dir = output_dir / target_name
    checkpoint_path = target_dir / f"{target_name}_checkpoint.pkl"

    if not checkpoint_path.exists():
        print(f"  SKIP {target_name}: no checkpoint")
        return {}

    # Load checkpoint
    with open(checkpoint_path, "rb") as f:
        checkpoint: TargetCheckpoint = pickle.load(f)

    # Record old BMA RMSE before stripping
    old_bma_rmse = None
    if "ensemble_bma" in checkpoint.completed_models:
        old_bma_rmse = checkpoint.completed_models["ensemble_bma"].eval_metrics.get("rmse")

    # Strip old ensemble results
    ensemble_keys = [k for k in checkpoint.completed_models if k.startswith("ensemble_")]
    for k in ensemble_keys:
        del checkpoint.completed_models[k]

    # Get base model predictions
    base_models = {
        name: r for name, r in checkpoint.completed_models.items()
        if not name.startswith("ensemble_")
    }

    if len(base_models) < 3:
        print(f"  SKIP {target_name}: only {len(base_models)} base models")
        return {}

    # Reconstruct y_tune and y_eval from data
    try:
        _, y, _, _ = prepare_data_for_target(features, targets, target_name)
    except KeyError as e:
        print(f"  SKIP {target_name}: {e}")
        return {}

    n_total = len(y)
    n_tune = int(n_total * TUNING_END_RATIO)
    y_tune = y[:n_tune]
    y_eval = y[n_tune:]

    # Extract predictions
    tune_preds = {name: r.tuning_predictions for name, r in base_models.items()}
    eval_preds = {name: r.eval_predictions for name, r in base_models.items()}

    # Verify shapes match
    sample_tune = next(iter(tune_preds.values()))
    sample_eval = next(iter(eval_preds.values()))
    if len(sample_tune) != len(y_tune) or len(sample_eval) != len(y_eval):
        print(
            f"  SKIP {target_name}: shape mismatch "
            f"(tune: {len(sample_tune)} vs {len(y_tune)}, "
            f"eval: {len(sample_eval)} vs {len(y_eval)})"
        )
        return {}

    # Re-run all ensembles
    new_bma_rmse = None
    for ensemble_name in ENSEMBLES_TO_RUN:
        try:
            ensemble = get_ensemble(ensemble_name)
            ensemble.fit(tune_preds, y_tune)
            ens_eval_preds = ensemble.predict(eval_preds)
            ens_tune_preds = ensemble.predict(tune_preds)
            ens_eval_metrics = evaluate(y_eval, ens_eval_preds)
            ens_tune_metrics = evaluate(y_tune, ens_tune_preds)

            ens_result = ModelResult(
                model_name=f"ensemble_{ensemble_name}",
                params={"type": ensemble_name},
                tuning_predictions=ens_tune_preds,
                eval_predictions=ens_eval_preds,
                tuning_metrics=ens_tune_metrics,
                eval_metrics=ens_eval_metrics,
                tuning_time=0,
                feature_importance=None,
            )
            checkpoint.add_model_result(ens_result)

            if ensemble_name == "bma":
                new_bma_rmse = ens_eval_metrics["rmse"]

        except Exception as e:
            print(f"  ERROR {target_name}/{ensemble_name}: {e}")

    # Save updated checkpoint
    finalize_checkpoint(checkpoint, target_dir, success=True)

    # Regenerate summary.json with updated ensemble results
    summary = {
        "target": checkpoint.target_name,
        "status": checkpoint.status,
        "n_models": len(checkpoint.completed_models),
        "n_failed": len(checkpoint.failed_models),
        "models": {},
    }
    for name, result in checkpoint.completed_models.items():
        summary["models"][name] = {
            "eval_rmse": result.eval_metrics.get("rmse"),
            "eval_mae": result.eval_metrics.get("mae"),
            "eval_r2": result.eval_metrics.get("r2"),
        }

    # Model diagnostics with overfit ratios
    model_diagnostics = {}
    for name, result in checkpoint.completed_models.items():
        tuning_rmse = result.tuning_metrics.get("rmse")
        eval_rmse = result.eval_metrics.get("rmse")
        cv_rmse = getattr(result, "cv_rmse", None)
        if cv_rmse is not None and eval_rmse is not None and cv_rmse > 0:
            overfit_ratio = eval_rmse / cv_rmse
        elif tuning_rmse is not None and eval_rmse is not None and tuning_rmse > 0:
            overfit_ratio = eval_rmse / tuning_rmse
        else:
            overfit_ratio = None
        model_diagnostics[name] = {
            "tuning_rmse": tuning_rmse,
            "cv_rmse": cv_rmse,
            "eval_rmse": eval_rmse,
            "overfit_ratio": round(overfit_ratio, 3) if overfit_ratio is not None else None,
        }
    summary["model_diagnostics"] = model_diagnostics

    # Rankings
    from Code.Forecasting_Pipeline.evaluation.metrics import select_top_k
    base_results = {
        n: r.eval_metrics for n, r in checkpoint.completed_models.items()
        if not n.startswith("ensemble_")
    }
    all_results = {n: r.eval_metrics for n, r in checkpoint.completed_models.items()}
    if base_results:
        summary["top_5"] = select_top_k(base_results, k=5, metric="rmse")
        summary["top_models_base"] = select_top_k(base_results, k=10, metric="rmse")
    if all_results:
        summary["top_models_all"] = select_top_k(all_results, k=10, metric="rmse")

    save_json(summary, target_dir / "summary.json")

    return {
        "target": target_name,
        "old_bma_rmse": old_bma_rmse,
        "new_bma_rmse": new_bma_rmse,
    }


def main():
    parser = argparse.ArgumentParser(description="Re-run ensembles on existing checkpoints")
    parser.add_argument("--target", type=str, default=None, help="Single target to re-run")
    parser.add_argument("--data-dir", type=str, default="Input/Data/processed")
    parser.add_argument("--output-dir", type=str, default="Output/Forecasting")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    print("Loading data...")
    features, targets = load_data(data_dir)
    print(f"Features: {features.shape}, Targets: {targets.shape}")

    # Get target list
    if args.target:
        target_names = [args.target]
    else:
        target_names = sorted([
            d.name for d in output_dir.iterdir()
            if d.is_dir() and (d / f"{d.name}_checkpoint.pkl").exists()
        ])

    print(f"Re-running ensembles for {len(target_names)} targets...\n")

    results = []
    for i, name in enumerate(target_names):
        print(f"[{i+1}/{len(target_names)}] {name}")
        r = rerun_ensembles_for_target(name, features, targets, output_dir)
        if r:
            results.append(r)

    # Print BMA comparison
    print("\n" + "=" * 80)
    print("BMA COMPARISON: Old (deviance weights) vs New (Raftery EM)")
    print("=" * 80)
    print(f"{'Target':<55} {'Old RMSE':>10} {'New RMSE':>10} {'Delta':>10}")
    print("-" * 85)

    n_better = 0
    n_worse = 0
    n_same = 0
    deltas = []

    for r in sorted(results, key=lambda x: x["target"]):
        old = r["old_bma_rmse"]
        new = r["new_bma_rmse"]
        if old is not None and new is not None:
            delta = new - old
            deltas.append(delta)
            marker = ""
            if abs(delta) < 1e-6:
                n_same += 1
            elif delta < 0:
                n_better += 1
                marker = " *"
            else:
                n_worse += 1
            print(f"{r['target']:<55} {old:>10.4f} {new:>10.4f} {delta:>+10.4f}{marker}")
        else:
            print(f"{r['target']:<55} {'N/A':>10} {new:>10.4f}" if new else "")

    if deltas:
        print("-" * 85)
        print(f"Mean delta: {np.mean(deltas):+.4f}  |  Median: {np.median(deltas):+.4f}")
        print(f"Better: {n_better}  |  Worse: {n_worse}  |  Same: {n_same}")
        print(f"Mean old: {np.mean([r['old_bma_rmse'] for r in results if r.get('old_bma_rmse')]):.4f}")
        print(f"Mean new: {np.mean([r['new_bma_rmse'] for r in results if r.get('new_bma_rmse')]):.4f}")


if __name__ == "__main__":
    main()
