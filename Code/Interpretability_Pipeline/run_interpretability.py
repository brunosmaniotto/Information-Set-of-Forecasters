"""Run interpretability analysis on forecasting results.

Methods:
- SHAP: Feature attribution via Shapley values
- LIME: Local linear explanations
- Permutation: Feature importance via shuffling
- PDP: Partial Dependence Plots
- ALE: Accumulated Local Effects
- H-statistic: Feature interaction strength

When an ensemble wins, SHAP values are aggregated from component models.

Usage:
    python -m Code.Interpretability_Pipeline.run_interpretability --target michigan_1yr
    python -m Code.Interpretability_Pipeline.run_interpretability --all
    python -m Code.Interpretability_Pipeline.run_interpretability --section 2
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional
import warnings

import numpy as np
import pandas as pd

from ..Utils.results import (
    get_completed_targets,
    get_targets_by_section,
    load_target_results,
    load_target_data,
    refit_model_from_checkpoint,
)
from ..Utils.io import save_pickle, save_json, load_json
from ..Utils.logging import setup_logger

from .methods.shap_analysis import compute_shap_values
from .methods.lime_analysis import lime_importance, lime_summary
from .methods.permutation import permutation_importance
from .methods.pdp import compute_pdp
from .methods.ale import compute_ale
from .methods.interactions import analyze_interactions, interaction_summary
from .methods.ensemble_aggregation import aggregate_ensemble_shap, aggregation_summary

logger = logging.getLogger(__name__)

# Ensemble model names
ENSEMBLE_MODELS = {"mean", "median", "inverse_rmse", "top_5", "bma", "stacking"}


def is_ensemble_model(model_name: str) -> bool:
    """Check if model name is an ensemble."""
    return model_name.lower() in ENSEMBLE_MODELS


def run_shap_analysis(
    target_name: str,
    model_name: str,
    checkpoint: object,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    output_dir: Path,
    n_samples: int = 100,
) -> dict:
    """Run SHAP analysis for a single model."""
    logger.info(f"  Computing SHAP for {model_name}...")

    # Refit model on full data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = refit_model_from_checkpoint(
            checkpoint, model_name, X, y, feature_names
        )

    try:
        shap_result = compute_shap_values(
            model=model,
            X=X,
            feature_names=feature_names,
            sample_size=min(n_samples, len(X)),
        )

        # Save SHAP values
        shap_dir = output_dir / "shap" / target_name
        shap_dir.mkdir(parents=True, exist_ok=True)
        save_pickle(shap_result, shap_dir / f"{model_name}_shap.pkl")

        # Extract summary
        if shap_result.shap_values is not None:
            return {
                "status": "success",
                "model": model_name,
                "top_features": shap_result.feature_importance,
                "n_features": len(feature_names),
                "n_samples": len(X),
                "shap_values": shap_result.shap_values,  # For ensemble aggregation
            }

    except Exception as e:
        logger.error(f"  SHAP failed for {model_name}: {e}")
        return {"status": "failed", "model": model_name, "error": str(e)}

    return {"status": "no_shap_values", "model": model_name}


def run_ensemble_shap_aggregation(
    target_name: str,
    ensemble_name: str,
    component_shap: Dict[str, np.ndarray],
    component_rmse: Dict[str, float],
    feature_names: List[str],
    output_dir: Path,
    checkpoint: object = None,
) -> dict:
    """Aggregate SHAP values for ensemble model."""
    logger.info(f"  Aggregating SHAP for ensemble {ensemble_name}...")

    try:
        # Get ensemble-specific weights if available
        posterior_probs = None
        meta_coefficients = None

        if checkpoint is not None and hasattr(checkpoint, 'ensemble_results'):
            ens_result = checkpoint.ensemble_results.get(ensemble_name, {})
            if ensemble_name == "bma":
                posterior_probs = ens_result.get("posterior_probs", None)
            elif ensemble_name == "stacking":
                meta_coefficients = ens_result.get("coefficients", None)

        result = aggregate_ensemble_shap(
            ensemble_type=ensemble_name,
            component_shap=component_shap,
            feature_names=feature_names,
            component_rmse=component_rmse,
            posterior_probs=posterior_probs,
            meta_coefficients=meta_coefficients,
        )

        # Save
        shap_dir = output_dir / "shap" / target_name
        shap_dir.mkdir(parents=True, exist_ok=True)
        save_pickle(result, shap_dir / f"{ensemble_name}_aggregated_shap.pkl")

        summary = aggregation_summary(result)
        summary["status"] = "success"
        summary["model"] = ensemble_name

        return summary

    except Exception as e:
        logger.error(f"  Ensemble SHAP aggregation failed: {e}")
        return {"status": "failed", "model": ensemble_name, "error": str(e)}


def run_lime_analysis(
    target_name: str,
    model_name: str,
    checkpoint: object,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    output_dir: Path,
    n_instances: int = 50,
) -> dict:
    """Run LIME analysis for a single model."""
    logger.info(f"  Computing LIME for {model_name}...")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = refit_model_from_checkpoint(
            checkpoint, model_name, X, y, feature_names
        )

    try:
        lime_result = lime_importance(
            model=model,
            X=X,
            feature_names=feature_names,
            n_instances=n_instances,
        )

        # Save
        lime_dir = output_dir / "lime" / target_name
        lime_dir.mkdir(parents=True, exist_ok=True)
        save_pickle(lime_result, lime_dir / f"{model_name}_lime.pkl")

        summary = lime_summary(lime_result)
        summary["status"] = "success"
        summary["model"] = model_name

        return summary

    except Exception as e:
        logger.error(f"  LIME failed for {model_name}: {e}")
        return {"status": "failed", "model": model_name, "error": str(e)}


def run_permutation_analysis(
    target_name: str,
    model_name: str,
    checkpoint: object,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    output_dir: Path,
    n_repeats: int = 10,
) -> dict:
    """Run permutation importance for a single model."""
    logger.info(f"  Computing permutation importance for {model_name}...")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = refit_model_from_checkpoint(
            checkpoint, model_name, X, y, feature_names
        )

    try:
        perm_result = permutation_importance(
            model=model,
            X=X,
            y=y,
            feature_names=feature_names,
            n_repeats=n_repeats,
        )

        # Save
        perm_dir = output_dir / "permutation" / target_name
        perm_dir.mkdir(parents=True, exist_ok=True)
        save_pickle(perm_result, perm_dir / f"{model_name}_perm.pkl")

        return {
            "status": "success",
            "model": model_name,
            "top_features": perm_result.importance_mean,
        }

    except Exception as e:
        logger.error(f"  Permutation failed for {model_name}: {e}")
        return {"status": "failed", "model": model_name, "error": str(e)}


def run_interaction_analysis(
    target_name: str,
    model_name: str,
    checkpoint: object,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    output_dir: Path,
    top_k_features: int = 10,
) -> dict:
    """Run H-statistic interaction analysis."""
    logger.info(f"  Computing H-statistic interactions for {model_name}...")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = refit_model_from_checkpoint(
            checkpoint, model_name, X, y, feature_names
        )

    try:
        int_result = analyze_interactions(
            model=model,
            X=X,
            feature_names=feature_names,
            top_k_features=top_k_features,
        )

        # Save
        int_dir = output_dir / "interactions" / target_name
        int_dir.mkdir(parents=True, exist_ok=True)
        save_pickle(int_result, int_dir / f"{model_name}_interactions.pkl")

        summary = interaction_summary(int_result)
        summary["status"] = "success"
        summary["model"] = model_name

        return summary

    except Exception as e:
        logger.error(f"  Interaction analysis failed for {model_name}: {e}")
        return {"status": "failed", "model": model_name, "error": str(e)}


def run_pdp_ale_analysis(
    target_name: str,
    model_name: str,
    checkpoint: object,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    output_dir: Path,
    top_k_features: int = 5,
) -> dict:
    """Run PDP and ALE for top features."""
    logger.info(f"  Computing PDP/ALE for {model_name}...")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = refit_model_from_checkpoint(
            checkpoint, model_name, X, y, feature_names
        )

    try:
        # Select top features by variance
        variances = np.var(X, axis=0)
        top_idx = np.argsort(variances)[-top_k_features:]

        pdp_results = {}
        ale_results = {}

        for idx in top_idx:
            feat_name = feature_names[idx]

            # PDP
            try:
                pdp = compute_pdp(model, X, idx, feature_name=feat_name)
                pdp_results[feat_name] = {
                    "grid_values": pdp.grid_values.tolist(),
                    "pdp_values": pdp.pdp_values.tolist(),
                }
            except Exception:
                pass

            # ALE
            try:
                ale = compute_ale(model, X, idx, feature_name=feat_name)
                ale_results[feat_name] = {
                    "bin_edges": ale.bin_edges.tolist(),
                    "ale_values": ale.ale_values.tolist(),
                }
            except Exception:
                pass

        # Save
        pdp_dir = output_dir / "pdp" / target_name
        pdp_dir.mkdir(parents=True, exist_ok=True)
        save_json(pdp_results, pdp_dir / f"{model_name}_pdp.json")

        ale_dir = output_dir / "ale" / target_name
        ale_dir.mkdir(parents=True, exist_ok=True)
        save_json(ale_results, ale_dir / f"{model_name}_ale.json")

        return {
            "status": "success",
            "model": model_name,
            "pdp_features": list(pdp_results.keys()),
            "ale_features": list(ale_results.keys()),
        }

    except Exception as e:
        logger.error(f"  PDP/ALE failed for {model_name}: {e}")
        return {"status": "failed", "model": model_name, "error": str(e)}


def run_target_interpretability(
    target_name: str,
    results_dir: Path,
    data_dir: Path,
    output_dir: Path,
    models: Optional[List[str]] = None,
    top_k: int = 3,
    skip_shap: bool = False,
    skip_lime: bool = False,
    skip_permutation: bool = False,
    skip_interactions: bool = False,
    skip_pdp_ale: bool = False,
) -> dict:
    """Run full interpretability analysis for one target.

    Args:
        target_name: Name of target to analyze.
        results_dir: Path to Output/Forecasting.
        data_dir: Path to Input/Data/processed.
        output_dir: Path to Output/Interpretability.
        models: Specific models to analyze. If None, uses top_k.
        top_k: Number of top models to analyze if models not specified.
        skip_shap: Skip SHAP analysis.
        skip_lime: Skip LIME analysis.
        skip_permutation: Skip permutation importance.
        skip_interactions: Skip H-statistic interactions.
        skip_pdp_ale: Skip PDP and ALE.

    Returns:
        Summary dictionary of results.
    """
    logger.info(f"Running interpretability for {target_name}")

    # Load results
    try:
        results = load_target_results(target_name, results_dir)
    except Exception as e:
        logger.error(f"Failed to load results for {target_name}: {e}")
        return {"status": "failed", "error": str(e)}

    # Determine which models to analyze
    if models is None:
        top_5 = results.summary.get("top_5", [])
        models = top_5[:top_k]

    if not models:
        logger.warning(f"No models to analyze for {target_name}")
        return {"status": "no_models"}

    logger.info(f"  Analyzing models: {models}")

    # Load original data for refitting
    try:
        X, y, feature_names = load_target_data(target_name, data_dir)
    except Exception as e:
        logger.error(f"Failed to load data for {target_name}: {e}")
        return {"status": "failed", "error": str(e)}

    # Initialize summary
    summary = {
        "target": target_name,
        "models_analyzed": models,
        "shap": {},
        "lime": {},
        "permutation": {},
        "interactions": {},
        "pdp_ale": {},
    }

    # Track SHAP values for ensemble aggregation
    component_shap = {}
    component_rmse = {}

    # Check if best model is ensemble
    best_model = models[0] if models else None
    best_is_ensemble = is_ensemble_model(best_model) if best_model else False

    for model_name in models:
        # Skip ensembles for individual analysis (we'll aggregate)
        if is_ensemble_model(model_name):
            continue

        if model_name not in results.checkpoint.completed_models:
            logger.warning(f"  Model {model_name} not in checkpoint, skipping")
            continue

        # Get RMSE for ensemble weighting
        model_result = results.checkpoint.completed_models[model_name]
        component_rmse[model_name] = model_result.eval_metrics.get("rmse", 1.0)

        # SHAP
        if not skip_shap:
            shap_result = run_shap_analysis(
                target_name, model_name, results.checkpoint,
                X, y, feature_names, output_dir
            )
            summary["shap"][model_name] = {
                k: v for k, v in shap_result.items() if k != "shap_values"
            }
            # Store raw SHAP for aggregation
            if shap_result.get("shap_values") is not None:
                component_shap[model_name] = shap_result["shap_values"]

        # LIME
        if not skip_lime:
            summary["lime"][model_name] = run_lime_analysis(
                target_name, model_name, results.checkpoint,
                X, y, feature_names, output_dir
            )

        # Permutation
        if not skip_permutation:
            summary["permutation"][model_name] = run_permutation_analysis(
                target_name, model_name, results.checkpoint,
                X, y, feature_names, output_dir
            )

        # Interactions (only for best non-ensemble model)
        if not skip_interactions and model_name == best_model:
            summary["interactions"][model_name] = run_interaction_analysis(
                target_name, model_name, results.checkpoint,
                X, y, feature_names, output_dir
            )

        # PDP/ALE (only for best non-ensemble model)
        if not skip_pdp_ale and model_name == best_model:
            summary["pdp_ale"][model_name] = run_pdp_ale_analysis(
                target_name, model_name, results.checkpoint,
                X, y, feature_names, output_dir
            )

    # Ensemble SHAP aggregation if best model is ensemble
    if best_is_ensemble and not skip_shap and component_shap:
        summary["shap"][best_model] = run_ensemble_shap_aggregation(
            target_name=target_name,
            ensemble_name=best_model,
            component_shap=component_shap,
            component_rmse=component_rmse,
            feature_names=feature_names,
            output_dir=output_dir,
            checkpoint=results.checkpoint,
        )

    # Save summary
    summary_dir = output_dir / "summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)
    save_json(summary, summary_dir / f"{target_name}_summary.json")

    logger.info(f"  Completed {target_name}")
    return summary


def aggregate_feature_importance(
    output_dir: Path,
    method: str = "shap",
) -> pd.DataFrame:
    """Aggregate feature importance across all targets."""
    summary_dir = output_dir / "summaries"
    if not summary_dir.exists():
        return pd.DataFrame()

    all_importances = []

    for summary_file in summary_dir.glob("*_summary.json"):
        try:
            summary = load_json(summary_file)
            target = summary.get("target", summary_file.stem)

            method_results = summary.get(method, {})
            for model_name, result in method_results.items():
                if result.get("status") == "success":
                    # Get feature importance as dict
                    # SHAP/Permutation store top_features as dict
                    # LIME stores top_features as list, feature_importance as dict
                    top_features = result.get("top_features")
                    if isinstance(top_features, dict):
                        importance_dict = top_features
                    else:
                        # Fallback to feature_importance dict (LIME format)
                        importance_dict = result.get("feature_importance", {})

                    for feature, importance in importance_dict.items():
                        all_importances.append({
                            "target": target,
                            "model": model_name,
                            "feature": feature,
                            "importance": importance,
                        })
        except Exception as e:
            logger.warning(f"Failed to load {summary_file}: {e}")

    if not all_importances:
        return pd.DataFrame()

    df = pd.DataFrame(all_importances)

    # Aggregate by feature
    agg = df.groupby("feature")["importance"].agg(["mean", "std", "count"])
    agg = agg.sort_values("mean", ascending=False)

    return agg


def main():
    parser = argparse.ArgumentParser(
        description="Run interpretability analysis on forecasting results"
    )
    parser.add_argument("--target", type=str, help="Single target to analyze")
    parser.add_argument("--all", action="store_true", help="Analyze all completed targets")
    parser.add_argument("--section", type=int, choices=[2, 3, 4, 5],
                        help="Analyze all targets in a section")
    parser.add_argument("--models", type=str, nargs="+",
                        help="Specific models to analyze")
    parser.add_argument("--top-k", type=int, default=3,
                        help="Number of top models to analyze per target")
    parser.add_argument("--skip-shap", action="store_true", help="Skip SHAP")
    parser.add_argument("--skip-lime", action="store_true", help="Skip LIME")
    parser.add_argument("--skip-permutation", action="store_true", help="Skip permutation")
    parser.add_argument("--skip-interactions", action="store_true", help="Skip H-statistic")
    parser.add_argument("--skip-pdp-ale", action="store_true", help="Skip PDP/ALE")
    parser.add_argument("--aggregate", action="store_true", help="Only run aggregation")
    parser.add_argument("--results-dir", type=str, default="Output/Forecasting")
    parser.add_argument("--data-dir", type=str, default="Input/Data/processed")
    parser.add_argument("--output-dir", type=str, default="Output/Interpretability")
    args = parser.parse_args()

    setup_logger("interpretability")

    results_dir = Path(args.results_dir)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Aggregation only
    if args.aggregate:
        logger.info("Running aggregation only...")
        for method in ["shap", "lime", "permutation"]:
            agg = aggregate_feature_importance(output_dir, method=method)
            if not agg.empty:
                agg_path = output_dir / "aggregated" / f"{method}_importance.csv"
                agg_path.parent.mkdir(parents=True, exist_ok=True)
                agg.to_csv(agg_path)
                logger.info(f"Saved {method} aggregation to {agg_path}")
        return

    # Determine targets
    if args.all:
        targets = get_completed_targets(results_dir)
    elif args.section:
        targets = get_targets_by_section(results_dir, args.section)
    elif args.target:
        targets = [args.target]
    else:
        parser.print_help()
        return

    if not targets:
        logger.error("No targets to analyze")
        return

    logger.info(f"Analyzing {len(targets)} targets")

    # Run analysis
    for target in targets:
        run_target_interpretability(
            target_name=target,
            results_dir=results_dir,
            data_dir=data_dir,
            output_dir=output_dir,
            models=args.models,
            top_k=args.top_k,
            skip_shap=args.skip_shap,
            skip_lime=args.skip_lime,
            skip_permutation=args.skip_permutation,
            skip_interactions=args.skip_interactions,
            skip_pdp_ale=args.skip_pdp_ale,
        )

    # Run aggregation
    logger.info("Running aggregation...")
    for method in ["shap", "lime", "permutation"]:
        agg = aggregate_feature_importance(output_dir, method=method)
        if not agg.empty:
            agg_path = output_dir / "aggregated" / f"{method}_importance.csv"
            agg_path.parent.mkdir(parents=True, exist_ok=True)
            agg.to_csv(agg_path)
            logger.info(f"Saved {method} aggregation to {agg_path}")

    logger.info("Interpretability analysis complete")


if __name__ == "__main__":
    main()
