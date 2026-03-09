"""Utilities for loading forecasting results.

Used by Wave 3 analysis pipelines to load Wave 1/2 outputs.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import logging

from .io import load_json, load_pickle

logger = logging.getLogger(__name__)


@dataclass
class TargetResults:
    """Container for loaded target results."""

    target_name: str
    checkpoint: object  # TargetCheckpoint
    summary: dict
    best_model: Optional[str]
    predictions: Dict[str, np.ndarray]  # model_name -> eval_predictions
    eval_metrics: Dict[str, dict]  # model_name -> metrics dict


def get_completed_targets(output_dir: Path) -> List[str]:
    """Get list of completed targets.

    Args:
        output_dir: Path to Output/Forecasting directory.

    Returns:
        Sorted list of target names that have completed successfully.
    """
    output_dir = Path(output_dir)
    completed = []

    if not output_dir.exists():
        logger.warning(f"Output directory does not exist: {output_dir}")
        return []

    for target_dir in output_dir.iterdir():
        if not target_dir.is_dir():
            continue

        summary_path = target_dir / "summary.json"
        if summary_path.exists():
            try:
                summary = load_json(summary_path)
                if summary.get("status") == "completed":
                    completed.append(target_dir.name)
            except Exception as e:
                logger.warning(f"Failed to load summary for {target_dir.name}: {e}")

    return sorted(completed)


def get_failed_targets(output_dir: Path) -> List[str]:
    """Get list of failed or incomplete targets.

    Args:
        output_dir: Path to Output/Forecasting directory.

    Returns:
        List of target names that failed or are incomplete.
    """
    output_dir = Path(output_dir)
    failed = []

    if not output_dir.exists():
        return []

    for target_dir in output_dir.iterdir():
        if not target_dir.is_dir():
            continue

        summary_path = target_dir / "summary.json"
        checkpoint_path = target_dir / f"{target_dir.name}_checkpoint.pkl"

        if summary_path.exists():
            try:
                summary = load_json(summary_path)
                if summary.get("status") != "completed":
                    failed.append(target_dir.name)
            except Exception:
                failed.append(target_dir.name)
        elif checkpoint_path.exists():
            # Has checkpoint but no summary = incomplete
            failed.append(target_dir.name)

    return sorted(failed)


def load_target_results(target_name: str, output_dir: Path) -> TargetResults:
    """Load all results for a target.

    Args:
        target_name: Name of the target.
        output_dir: Path to Output/Forecasting directory.

    Returns:
        TargetResults containing checkpoint, summary, predictions, etc.

    Raises:
        FileNotFoundError: If target results don't exist.
        ValueError: If target is not completed.
    """
    target_dir = Path(output_dir) / target_name

    if not target_dir.exists():
        raise FileNotFoundError(f"Target directory not found: {target_dir}")

    # Load summary
    summary_path = target_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary not found for {target_name}")

    summary = load_json(summary_path)

    if summary.get("status") != "completed":
        raise ValueError(f"Target {target_name} is not completed (status: {summary.get('status')})")

    # Load checkpoint
    checkpoint_path = target_dir / f"{target_name}_checkpoint.pkl"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found for {target_name}")

    checkpoint = load_pickle(checkpoint_path)

    # Get best model
    top_5 = summary.get("top_5", [])
    best_model = top_5[0] if top_5 else None

    # Extract predictions from checkpoint
    predictions = {}
    eval_metrics = {}

    for name, result in checkpoint.completed_models.items():
        predictions[name] = result.eval_predictions
        eval_metrics[name] = result.eval_metrics

    return TargetResults(
        target_name=target_name,
        checkpoint=checkpoint,
        summary=summary,
        best_model=best_model,
        predictions=predictions,
        eval_metrics=eval_metrics,
    )


def load_predictions_for_target(
    target_name: str,
    output_dir: Path,
    models: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """Load just the predictions for a target.

    Args:
        target_name: Name of the target.
        output_dir: Path to Output/Forecasting directory.
        models: Optional list of model names to load. If None, loads all.

    Returns:
        Dictionary of model_name -> predictions array.
    """
    results = load_target_results(target_name, output_dir)

    if models is None:
        return results.predictions

    return {m: results.predictions[m] for m in models if m in results.predictions}


def get_best_models(
    output_dir: Path,
    top_k: int = 1,
) -> Dict[str, List[str]]:
    """Get best model(s) for each completed target.

    Args:
        output_dir: Path to Output/Forecasting directory.
        top_k: Number of top models to return per target.

    Returns:
        Dictionary of target_name -> list of top model names.
    """
    output_dir = Path(output_dir)
    best = {}

    for target_name in get_completed_targets(output_dir):
        summary_path = output_dir / target_name / "summary.json"
        try:
            summary = load_json(summary_path)
            top_models = summary.get("top_5", [])[:top_k]
            if top_models:
                best[target_name] = top_models
        except Exception as e:
            logger.warning(f"Failed to get best models for {target_name}: {e}")

    return best


def load_target_data(
    target_name: str,
    data_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load the original data for a target (for refitting models).

    Args:
        target_name: Name of the target.
        data_dir: Path to Input/Data/processed directory.

    Returns:
        Tuple of (X, y, feature_names).
    """
    # Import here to avoid circular imports
    from ..Orchestration.run_all import load_data, prepare_data_for_target

    data_dir = Path(data_dir)
    features, targets = load_data(data_dir)
    X, y, dates, feature_names = prepare_data_for_target(features, targets, target_name)

    return X, y, feature_names


def refit_model_from_checkpoint(
    checkpoint: object,  # TargetCheckpoint
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Optional[List[str]] = None,
):
    """Refit a model using saved parameters from checkpoint.

    Models aren't saved as pickle files - only their params are saved.
    This function recreates and refits the model.

    Args:
        checkpoint: TargetCheckpoint object.
        model_name: Name of the model to refit.
        X: Feature matrix (full data, not just tuning period).
        y: Target vector.
        feature_names: Optional feature names.

    Returns:
        Fitted model instance.

    Raises:
        KeyError: If model not found in checkpoint.
    """
    from ..Forecasting_Pipeline.models.base import MODEL_REGISTRY

    if model_name not in checkpoint.completed_models:
        raise KeyError(f"Model {model_name} not found in checkpoint")

    result = checkpoint.completed_models[model_name]
    model_class = MODEL_REGISTRY[model_name]

    # Recreate model with saved params
    model = model_class(**result.params)
    model.fit(X, y, feature_names=feature_names)

    return model


def get_targets_by_section(output_dir: Path, section: int) -> List[str]:
    """Get completed targets for a specific section.

    Args:
        output_dir: Path to Output/Forecasting directory.
        section: Section number (2, 3, 4, or 5).

    Returns:
        List of target names in that section.
    """
    from ..Orchestration.wave_manager import WAVE_2_TARGETS, BENCHMARK_TARGETS

    all_targets = BENCHMARK_TARGETS + WAVE_2_TARGETS
    section_targets = {t.name for t in all_targets if t.section == section}
    completed = set(get_completed_targets(output_dir))

    return sorted(section_targets & completed)


def summarize_results(output_dir: Path) -> pd.DataFrame:
    """Create a summary DataFrame of all completed results.

    Args:
        output_dir: Path to Output/Forecasting directory.

    Returns:
        DataFrame with columns: target, best_model, rmse, mae, r2, n_models
    """
    rows = []

    for target_name in get_completed_targets(output_dir):
        try:
            results = load_target_results(target_name, output_dir)
            best = results.best_model

            if best and best in results.eval_metrics:
                metrics = results.eval_metrics[best]
                rows.append({
                    "target": target_name,
                    "best_model": best,
                    "rmse": metrics.get("rmse"),
                    "mae": metrics.get("mae"),
                    "r2": metrics.get("r2"),
                    "n_models": len(results.predictions),
                })
        except Exception as e:
            logger.warning(f"Failed to summarize {target_name}: {e}")

    return pd.DataFrame(rows)
