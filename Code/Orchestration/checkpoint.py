"""Checkpoint management for pipeline runs.

Saves and loads intermediate state to handle crashes and restarts.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import pickle

import numpy as np


@dataclass
class ModelResult:
    """Result from a single model run."""

    model_name: str
    params: Dict[str, Any]
    tuning_predictions: np.ndarray  # Predictions on tuning period
    eval_predictions: np.ndarray  # Predictions on evaluation period
    tuning_metrics: Dict[str, float]
    eval_metrics: Dict[str, float]
    tuning_time: float
    feature_importance: Optional[Dict[str, float]] = None
    fitted_model: Any = None  # Fitted model object for interpretability
    feature_names: Optional[List[str]] = None  # Feature names for SHAP/ALE
    oof_predictions: Optional[np.ndarray] = None  # Out-of-fold predictions for CV
    cv_rmse: Optional[float] = None  # Cross-validated RMSE from OOF predictions


@dataclass
class TargetCheckpoint:
    """Checkpoint for a single target."""

    target_name: str
    completed_models: Dict[str, ModelResult] = field(default_factory=dict)
    failed_models: Dict[str, str] = field(default_factory=dict)  # model -> error msg
    scaler: Any = None  # Fitted scaler
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    status: str = "pending"  # pending, in_progress, completed, failed

    def add_model_result(self, result: ModelResult) -> None:
        """Add a completed model result."""
        self.completed_models[result.model_name] = result

    def mark_model_failed(self, model_name: str, error: str) -> None:
        """Mark a model as failed."""
        self.failed_models[model_name] = error

    def get_completed_model_names(self) -> List[str]:
        """Get list of completed model names."""
        return list(self.completed_models.keys())

    def is_model_done(self, model_name: str) -> bool:
        """Check if model is done (completed or failed)."""
        return model_name in self.completed_models or model_name in self.failed_models


def save_checkpoint(
    checkpoint: TargetCheckpoint,
    output_dir: Path,
) -> Path:
    """Save checkpoint to disk.

    Args:
        checkpoint: Checkpoint object.
        output_dir: Directory to save checkpoint.

    Returns:
        Path to saved checkpoint file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"{checkpoint.target_name}_checkpoint.pkl"

    with open(filepath, "wb") as f:
        pickle.dump(checkpoint, f, protocol=pickle.HIGHEST_PROTOCOL)

    return filepath


def load_checkpoint(
    target_name: str,
    output_dir: Path,
) -> Optional[TargetCheckpoint]:
    """Load checkpoint from disk if exists.

    Args:
        target_name: Name of target.
        output_dir: Directory containing checkpoint.

    Returns:
        Checkpoint object or None if not found.
    """
    filepath = output_dir / f"{target_name}_checkpoint.pkl"

    if not filepath.exists():
        return None

    with open(filepath, "rb") as f:
        return pickle.load(f)


def create_new_checkpoint(target_name: str) -> TargetCheckpoint:
    """Create a new checkpoint for a target.

    Args:
        target_name: Name of target.

    Returns:
        New checkpoint object.
    """
    return TargetCheckpoint(
        target_name=target_name,
        start_time=datetime.now(),
        status="in_progress",
    )


def get_or_create_checkpoint(
    target_name: str,
    output_dir: Path,
    force_new: bool = False,
) -> TargetCheckpoint:
    """Get existing checkpoint or create new one.

    Args:
        target_name: Name of target.
        output_dir: Directory for checkpoints.
        force_new: If True, always create new checkpoint.

    Returns:
        Checkpoint object.
    """
    if force_new:
        return create_new_checkpoint(target_name)

    existing = load_checkpoint(target_name, output_dir)
    if existing is not None:
        return existing

    return create_new_checkpoint(target_name)


def finalize_checkpoint(
    checkpoint: TargetCheckpoint,
    output_dir: Path,
    success: bool = True,
) -> None:
    """Finalize a checkpoint (mark complete and save).

    Args:
        checkpoint: Checkpoint to finalize.
        output_dir: Directory for checkpoints.
        success: Whether the target completed successfully.
    """
    checkpoint.end_time = datetime.now()
    checkpoint.status = "completed" if success else "failed"
    save_checkpoint(checkpoint, output_dir)


def cleanup_checkpoint(target_name: str, output_dir: Path) -> bool:
    """Remove checkpoint file.

    Args:
        target_name: Name of target.
        output_dir: Directory containing checkpoint.

    Returns:
        True if file was removed.
    """
    filepath = output_dir / f"{target_name}_checkpoint.pkl"

    if filepath.exists():
        filepath.unlink()
        return True
    return False


def load_model_from_checkpoint(
    target_name: str,
    model_name: str,
    output_dir: Path,
) -> Any:
    """Load a specific fitted model from checkpoint.

    Utility function to extract fitted models for post-hoc analysis
    (SHAP, ALE, predictions on new data) without retraining.

    Args:
        target_name: Name of target.
        model_name: Name of model to extract.
        output_dir: Directory containing checkpoint.

    Returns:
        Fitted model object.

    Raises:
        FileNotFoundError: If checkpoint doesn't exist.
        KeyError: If model not found in checkpoint.
    """
    checkpoint = load_checkpoint(target_name, output_dir)

    if checkpoint is None:
        raise FileNotFoundError(f"No checkpoint found for target '{target_name}'")

    if model_name not in checkpoint.completed_models:
        available = list(checkpoint.completed_models.keys())
        raise KeyError(
            f"Model '{model_name}' not found in checkpoint. "
            f"Available models: {available}"
        )

    result = checkpoint.completed_models[model_name]

    if result.fitted_model is None:
        raise ValueError(
            f"Model '{model_name}' has no fitted_model stored. "
            "The checkpoint may have been created before fitted models were saved."
        )

    return result.fitted_model


def get_model_result(
    target_name: str,
    model_name: str,
    output_dir: Path,
) -> ModelResult:
    """Load the full ModelResult for a specific model.

    Returns the complete ModelResult including predictions, metrics,
    parameters, and fitted model.

    Args:
        target_name: Name of target.
        model_name: Name of model.
        output_dir: Directory containing checkpoint.

    Returns:
        ModelResult object with all stored data.

    Raises:
        FileNotFoundError: If checkpoint doesn't exist.
        KeyError: If model not found in checkpoint.
    """
    checkpoint = load_checkpoint(target_name, output_dir)

    if checkpoint is None:
        raise FileNotFoundError(f"No checkpoint found for target '{target_name}'")

    if model_name not in checkpoint.completed_models:
        available = list(checkpoint.completed_models.keys())
        raise KeyError(
            f"Model '{model_name}' not found in checkpoint. "
            f"Available models: {available}"
        )

    return checkpoint.completed_models[model_name]


def list_available_models(
    target_name: str,
    output_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    """List all available models for a target with their metrics.

    Args:
        target_name: Name of target.
        output_dir: Directory containing checkpoint.

    Returns:
        Dictionary mapping model names to summary info:
        {model_name: {"eval_rmse": float, "has_fitted_model": bool, ...}}

    Raises:
        FileNotFoundError: If checkpoint doesn't exist.
    """
    checkpoint = load_checkpoint(target_name, output_dir)

    if checkpoint is None:
        raise FileNotFoundError(f"No checkpoint found for target '{target_name}'")

    result = {}
    for name, model_result in checkpoint.completed_models.items():
        result[name] = {
            "eval_rmse": model_result.eval_metrics.get("rmse"),
            "eval_mae": model_result.eval_metrics.get("mae"),
            "eval_r2": model_result.eval_metrics.get("r2"),
            "cv_rmse": model_result.cv_rmse,
            "has_fitted_model": model_result.fitted_model is not None,
            "has_feature_importance": model_result.feature_importance is not None,
            "params": model_result.params,
        }

    return result
