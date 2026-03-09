"""Convergence fallback utilities for models that may fail.

Provides wrapper functions to handle model fitting failures gracefully,
with logging of fallback events for reporting.

Usage:
    from .fallback import fit_with_fallback, FallbackTracker

    tracker = FallbackTracker()
    model = fit_with_fallback(
        primary_model=MarkovSwitching(),
        X=X_train,
        y=y_train,
        fallback_model=ElasticNet(),
        tracker=tracker,
    )
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.linear_model import ElasticNet as SkElasticNet

logger = logging.getLogger(__name__)


@dataclass
class FallbackEvent:
    """Record of a model fallback event."""

    model_name: str
    target_name: str
    cv_fold: Optional[int]
    error_type: str
    error_message: str
    fallback_model: str


@dataclass
class FallbackTracker:
    """Tracks fallback events across the pipeline for reporting.

    Usage:
        tracker = FallbackTracker()
        # ... run pipeline with tracker ...
        print(tracker.summary())
        tracker.save_report("fallback_report.json")
    """

    events: List[FallbackEvent] = field(default_factory=list)

    def record(
        self,
        model_name: str,
        target_name: str,
        error: Exception,
        fallback_model: str,
        cv_fold: Optional[int] = None,
    ) -> None:
        """Record a fallback event.

        Args:
            model_name: Name of the model that failed.
            target_name: Name of the target being forecasted.
            error: The exception that caused the fallback.
            fallback_model: Name of the fallback model used.
            cv_fold: CV fold number if applicable.
        """
        event = FallbackEvent(
            model_name=model_name,
            target_name=target_name,
            cv_fold=cv_fold,
            error_type=type(error).__name__,
            error_message=str(error)[:200],  # Truncate long messages
            fallback_model=fallback_model,
        )
        self.events.append(event)

        logger.warning(
            f"Fallback: {model_name} failed on {target_name}"
            f"{f' (fold {cv_fold})' if cv_fold is not None else ''}: "
            f"{type(error).__name__}, using {fallback_model}"
        )

    def summary(self) -> Dict[str, Any]:
        """Generate summary statistics of fallback events.

        Returns:
            Dictionary with counts by model and target.
        """
        if not self.events:
            return {"total_fallbacks": 0}

        by_model = {}
        by_target = {}
        by_error_type = {}

        for event in self.events:
            by_model[event.model_name] = by_model.get(event.model_name, 0) + 1
            by_target[event.target_name] = by_target.get(event.target_name, 0) + 1
            by_error_type[event.error_type] = by_error_type.get(event.error_type, 0) + 1

        return {
            "total_fallbacks": len(self.events),
            "by_model": by_model,
            "by_target": by_target,
            "by_error_type": by_error_type,
        }

    def fallback_rate(self, model_name: str, total_fits: int) -> float:
        """Calculate fallback rate for a specific model.

        Args:
            model_name: Name of the model.
            total_fits: Total number of fit attempts.

        Returns:
            Fallback rate as a percentage.
        """
        if total_fits == 0:
            return 0.0
        count = sum(1 for e in self.events if e.model_name == model_name)
        return 100 * count / total_fits

    def save_report(self, path: str) -> None:
        """Save fallback report to JSON file.

        Args:
            path: Path to save the report.
        """
        import json

        report = {
            "summary": self.summary(),
            "events": [
                {
                    "model_name": e.model_name,
                    "target_name": e.target_name,
                    "cv_fold": e.cv_fold,
                    "error_type": e.error_type,
                    "error_message": e.error_message,
                    "fallback_model": e.fallback_model,
                }
                for e in self.events
            ],
        }

        with open(path, "w") as f:
            json.dump(report, f, indent=2)


class FallbackElasticNet:
    """Simple ElasticNet wrapper for use as fallback model.

    Designed to be robust and always succeed.
    """

    def __init__(self, alpha: float = 1.0, l1_ratio: float = 0.5, random_state: int = 42):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.random_state = random_state
        self.model = None
        self._mean_y = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> "FallbackElasticNet":
        """Fit with extreme robustness."""
        from sklearn.preprocessing import StandardScaler

        self._mean_y = np.mean(y)

        try:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            self._scaler = scaler

            self.model = SkElasticNet(
                alpha=self.alpha,
                l1_ratio=self.l1_ratio,
                random_state=self.random_state,
                max_iter=10000,
            )
            self.model.fit(X_scaled, y)
        except Exception:
            # Ultimate fallback: predict mean
            self.model = None

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict with fallback to mean."""
        if self.model is not None:
            try:
                X_scaled = self._scaler.transform(X)
                return self.model.predict(X_scaled)
            except Exception:
                pass

        # Return mean if all else fails
        return np.full(len(X), self._mean_y)


def fit_with_fallback(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Optional[List[str]] = None,
    fallback_model: Optional[Any] = None,
    tracker: Optional[FallbackTracker] = None,
    target_name: str = "unknown",
    cv_fold: Optional[int] = None,
    max_retries: int = 1,
) -> Any:
    """Fit a model with automatic fallback on failure.

    Args:
        model: Primary model to fit.
        X: Feature matrix.
        y: Target vector.
        feature_names: Optional feature names.
        fallback_model: Model to use if primary fails (default: FallbackElasticNet).
        tracker: FallbackTracker to record events.
        target_name: Name of target for logging.
        cv_fold: CV fold number if applicable.
        max_retries: Number of retry attempts before fallback.

    Returns:
        Fitted model (primary if successful, fallback otherwise).
    """
    model_name = model.__class__.__name__

    # Try primary model
    for attempt in range(max_retries + 1):
        try:
            model.fit(X, y, feature_names=feature_names)
            return model
        except Exception as e:
            if attempt < max_retries:
                logger.debug(f"{model_name} attempt {attempt + 1} failed, retrying...")
                continue

            # All retries exhausted, use fallback
            if fallback_model is None:
                fallback_model = FallbackElasticNet()

            fallback_name = fallback_model.__class__.__name__

            if tracker is not None:
                tracker.record(
                    model_name=model_name,
                    target_name=target_name,
                    error=e,
                    fallback_model=fallback_name,
                    cv_fold=cv_fold,
                )
            else:
                logger.warning(
                    f"{model_name} failed on {target_name}: {type(e).__name__}, "
                    f"using {fallback_name}"
                )

            # Fit fallback
            try:
                fallback_model.fit(X, y, feature_names=feature_names)
            except TypeError:
                # Fallback doesn't accept feature_names
                fallback_model.fit(X, y)

            return fallback_model

    return model  # Should not reach here


# Models known to have convergence issues
CONVERGENCE_RISK_MODELS = {
    "tvp",
    "ucm",
    "llt",
    "bsts",
    "markov_switching",
}


def is_convergence_risk_model(model_name: str) -> bool:
    """Check if a model is known to have convergence risks.

    Args:
        model_name: Name of the model.

    Returns:
        True if the model may have convergence issues.
    """
    return model_name.lower() in CONVERGENCE_RISK_MODELS
