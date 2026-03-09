"""Selective Ensemble Methods.

Top K model selection.
"""

from typing import Dict, List, Optional

import numpy as np

from ..evaluation.metrics import rmse


class TopKEnsemble:
    """Top K model ensemble.

    Selects top K models by performance and averages their predictions.
    Uses cross-validated RMSE (cv_rmse) for selection to avoid overfitting.
    """

    def __init__(self, k: int = 5, metric: str = "rmse"):
        """Initialize top K ensemble.

        Args:
            k: Number of top models to select.
            metric: Metric to use for selection (currently only rmse).
        """
        self.k = k
        self.metric = metric
        self.selected_models: List[str] = []
        self.all_scores: Dict[str, float] = {}
        self.weights: Dict[str, float] = {}

    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y_true: np.ndarray,
        cv_rmse_scores: Optional[Dict[str, float]] = None,
    ) -> "TopKEnsemble":
        """Fit ensemble by selecting top K models.

        Args:
            predictions: Dictionary mapping model names to predictions.
            y_true: True target values.
            cv_rmse_scores: Optional dict of cross-validated RMSE scores.
                If provided, uses these for selection instead of in-sample RMSE.

        Returns:
            self
        """
        # Use cv_rmse_scores if provided, otherwise compute in-sample (fallback)
        if cv_rmse_scores is not None:
            # Filter to models that have both predictions and cv_rmse
            scores = {
                name: cv_rmse_scores[name]
                for name in predictions.keys()
                if name in cv_rmse_scores and cv_rmse_scores[name] is not None
            }
            # For models without cv_rmse, compute in-sample as fallback
            for name in predictions.keys():
                if name not in scores:
                    scores[name] = rmse(y_true, predictions[name])
        else:
            # Fallback: compute in-sample scores
            scores = {}
            for name, preds in predictions.items():
                scores[name] = rmse(y_true, preds)

        self.all_scores = scores

        # Select top K (lowest RMSE)
        sorted_models = sorted(scores.items(), key=lambda x: x[1])
        k_actual = min(self.k, len(sorted_models))
        self.selected_models = [name for name, _ in sorted_models[:k_actual]]

        # Equal weights for selected models
        self.weights = {
            name: 1.0 / k_actual for name in self.selected_models
        }

        return self

    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine predictions from top K models.

        Args:
            predictions: Dictionary mapping model names to predictions.

        Returns:
            Mean of top K model predictions.
        """
        if not self.selected_models:
            raise RuntimeError("Must fit before predicting")

        selected_preds = [predictions[name] for name in self.selected_models]
        return np.mean(selected_preds, axis=0)

    def get_weights(self) -> Dict[str, float]:
        """Return model weights (only selected models have non-zero weights).

        Returns:
            Dictionary mapping model names to weights.
        """
        return self.weights.copy()

    def get_selected_models(self) -> List[str]:
        """Return list of selected model names.

        Returns:
            List of top K model names.
        """
        return self.selected_models.copy()

    def get_all_scores(self) -> Dict[str, float]:
        """Return scores for all models.

        Returns:
            Dictionary mapping model names to scores.
        """
        return self.all_scores.copy()


class ThresholdEnsemble:
    """Threshold-based model selection.

    Selects models that beat a performance threshold.
    """

    def __init__(
        self,
        threshold: Optional[float] = None,
        relative_threshold: Optional[float] = None,
    ):
        """Initialize threshold ensemble.

        Args:
            threshold: Absolute RMSE threshold (select if RMSE < threshold).
            relative_threshold: Relative threshold (select if RMSE < best * (1 + relative)).
        """
        self.threshold = threshold
        self.relative_threshold = relative_threshold
        self.selected_models: List[str] = []
        self.all_scores: Dict[str, float] = {}
        self.weights: Dict[str, float] = {}

    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y_true: np.ndarray,
    ) -> "ThresholdEnsemble":
        """Fit ensemble by selecting models above threshold.

        Args:
            predictions: Dictionary mapping model names to predictions.
            y_true: True target values.

        Returns:
            self
        """
        # Compute scores
        scores = {}
        for name, preds in predictions.items():
            scores[name] = rmse(y_true, preds)
        self.all_scores = scores

        # Determine threshold
        best_score = min(scores.values())
        if self.threshold is not None:
            cutoff = self.threshold
        elif self.relative_threshold is not None:
            cutoff = best_score * (1 + self.relative_threshold)
        else:
            # Default: top 50% of models
            sorted_scores = sorted(scores.values())
            cutoff = sorted_scores[len(sorted_scores) // 2]

        # Select models below threshold
        self.selected_models = [
            name for name, score in scores.items()
            if score <= cutoff
        ]

        # Equal weights
        n_selected = len(self.selected_models)
        if n_selected > 0:
            self.weights = {
                name: 1.0 / n_selected for name in self.selected_models
            }
        else:
            # Fallback to best model
            best_model = min(scores, key=scores.get)
            self.selected_models = [best_model]
            self.weights = {best_model: 1.0}

        return self

    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine predictions from selected models.

        Args:
            predictions: Dictionary mapping model names to predictions.

        Returns:
            Mean of selected model predictions.
        """
        if not self.selected_models:
            raise RuntimeError("Must fit before predicting")

        selected_preds = [predictions[name] for name in self.selected_models]
        return np.mean(selected_preds, axis=0)

    def get_weights(self) -> Dict[str, float]:
        """Return model weights."""
        return self.weights.copy()

    def get_selected_models(self) -> List[str]:
        """Return list of selected model names."""
        return self.selected_models.copy()
