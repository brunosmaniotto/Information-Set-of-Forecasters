"""Weighted Ensemble Methods.

Inverse RMSE weighting and other weighted approaches.
"""

from typing import Dict, List, Optional

import numpy as np

from ..evaluation.metrics import rmse


class InverseRMSEEnsemble:
    """Inverse RMSE weighted ensemble.

    Weights models proportional to 1/RMSE (better models get higher weight).
    Uses cross-validated RMSE (cv_rmse) for weighting to avoid overfitting.
    """

    def __init__(self, epsilon: float = 1e-10):
        """Initialize inverse RMSE ensemble.

        Args:
            epsilon: Small value to avoid division by zero.
        """
        self.epsilon = epsilon
        self.model_names: List[str] = []
        self.weights: Dict[str, float] = {}
        self.rmse_scores: Dict[str, float] = {}

    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y_true: np.ndarray,
        cv_rmse_scores: Optional[Dict[str, float]] = None,
    ) -> "InverseRMSEEnsemble":
        """Fit ensemble by computing inverse RMSE weights.

        Args:
            predictions: Dictionary mapping model names to predictions.
            y_true: True target values.
            cv_rmse_scores: Optional dict of cross-validated RMSE scores.
                If provided, uses these for weighting instead of in-sample RMSE.

        Returns:
            self
        """
        self.model_names = list(predictions.keys())

        # Use cv_rmse_scores if provided, otherwise compute in-sample (fallback)
        if cv_rmse_scores is not None:
            rmse_scores = {}
            for name in self.model_names:
                if name in cv_rmse_scores and cv_rmse_scores[name] is not None:
                    rmse_scores[name] = cv_rmse_scores[name]
                else:
                    # Fallback to in-sample for models without cv_rmse
                    rmse_scores[name] = rmse(y_true, predictions[name])
        else:
            # Fallback: compute in-sample RMSE
            rmse_scores = {}
            for name, preds in predictions.items():
                rmse_scores[name] = rmse(y_true, preds)

        self.rmse_scores = rmse_scores

        # Compute inverse RMSE weights
        inverse_rmse = {
            name: 1.0 / (score + self.epsilon)
            for name, score in rmse_scores.items()
        }

        # Normalize weights to sum to 1
        total = sum(inverse_rmse.values())
        self.weights = {
            name: w / total for name, w in inverse_rmse.items()
        }

        return self

    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine predictions using inverse RMSE weights.

        Args:
            predictions: Dictionary mapping model names to predictions.

        Returns:
            Weighted combination of predictions.
        """
        result = np.zeros_like(predictions[self.model_names[0]])

        for name in self.model_names:
            result += self.weights[name] * predictions[name]

        return result

    def get_weights(self) -> Dict[str, float]:
        """Return model weights.

        Returns:
            Dictionary mapping model names to weights.
        """
        return self.weights.copy()

    def get_rmse_scores(self) -> Dict[str, float]:
        """Return RMSE scores used for weighting.

        Returns:
            Dictionary mapping model names to RMSE.
        """
        return self.rmse_scores.copy()


class CustomWeightedEnsemble:
    """Custom weighted ensemble with user-specified weights."""

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        """Initialize with optional weights.

        Args:
            weights: Optional dictionary of model name -> weight.
        """
        self.weights = weights or {}
        self.model_names: List[str] = []

    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y_true: Optional[np.ndarray] = None,
        weights: Optional[Dict[str, float]] = None,
    ) -> "CustomWeightedEnsemble":
        """Fit ensemble with specified weights.

        Args:
            predictions: Dictionary mapping model names to predictions.
            y_true: Optional true values (not used).
            weights: Optional weights override.

        Returns:
            self
        """
        self.model_names = list(predictions.keys())

        if weights is not None:
            self.weights = weights

        # Normalize weights
        total = sum(self.weights.get(name, 1.0) for name in self.model_names)
        self.weights = {
            name: self.weights.get(name, 1.0) / total
            for name in self.model_names
        }

        return self

    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine predictions using custom weights.

        Args:
            predictions: Dictionary mapping model names to predictions.

        Returns:
            Weighted combination of predictions.
        """
        result = np.zeros_like(predictions[self.model_names[0]])

        for name in self.model_names:
            result += self.weights[name] * predictions[name]

        return result

    def get_weights(self) -> Dict[str, float]:
        """Return model weights.

        Returns:
            Dictionary mapping model names to weights.
        """
        return self.weights.copy()
