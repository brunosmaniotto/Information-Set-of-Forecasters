"""Simple Ensemble Methods.

Mean and Median ensembles.
"""

from typing import Dict, List, Optional

import numpy as np


class MeanEnsemble:
    """Simple mean ensemble.

    Combines predictions by taking the arithmetic mean.
    """

    def __init__(self):
        self.model_names: List[str] = []
        self.weights: Optional[Dict[str, float]] = None

    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y_true: Optional[np.ndarray] = None,
    ) -> "MeanEnsemble":
        """Fit ensemble (just stores model names).

        Args:
            predictions: Dictionary mapping model names to predictions.
            y_true: Optional true values (not used for simple mean).

        Returns:
            self
        """
        self.model_names = list(predictions.keys())
        n_models = len(self.model_names)
        self.weights = {name: 1.0 / n_models for name in self.model_names}
        return self

    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine predictions using mean.

        Args:
            predictions: Dictionary mapping model names to predictions.

        Returns:
            Combined predictions.
        """
        pred_array = np.array([predictions[name] for name in self.model_names])
        return np.mean(pred_array, axis=0)

    def get_weights(self) -> Dict[str, float]:
        """Return model weights.

        Returns:
            Dictionary mapping model names to weights.
        """
        return self.weights.copy() if self.weights else {}


class MedianEnsemble:
    """Median ensemble.

    Combines predictions by taking the median (robust to outliers).
    """

    def __init__(self):
        self.model_names: List[str] = []

    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y_true: Optional[np.ndarray] = None,
    ) -> "MedianEnsemble":
        """Fit ensemble (just stores model names).

        Args:
            predictions: Dictionary mapping model names to predictions.
            y_true: Optional true values (not used for median).

        Returns:
            self
        """
        self.model_names = list(predictions.keys())
        return self

    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine predictions using median.

        Args:
            predictions: Dictionary mapping model names to predictions.

        Returns:
            Combined predictions.
        """
        pred_array = np.array([predictions[name] for name in self.model_names])
        return np.median(pred_array, axis=0)

    def get_weights(self) -> Dict[str, float]:
        """Median doesn't have meaningful weights.

        Returns:
            Empty dictionary (weights not applicable).
        """
        return {}
