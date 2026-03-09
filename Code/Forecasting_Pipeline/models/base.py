"""Base Forecaster Class.

All models inherit from BaseForecaster and implement:
- fit(X, y) - train the model
- predict(X) - generate predictions
- get_params() - return current parameters
- set_params(**params) - set parameters
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np


class BaseForecaster(ABC):
    """Abstract base class for all forecasting models."""

    def __init__(self, random_state: int = 42, **kwargs):
        """Initialize forecaster.

        Args:
            random_state: Random seed for reproducibility.
            **kwargs: Additional model parameters.
        """
        self.random_state = random_state
        self.is_fitted = False
        self.feature_names: Optional[List[str]] = None
        self._params = {"random_state": random_state, **kwargs}

    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "BaseForecaster":
        """Fit the model to training data.

        Args:
            X: Feature matrix (n_samples, n_features).
            y: Target vector (n_samples,).
            feature_names: Optional list of feature names.

        Returns:
            self
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions.

        Args:
            X: Feature matrix (n_samples, n_features).

        Returns:
            Predictions (n_samples,).
        """
        pass

    def get_params(self) -> Dict[str, Any]:
        """Return model parameters.

        Returns:
            Dictionary of parameter names and values.
        """
        return self._params.copy()

    def set_params(self, **params) -> "BaseForecaster":
        """Set model parameters.

        Args:
            **params: Parameters to set.

        Returns:
            self
        """
        self._params.update(params)
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
        return self

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Return feature importances if available.

        Returns:
            Dictionary mapping feature names to importance scores, or None.
        """
        return None

    def clone(self) -> "BaseForecaster":
        """Create a new unfitted instance with same parameters.

        Returns:
            New unfitted model instance.
        """
        return self.__class__(**self._params)

    def __repr__(self) -> str:
        params_str = ", ".join(
            f"{k}={v}" for k, v in self._params.items() if k != "random_state"
        )
        return f"{self.__class__.__name__}({params_str})"


# Model registry for dynamic instantiation
MODEL_REGISTRY: Dict[str, type] = {}


def register_model(name: str):
    """Decorator to register a model class.

    Args:
        name: Model name for registry lookup.

    Returns:
        Decorator function.
    """
    def decorator(cls):
        MODEL_REGISTRY[name] = cls
        return cls
    return decorator


def get_model(name: str, **kwargs) -> BaseForecaster:
    """Get model instance by name.

    Args:
        name: Model name.
        **kwargs: Model parameters.

    Returns:
        Model instance.

    Raises:
        KeyError: If model name not found.
    """
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Model '{name}' not found. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](**kwargs)
