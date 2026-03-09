"""Ensemble methods for forecast combination."""

from .simple import MeanEnsemble, MedianEnsemble
from .weighted import InverseRMSEEnsemble, CustomWeightedEnsemble
from .selective import TopKEnsemble, ThresholdEnsemble
from .meta import BayesianModelAveraging, StackingEnsemble, ConstrainedCombination

__all__ = [
    # Simple
    "MeanEnsemble",
    "MedianEnsemble",
    # Weighted
    "InverseRMSEEnsemble",
    "CustomWeightedEnsemble",
    # Selective
    "TopKEnsemble",
    "ThresholdEnsemble",
    # Meta
    "BayesianModelAveraging",
    "StackingEnsemble",
    "ConstrainedCombination",
]


# Registry of ensemble methods
ENSEMBLE_REGISTRY = {
    "mean": MeanEnsemble,
    "median": MedianEnsemble,
    "inverse_rmse": InverseRMSEEnsemble,
    "top_5": lambda: TopKEnsemble(k=5),
    "bma": BayesianModelAveraging,
    # Stacking with strong regularization (alpha=100) to prevent overfitting
    "stacking": lambda: StackingEnsemble(positive=True, alpha=100.0),
    "stacking_unconstrained": lambda: StackingEnsemble(positive=False, alpha=100.0),
}


def get_ensemble(name: str, **kwargs):
    """Get ensemble instance by name.

    Args:
        name: Ensemble name.
        **kwargs: Additional arguments.

    Returns:
        Ensemble instance.
    """
    if name not in ENSEMBLE_REGISTRY:
        raise KeyError(f"Ensemble '{name}' not found. Available: {list(ENSEMBLE_REGISTRY.keys())}")

    ensemble_cls = ENSEMBLE_REGISTRY[name]
    if callable(ensemble_cls) and not isinstance(ensemble_cls, type):
        # Lambda function
        return ensemble_cls()
    return ensemble_cls(**kwargs)
