"""Forecasting models.

18 models across 6 classes:
- Naive (3): random_walk, historical_mean, ar1
- Penalized Linear (3): ridge, lasso, elastic_net
- Trees (3): random_forest, xgboost, lightgbm
- Gaussian Process (3): gpr_matern15, gpr_matern25, gpr_rq
- Time-Varying (3): rolling_enet, tvp, bsts
- State Space (3): ucm, llt, markov_switching

Note: ARIMAX and DFM were removed from the pipeline.
"""

from .base import BaseForecaster, MODEL_REGISTRY, get_model, register_model

# Naive models
from .naive import RandomWalk, HistoricalMean, AR1

# Linear models
from .linear import Ridge, Lasso, ElasticNet

# Tree models
from .tree import RandomForest, XGBoost, LightGBM

# Nonparametric models
from .timeseries import GaussianProcessForecaster

# Rolling and time-varying models
from .rolling import RollingElasticNet, TVPRegression

# State space models
from .statespace import UCM, LocalLinearTrend, BSTS, MarkovSwitching

# Fallback utilities
from .fallback import (
    FallbackTracker,
    FallbackElasticNet,
    fit_with_fallback,
    is_convergence_risk_model,
    CONVERGENCE_RISK_MODELS,
)


__all__ = [
    # Base
    "BaseForecaster",
    "MODEL_REGISTRY",
    "get_model",
    "register_model",
    # Naive
    "RandomWalk",
    "HistoricalMean",
    "AR1",
    # Linear
    "Ridge",
    "Lasso",
    "ElasticNet",
    # Trees
    "RandomForest",
    "XGBoost",
    "LightGBM",
    # Nonparametric
    "GaussianProcessForecaster",
    # Rolling/TVP
    "RollingElasticNet",
    "TVPRegression",
    # State space
    "UCM",
    "LocalLinearTrend",
    "BSTS",
    "MarkovSwitching",
    # Fallback utilities
    "FallbackTracker",
    "FallbackElasticNet",
    "fit_with_fallback",
    "is_convergence_risk_model",
    "CONVERGENCE_RISK_MODELS",
]
