"""Rationality Benchmarks - Phillips Curve BMA, BVAR, and ML Oracle.

Three rationality benchmarks for inflation expectations research:
- PC-BMA: Phillips Curve Bayesian Model Averaging (theory-driven)
- BVAR: Bayesian VAR with Minnesota prior (atheoretic)
- ML Oracle: Full ML pipeline with 25 models (data-driven upper bound)

Usage:
    # Run ML Oracle
    python -m Code.Rationality_Benchmarks.run_ml_oracle

    # Load forecasts
    from Code.Rationality_Benchmarks import load_oracle_forecasts
    forecasts = load_oracle_forecasts()
"""

from .phillips_curve import PhillipsCurveBMA
from .bvar import GLPBVAR, load_bvar_forecasts, check_bvar_available
from .ml_oracle import (
    MLOracle,
    load_oracle_forecasts,
    get_oracle_for_survey,
    run_ml_oracle,
    FIXED_MODELS,
    TUNED_MODEL_NAMES,
)

__all__ = [
    # Phillips Curve BMA
    "PhillipsCurveBMA",
    # BVAR
    "GLPBVAR",
    "load_bvar_forecasts",
    "check_bvar_available",
    # ML Oracle
    "MLOracle",
    "load_oracle_forecasts",
    "get_oracle_for_survey",
    "run_ml_oracle",
    "FIXED_MODELS",
    "TUNED_MODEL_NAMES",
]
