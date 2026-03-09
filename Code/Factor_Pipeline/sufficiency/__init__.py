"""Factor Sufficiency Testing.

Tests whether extracted factors can predict expectations as well as
the full feature set using all 18 models from the main forecasting pipeline.
"""

from .factor_only_models import (
    # Data classes
    FactorModelResult,
    FactorExtractionResult,
    # Core functions
    extract_factors,
    fit_model_on_factors,
    run_sufficiency_test,
    compare_factor_vs_full,
    summarize_sufficiency,
    # Constants
    FACTOR_MODELS,
)

from .comparison import (
    SufficiencyComparison,
    diebold_mariano_test,
    create_comparison,
    create_sufficiency_table,
    summarize_comparisons,
    compare_across_targets,
)

__all__ = [
    # Factor-only models
    "FactorModelResult",
    "FactorExtractionResult",
    "extract_factors",
    "fit_model_on_factors",
    "run_sufficiency_test",
    "compare_factor_vs_full",
    "summarize_sufficiency",
    "FACTOR_MODELS",
    # Comparison utilities
    "SufficiencyComparison",
    "diebold_mariano_test",
    "create_comparison",
    "create_sufficiency_table",
    "summarize_comparisons",
    "compare_across_targets",
]
