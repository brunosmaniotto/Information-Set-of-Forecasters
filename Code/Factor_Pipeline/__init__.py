"""Factor Pipeline.

Extracts latent factors from high-dimensional feature sets and tests:
1. Factor sufficiency: Can k factors predict as well as 200+ features?

Uses all 18 models from the main forecasting pipeline for fair comparison.

Methods:
- Standard PCA decomposition
- Bai-Ng information criterion for factor selection
- Varimax rotation for interpretability

Extensions:
- Sufficiency tests: Compare factor-only vs full-feature models
- Stability analysis: Test factor structure over rolling windows
- Cross-survey analysis: Compare how Michigan/SPF load on common factors
- Interpretability: Automatic factor naming and loading interpretation
"""

from .methods.pca import (
    factor_analysis,
    bai_ng_ic,
    varimax_rotation,
    compute_pca,
    get_top_loadings,
    pca_summary,
    PCAResult,
)

# Sufficiency tests
from .sufficiency import (
    FactorModelResult,
    FactorExtractionResult,
    extract_factors,
    fit_model_on_factors,
    run_sufficiency_test,
    compare_factor_vs_full,
    summarize_sufficiency,
    FACTOR_MODELS,
    SufficiencyComparison,
    diebold_mariano_test,
    create_comparison,
    create_sufficiency_table,
    summarize_comparisons,
    compare_across_targets,
)

# Analysis
from .analysis import (
    StabilityResult,
    analyze_factor_stability,
    compare_subperiod_factors,
    CrossSurveyFactorResult,
    compare_survey_factor_loadings,
    analyze_factor_gap_prediction,
)

# Interpretability
from .interpretability import (
    LoadingInterpretation,
    interpret_factor,
    create_loadings_table,
    create_summary_table,
    FactorNaming,
    name_all_factors,
    create_factor_naming_report,
)

__all__ = [
    # Core PCA
    "factor_analysis",
    "bai_ng_ic",
    "varimax_rotation",
    "compute_pca",
    "get_top_loadings",
    "pca_summary",
    "PCAResult",
    # Sufficiency
    "FactorModelResult",
    "FactorExtractionResult",
    "extract_factors",
    "fit_model_on_factors",
    "run_sufficiency_test",
    "compare_factor_vs_full",
    "summarize_sufficiency",
    "FACTOR_MODELS",
    "SufficiencyComparison",
    "diebold_mariano_test",
    "create_comparison",
    "create_sufficiency_table",
    "summarize_comparisons",
    "compare_across_targets",
    # Analysis
    "StabilityResult",
    "analyze_factor_stability",
    "compare_subperiod_factors",
    "CrossSurveyFactorResult",
    "compare_survey_factor_loadings",
    "analyze_factor_gap_prediction",
    # Interpretability
    "LoadingInterpretation",
    "interpret_factor",
    "create_loadings_table",
    "create_summary_table",
    "FactorNaming",
    "name_all_factors",
    "create_factor_naming_report",
]
