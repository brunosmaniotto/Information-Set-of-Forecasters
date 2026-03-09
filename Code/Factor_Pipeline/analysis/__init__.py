"""Factor Analysis Utilities.

Tools for analyzing factor structure stability and cross-survey comparisons.
"""

from .stability import (
    StabilityResult,
    compute_loading_correlation,
    detect_structural_breaks,
    analyze_factor_stability,
    compare_subperiod_factors,
)

from .cross_survey import (
    CrossSurveyFactorResult,
    regress_on_factors,
    compare_survey_factor_loadings,
    analyze_factor_gap_prediction,
    decompose_survey_difference,
)

__all__ = [
    # Stability
    "StabilityResult",
    "compute_loading_correlation",
    "detect_structural_breaks",
    "analyze_factor_stability",
    "compare_subperiod_factors",
    # Cross-survey
    "CrossSurveyFactorResult",
    "regress_on_factors",
    "compare_survey_factor_loadings",
    "analyze_factor_gap_prediction",
    "decompose_survey_difference",
]
