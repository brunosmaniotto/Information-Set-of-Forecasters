"""Private Information Tests for Section 4 (Gaps).

Two approaches:

1. Pipeline-Based Tests (Recommended - consistent with paper methodology):
   - survey_value_test: Does adding survey improve predictions?
   - orthogonalized_test: Does unexplained gap predict inflation?
   - cross_survey_test: Do different surveys have different private info?

2. Regression-Based Tests (Legacy - for comparison with literature):
   - gap_predictability_test
   - marginal_information_test
   - encompassing_test
"""

# Pipeline-based tests (recommended)
from .pipeline_tests import (
    # Main tests
    survey_value_test,
    orthogonalized_test,
    cross_survey_test,
    # Result classes
    ModelComparisonResult,
    PrivateInfoTestResult,
    # Utilities
    diebold_mariano_test,
    summarize_private_info_results,
    # Constants
    PRIVATE_INFO_MODELS,
)

# Legacy regression-based tests
from .run_private_info import (
    gap_predictability_test,
    marginal_information_test,
    encompassing_test,
    run_private_info_for_target,
)

from .extended_tests import (
    hln_encompassing_test,
    constrained_forecast_combination,
    orthogonalized_private_info_test,
    cross_survey_information_ranking,
    HLNEncompassingResult,
    ConstrainedCombinationResult,
    OrthogonalizedResult,
)

__all__ = [
    # Pipeline-based tests (recommended)
    "survey_value_test",
    "orthogonalized_test",
    "cross_survey_test",
    "ModelComparisonResult",
    "PrivateInfoTestResult",
    "diebold_mariano_test",
    "summarize_private_info_results",
    "PRIVATE_INFO_MODELS",
    # Legacy regression-based tests
    "gap_predictability_test",
    "marginal_information_test",
    "encompassing_test",
    "run_private_info_for_target",
    # Extended regression tests
    "hln_encompassing_test",
    "constrained_forecast_combination",
    "orthogonalized_private_info_test",
    "cross_survey_information_ranking",
    # Result classes
    "HLNEncompassingResult",
    "ConstrainedCombinationResult",
    "OrthogonalizedResult",
]
