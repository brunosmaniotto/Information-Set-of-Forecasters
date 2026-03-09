"""Coibion-Gorodnichenko Tests for Section 3 (Errors).

Core tests:
- Information rigidity test
- Full-information efficiency test
- Sticky information test

Extended tests:
- Asymmetric rigidity
- State-dependent rigidity
- Rolling/TVP estimates
- Quantile regression
- Cross-survey comparison
"""

from .run_cg import (
    information_rigidity_test,
    full_information_efficiency_test,
    sticky_information_test,
    run_cg_tests_for_target,
)

from .extended_tests import (
    asymmetric_cg_test,
    state_dependent_cg_test,
    rolling_cg_test,
    quantile_cg_test,
    cross_survey_rigidity_comparison,
    AsymmetricCGResult,
    StateDependentCGResult,
    RollingCGResult,
    QuantileCGResult,
)

__all__ = [
    # Core tests
    "information_rigidity_test",
    "full_information_efficiency_test",
    "sticky_information_test",
    "run_cg_tests_for_target",
    # Extended tests
    "asymmetric_cg_test",
    "state_dependent_cg_test",
    "rolling_cg_test",
    "quantile_cg_test",
    "cross_survey_rigidity_comparison",
    # Result classes
    "AsymmetricCGResult",
    "StateDependentCGResult",
    "RollingCGResult",
    "QuantileCGResult",
]
