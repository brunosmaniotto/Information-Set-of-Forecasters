"""Statistical Pipeline - forecast comparison tests."""

from .tests_stat.diebold_mariano import (
    dm_test,
    dm_test_from_errors,
    pairwise_dm_tests,
    holm_bonferroni_correction,
    holm_adjust_pvalue_matrix,
    bh_adjust_pvalue_matrix,
    DMTestResult,
)
from .tests_stat.giacomini_white import (
    gw_test,
    gw_test_simple,
    gw_test_recession,
    GWTestResult,
)
from .tests_stat.mcs import mcs_test, MCSResult
from .tests_stat.spa import spa_test, reality_check, SPAResult

__all__ = [
    # Diebold-Mariano
    "dm_test",
    "dm_test_from_errors",
    "pairwise_dm_tests",
    "holm_bonferroni_correction",
    "holm_adjust_pvalue_matrix",
    "bh_adjust_pvalue_matrix",
    "DMTestResult",
    # Giacomini-White
    "gw_test",
    "gw_test_simple",
    "gw_test_recession",
    "GWTestResult",
    # MCS
    "mcs_test",
    "MCSResult",
    # SPA
    "spa_test",
    "reality_check",
    "SPAResult",
]
