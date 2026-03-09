"""Factor analysis methods."""

from .pca import (
    factor_analysis,
    bai_ng_ic,
    varimax_rotation,
    compute_pca,
    get_top_loadings,
    pca_summary,
    PCAResult,
)

__all__ = [
    "factor_analysis",
    "bai_ng_ic",
    "varimax_rotation",
    "compute_pca",
    "get_top_loadings",
    "pca_summary",
    "PCAResult",
]
