"""Factor Loadings Interpretation.

Tools for interpreting and visualizing factor loadings.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..methods.pca import PCAResult

logger = logging.getLogger(__name__)


@dataclass
class LoadingInterpretation:
    """Interpretation of a single factor's loadings."""

    factor_index: int
    variance_explained: float

    # Top positive and negative loadings
    top_positive: List[Tuple[str, float]]
    top_negative: List[Tuple[str, float]]

    # Category breakdown (if categories provided)
    category_loadings: Optional[Dict[str, float]] = None

    # Suggested interpretation
    suggested_name: Optional[str] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "factor_index": self.factor_index,
            "variance_explained": self.variance_explained,
            "top_positive": self.top_positive,
            "top_negative": self.top_negative,
            "category_loadings": self.category_loadings,
            "suggested_name": self.suggested_name,
        }


def get_signed_loadings(
    result: PCAResult,
    factor_idx: int,
    top_k: int = 5,
    use_rotated: bool = True,
) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]]]:
    """Get top positive and negative loadings for a factor.

    Parameters
    ----------
    result : PCAResult
        PCA results
    factor_idx : int
        Factor index
    top_k : int
        Number of top loadings to return
    use_rotated : bool
        Use rotated loadings if available

    Returns
    -------
    tuple
        (top_positive, top_negative) lists of (name, loading) tuples
    """
    if use_rotated and result.rotated_loadings is not None:
        loadings = result.rotated_loadings
    else:
        loadings = result.loadings

    if factor_idx >= loadings.shape[1]:
        return [], []

    factor_loadings = loadings[:, factor_idx]
    names = result.feature_names or [f"var_{i}" for i in range(len(factor_loadings))]

    # Sort by loading value
    sorted_idx = np.argsort(factor_loadings)

    # Top positive (highest values)
    top_pos_idx = sorted_idx[-top_k:][::-1]
    top_positive = [
        (names[i], float(factor_loadings[i]))
        for i in top_pos_idx
        if factor_loadings[i] > 0
    ]

    # Top negative (lowest values)
    top_neg_idx = sorted_idx[:top_k]
    top_negative = [
        (names[i], float(factor_loadings[i]))
        for i in top_neg_idx
        if factor_loadings[i] < 0
    ]

    return top_positive, top_negative


def compute_category_loadings(
    result: PCAResult,
    factor_idx: int,
    category_map: Dict[str, str],
    use_rotated: bool = True,
) -> Dict[str, float]:
    """Compute average absolute loading by category.

    Parameters
    ----------
    result : PCAResult
        PCA results
    factor_idx : int
        Factor index
    category_map : dict
        Feature name -> category mapping
    use_rotated : bool
        Use rotated loadings

    Returns
    -------
    dict
        Category -> average absolute loading
    """
    if use_rotated and result.rotated_loadings is not None:
        loadings = result.rotated_loadings
    else:
        loadings = result.loadings

    if factor_idx >= loadings.shape[1]:
        return {}

    factor_loadings = loadings[:, factor_idx]
    names = result.feature_names or [f"var_{i}" for i in range(len(factor_loadings))]

    # Aggregate by category
    category_sums = {}
    category_counts = {}

    for i, name in enumerate(names):
        category = category_map.get(name, "Other")
        if category not in category_sums:
            category_sums[category] = 0.0
            category_counts[category] = 0
        category_sums[category] += abs(factor_loadings[i])
        category_counts[category] += 1

    # Average
    category_loadings = {
        cat: category_sums[cat] / category_counts[cat]
        for cat in category_sums
    }

    return category_loadings


def interpret_factor(
    result: PCAResult,
    factor_idx: int,
    category_map: Optional[Dict[str, str]] = None,
    top_k: int = 5,
) -> LoadingInterpretation:
    """Generate interpretation for a single factor.

    Parameters
    ----------
    result : PCAResult
        PCA results
    factor_idx : int
        Factor index
    category_map : dict, optional
        Feature name -> category mapping
    top_k : int
        Number of top loadings

    Returns
    -------
    LoadingInterpretation
    """
    top_positive, top_negative = get_signed_loadings(
        result, factor_idx, top_k=top_k
    )

    category_loadings = None
    if category_map:
        category_loadings = compute_category_loadings(
            result, factor_idx, category_map
        )

    variance_explained = float(result.explained_variance_ratio[factor_idx])

    return LoadingInterpretation(
        factor_index=factor_idx,
        variance_explained=variance_explained,
        top_positive=top_positive,
        top_negative=top_negative,
        category_loadings=category_loadings,
    )


def create_loadings_table(
    result: PCAResult,
    use_rotated: bool = True,
) -> pd.DataFrame:
    """Create a full loadings table.

    Parameters
    ----------
    result : PCAResult
        PCA results
    use_rotated : bool
        Use rotated loadings

    Returns
    -------
    pd.DataFrame
        Loadings table with features as rows, factors as columns
    """
    if use_rotated and result.rotated_loadings is not None:
        loadings = result.rotated_loadings
    else:
        loadings = result.loadings

    names = result.feature_names or [f"var_{i}" for i in range(loadings.shape[0])]
    columns = [f"Factor_{i+1}" for i in range(loadings.shape[1])]

    df = pd.DataFrame(loadings, index=names, columns=columns)
    return df


def create_summary_table(
    result: PCAResult,
    top_k: int = 5,
) -> pd.DataFrame:
    """Create summary table showing top loadings per factor.

    Parameters
    ----------
    result : PCAResult
        PCA results
    top_k : int
        Number of top loadings per factor

    Returns
    -------
    pd.DataFrame
        Summary table
    """
    rows = []

    for i in range(result.n_factors):
        top_positive, top_negative = get_signed_loadings(result, i, top_k=top_k)

        row = {
            "factor": i + 1,
            "variance_explained": result.explained_variance_ratio[i],
            "cumulative_variance": result.cumulative_variance[i],
        }

        # Add top loadings
        for j, (name, load) in enumerate(top_positive[:3]):
            row[f"top_pos_{j+1}"] = f"{name} ({load:.3f})"
        for j, (name, load) in enumerate(top_negative[:3]):
            row[f"top_neg_{j+1}"] = f"{name} ({load:.3f})"

        rows.append(row)

    return pd.DataFrame(rows)


def compute_communalities(result: PCAResult) -> Dict[str, float]:
    """Compute communalities (variance explained per variable).

    Parameters
    ----------
    result : PCAResult
        PCA results

    Returns
    -------
    dict
        Variable name -> communality (sum of squared loadings)
    """
    loadings = result.loadings
    communalities = np.sum(loadings ** 2, axis=1)

    names = result.feature_names or [f"var_{i}" for i in range(len(communalities))]

    return {name: float(comm) for name, comm in zip(names, communalities)}
