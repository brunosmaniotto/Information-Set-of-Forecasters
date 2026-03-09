"""Automatic Factor Naming.

Suggests interpretive names for factors based on loading patterns.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


from ..methods.pca import PCAResult
from .loadings import get_signed_loadings, compute_category_loadings

logger = logging.getLogger(__name__)


# Category patterns for common macroeconomic variables
CATEGORY_PATTERNS = {
    "inflation": ["cpi", "pce", "inflation", "price"],
    "labor": ["unemployment", "payroll", "jobs", "employment", "labor", "claims"],
    "output": ["gdp", "industrial", "production", "output", "capacity"],
    "financial": ["rate", "yield", "spread", "stock", "bond", "credit"],
    "sentiment": ["sentiment", "confidence", "expectations", "survey"],
    "housing": ["housing", "home", "mortgage", "construction"],
    "trade": ["import", "export", "trade", "dollar"],
    "monetary": ["fed", "money", "m1", "m2", "reserve"],
    "oil": ["oil", "energy", "gasoline", "wti", "brent"],
}


def categorize_feature(name: str) -> str:
    """Categorize a feature name based on patterns.

    Parameters
    ----------
    name : str
        Feature name

    Returns
    -------
    str
        Category name
    """
    name_lower = name.lower()

    for category, patterns in CATEGORY_PATTERNS.items():
        for pattern in patterns:
            if pattern in name_lower:
                return category

    return "other"


def auto_categorize_features(feature_names: List[str]) -> Dict[str, str]:
    """Automatically categorize all features.

    Parameters
    ----------
    feature_names : list
        List of feature names

    Returns
    -------
    dict
        Feature name -> category
    """
    return {name: categorize_feature(name) for name in feature_names}


def suggest_factor_name(
    result: PCAResult,
    factor_idx: int,
    category_map: Optional[Dict[str, str]] = None,
    top_k: int = 5,
) -> Tuple[str, float]:
    """Suggest a name for a factor based on loadings.

    Parameters
    ----------
    result : PCAResult
        PCA results
    factor_idx : int
        Factor index
    category_map : dict, optional
        Feature -> category mapping
    top_k : int
        Number of top loadings to consider

    Returns
    -------
    tuple
        (suggested_name, confidence)
    """
    if category_map is None:
        if result.feature_names:
            category_map = auto_categorize_features(result.feature_names)
        else:
            return f"Factor {factor_idx + 1}", 0.0

    # Get category loadings
    cat_loadings = compute_category_loadings(
        result, factor_idx, category_map, use_rotated=True
    )

    if not cat_loadings:
        return f"Factor {factor_idx + 1}", 0.0

    # Find dominant category
    sorted_cats = sorted(cat_loadings.items(), key=lambda x: x[1], reverse=True)
    top_category = sorted_cats[0][0]
    top_loading = sorted_cats[0][1]

    # Compute confidence based on how dominant the top category is
    total_loading = sum(cat_loadings.values())
    confidence = top_loading / total_loading if total_loading > 0 else 0.0

    # Get sign from top loadings
    top_pos, top_neg = get_signed_loadings(result, factor_idx, top_k=3)

    # Determine direction
    if len(top_pos) >= len(top_neg):
        direction = ""
    else:
        direction = "Weak "

    # Category-specific names
    name_templates = {
        "inflation": "{direction}Inflation Pressure",
        "labor": "{direction}Labor Market",
        "output": "{direction}Economic Activity",
        "financial": "{direction}Financial Conditions",
        "sentiment": "{direction}Consumer Sentiment",
        "housing": "{direction}Housing Market",
        "trade": "{direction}Trade/External",
        "monetary": "{direction}Monetary Conditions",
        "oil": "{direction}Energy/Oil",
        "other": "Factor {idx}",
    }

    template = name_templates.get(top_category, "Factor {idx}")
    name = template.format(direction=direction, idx=factor_idx + 1)

    return name.strip(), confidence


@dataclass
class FactorNaming:
    """Named factor with interpretation."""

    index: int
    suggested_name: str
    confidence: float
    variance_explained: float
    dominant_category: str
    category_breakdown: Dict[str, float]

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "index": self.index,
            "suggested_name": self.suggested_name,
            "confidence": self.confidence,
            "variance_explained": self.variance_explained,
            "dominant_category": self.dominant_category,
            "category_breakdown": self.category_breakdown,
        }


def name_all_factors(
    result: PCAResult,
    category_map: Optional[Dict[str, str]] = None,
) -> List[FactorNaming]:
    """Generate names for all factors.

    Parameters
    ----------
    result : PCAResult
        PCA results
    category_map : dict, optional
        Feature -> category mapping

    Returns
    -------
    list
        List of FactorNaming objects
    """
    if category_map is None and result.feature_names:
        category_map = auto_categorize_features(result.feature_names)

    named_factors = []

    for i in range(result.n_factors):
        name, confidence = suggest_factor_name(result, i, category_map)

        cat_loadings = {}
        if category_map:
            cat_loadings = compute_category_loadings(result, i, category_map)

        dominant_cat = "unknown"
        if cat_loadings:
            dominant_cat = max(cat_loadings.items(), key=lambda x: x[1])[0]

        named_factors.append(FactorNaming(
            index=i,
            suggested_name=name,
            confidence=confidence,
            variance_explained=float(result.explained_variance_ratio[i]),
            dominant_category=dominant_cat,
            category_breakdown=cat_loadings,
        ))

    return named_factors


def create_factor_naming_report(
    result: PCAResult,
    category_map: Optional[Dict[str, str]] = None,
) -> str:
    """Create a text report with factor names and interpretations.

    Parameters
    ----------
    result : PCAResult
        PCA results
    category_map : dict, optional
        Feature -> category mapping

    Returns
    -------
    str
        Report text
    """
    named_factors = name_all_factors(result, category_map)

    lines = ["Factor Naming Report", "=" * 50, ""]

    total_var = float(result.cumulative_variance[-1])
    lines.append(f"Total factors: {result.n_factors}")
    lines.append(f"Total variance explained: {total_var:.1%}")
    lines.append("")

    for factor in named_factors:
        lines.append(f"Factor {factor.index + 1}: {factor.suggested_name}")
        lines.append(f"  Variance explained: {factor.variance_explained:.1%}")
        lines.append(f"  Confidence: {factor.confidence:.1%}")
        lines.append(f"  Dominant category: {factor.dominant_category}")

        if factor.category_breakdown:
            lines.append("  Category breakdown:")
            sorted_cats = sorted(
                factor.category_breakdown.items(),
                key=lambda x: x[1],
                reverse=True
            )[:5]
            for cat, load in sorted_cats:
                lines.append(f"    {cat}: {load:.3f}")

        lines.append("")

    return "\n".join(lines)
