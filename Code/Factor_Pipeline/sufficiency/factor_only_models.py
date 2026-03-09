"""Factor-Only Models for Sufficiency Testing.

Tests whether extracted factors can predict expectations as well as
the full feature set. If so, forecasters may respond to broad macro
conditions rather than specific indicators.

Key Question: Are k factors (from 200+ variables) sufficient for prediction?

Uses all 18 models from the main forecasting pipeline for a fair comparison.
"""

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from ..methods.pca import factor_analysis, PCAResult

# Import from main forecasting pipeline
from ...Forecasting_Pipeline.models import get_model
from ...Forecasting_Pipeline.evaluation.metrics import rmse, mae, r2

logger = logging.getLogger(__name__)

# All 18 models from the main pipeline
FACTOR_MODELS = [
    # Naive (3)
    "random_walk",
    "historical_mean",
    "ar1",
    # Penalized Linear (3)
    "ridge",
    "lasso",
    "elastic_net",
    # Trees (3)
    "random_forest",
    "xgboost",
    "lightgbm",
    # GPR (3)
    "gpr_matern15",
    "gpr_matern25",
    "gpr_rq",
    # Time-Varying (3)
    "rolling_enet",
    "tvp",
    "bsts",
    # State Space (3)
    "ucm",
    "llt",
    "markov_switching",
]


@dataclass
class FactorModelResult:
    """Result of factor-only model fitting."""

    model_name: str
    n_factors: int
    rmse: float
    mae: float
    r2: float
    params: Dict[str, Any]
    factor_importance: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "model_name": self.model_name,
            "n_factors": self.n_factors,
            "rmse": self.rmse,
            "mae": self.mae,
            "r2": self.r2,
            "params": self.params,
            "factor_importance": self.factor_importance,
        }


@dataclass
class FactorExtractionResult:
    """Result of factor extraction."""

    pca_result: PCAResult
    factors_train: np.ndarray
    factors_test: Optional[np.ndarray]
    factor_names: List[str]
    n_factors: int
    explained_variance: float


def extract_factors(
    X_train: np.ndarray,
    X_test: Optional[np.ndarray] = None,
    n_factors: Optional[int] = None,
    selection_criterion: str = "IC2",
    max_factors: int = 20,
    feature_names: Optional[List[str]] = None,
) -> FactorExtractionResult:
    """Extract factors from feature matrix using PCA.

    Args:
        X_train: Training feature matrix (n_samples, n_features).
        X_test: Test feature matrix (optional).
        n_factors: Number of factors (None = use Bai-Ng IC).
        selection_criterion: Bai-Ng criterion ("IC1", "IC2", "IC3").
        max_factors: Maximum factors for Bai-Ng selection.
        feature_names: Names of original features.

    Returns:
        FactorExtractionResult with factors and PCA info.
    """
    # Perform PCA on training data
    pca_result = factor_analysis(
        X_train,
        n_factors=n_factors,
        selection_criterion=selection_criterion,
        max_factors=max_factors,
        apply_varimax=True,
        feature_names=feature_names,
    )

    factors_train = pca_result.factors
    n_factors_selected = pca_result.n_factors

    # Project test data onto same factors
    factors_test = None
    if X_test is not None:
        # Standardize test data using training stats
        X_train_mean = X_train.mean(axis=0)
        X_train_std = X_train.std(axis=0)
        X_train_std[X_train_std < 1e-10] = 1.0

        X_test_std = (X_test - X_train_mean) / X_train_std
        factors_test = X_test_std @ pca_result.loadings

    # Create factor names
    factor_names = [f"Factor_{i+1}" for i in range(n_factors_selected)]

    return FactorExtractionResult(
        pca_result=pca_result,
        factors_train=factors_train,
        factors_test=factors_test,
        factor_names=factor_names,
        n_factors=n_factors_selected,
        explained_variance=float(pca_result.cumulative_variance[n_factors_selected - 1]),
    )


def fit_model_on_factors(
    model_name: str,
    factors_train: np.ndarray,
    y_train: np.ndarray,
    factors_test: np.ndarray,
    y_test: np.ndarray,
    factor_names: List[str],
    n_factors: int,
    params: Optional[Dict[str, Any]] = None,
) -> Optional[FactorModelResult]:
    """Fit a single model on factors and evaluate.

    Args:
        model_name: Name of model from MODEL_REGISTRY.
        factors_train: Training factors (n_train, n_factors).
        y_train: Training target.
        factors_test: Test factors (n_test, n_factors).
        y_test: Test target.
        factor_names: Names of factors.
        n_factors: Number of factors.
        params: Model parameters (optional).

    Returns:
        FactorModelResult or None if model fails.
    """
    try:
        # Get model from registry
        model_params = params or {}
        model = get_model(model_name, **model_params)

        # Fit on training factors
        model.fit(factors_train, y_train, feature_names=factor_names)

        # Predict on test factors
        y_pred = model.predict(factors_test)

        # Compute metrics
        rmse_val = rmse(y_test, y_pred)
        mae_val = mae(y_test, y_pred)
        r2_val = r2(y_test, y_pred)

        # Get feature importance if available
        importance = model.get_feature_importance()

        return FactorModelResult(
            model_name=model_name,
            n_factors=n_factors,
            rmse=rmse_val,
            mae=mae_val,
            r2=r2_val,
            params=model.get_params(),
            factor_importance=importance,
        )

    except Exception as e:
        logger.warning(f"{model_name} failed on factors: {e}")
        return None


def run_sufficiency_test(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_factors: Optional[int] = None,
    selection_criterion: str = "IC2",
    max_factors: int = 20,
    feature_names: Optional[List[str]] = None,
    models: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run sufficiency test with all 18 models.

    Args:
        X_train: Training features (n_train, n_features).
        y_train: Training target.
        X_test: Test features (n_test, n_features).
        y_test: Test target.
        n_factors: Number of factors (None = Bai-Ng).
        selection_criterion: Bai-Ng criterion.
        max_factors: Maximum factors to consider.
        feature_names: Names of original features.
        models: List of model names to run (default: all 18).

    Returns:
        Dictionary with factor extraction info and model results.
    """
    models_to_run = models or FACTOR_MODELS

    logger.info(f"Running sufficiency test with {len(models_to_run)} models")

    # Extract factors
    logger.info("Extracting factors...")
    factor_result = extract_factors(
        X_train=X_train,
        X_test=X_test,
        n_factors=n_factors,
        selection_criterion=selection_criterion,
        max_factors=max_factors,
        feature_names=feature_names,
    )

    logger.info(
        f"Extracted {factor_result.n_factors} factors "
        f"(explains {factor_result.explained_variance:.1%} variance)"
    )

    # Run all models on factors
    model_results = {}
    for model_name in models_to_run:
        logger.info(f"Fitting {model_name} on factors...")

        result = fit_model_on_factors(
            model_name=model_name,
            factors_train=factor_result.factors_train,
            y_train=y_train,
            factors_test=factor_result.factors_test,
            y_test=y_test,
            factor_names=factor_result.factor_names,
            n_factors=factor_result.n_factors,
        )

        if result is not None:
            model_results[model_name] = result
            logger.info(
                f"  {model_name}: RMSE={result.rmse:.4f}, R2={result.r2:.4f}"
            )

    return {
        "n_factors": factor_result.n_factors,
        "explained_variance": factor_result.explained_variance,
        "selection_method": factor_result.pca_result.selection_method,
        "n_models_succeeded": len(model_results),
        "n_models_failed": len(models_to_run) - len(model_results),
        "model_results": model_results,
        "pca_result": factor_result.pca_result,
    }


def compare_factor_vs_full(
    factor_results: Dict[str, FactorModelResult],
    full_results: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """Compare factor-only results to full-feature results.

    Args:
        factor_results: Results from run_sufficiency_test.
        full_results: Dict of model_name -> RMSE from full-feature pipeline.

    Returns:
        Comparison dict with RMSE ratio and sufficiency assessment.
    """
    comparison = {}

    for model_name, factor_result in factor_results.items():
        if model_name in full_results:
            full_rmse = full_results[model_name]
            factor_rmse = factor_result.rmse

            # Ratio > 1 means factors are worse
            ratio = factor_rmse / full_rmse if full_rmse > 0 else float("inf")

            comparison[model_name] = {
                "factor_rmse": factor_rmse,
                "full_rmse": full_rmse,
                "rmse_ratio": ratio,
                "factors_sufficient": ratio < 1.1,  # Within 10%
                "factors_better": ratio < 1.0,
            }

    return comparison


def summarize_sufficiency(
    comparison: Dict[str, Dict[str, float]],
    threshold: float = 1.1,
) -> Dict[str, Any]:
    """Summarize sufficiency test results.

    Args:
        comparison: Output from compare_factor_vs_full.
        threshold: RMSE ratio threshold for sufficiency (default 1.1 = within 10%).

    Returns:
        Summary statistics.
    """
    if not comparison:
        return {"status": "no_comparison_data"}

    n_models = len(comparison)
    n_sufficient = sum(1 for c in comparison.values() if c["rmse_ratio"] < threshold)
    n_better = sum(1 for c in comparison.values() if c["rmse_ratio"] < 1.0)

    ratios = [c["rmse_ratio"] for c in comparison.values()]
    mean_ratio = np.mean(ratios)
    median_ratio = np.median(ratios)

    # Best and worst models for factors
    sorted_by_ratio = sorted(comparison.items(), key=lambda x: x[1]["rmse_ratio"])
    best_for_factors = sorted_by_ratio[:3]
    worst_for_factors = sorted_by_ratio[-3:]

    return {
        "n_models": n_models,
        "n_sufficient": n_sufficient,
        "n_better": n_better,
        "pct_sufficient": n_sufficient / n_models,
        "mean_rmse_ratio": mean_ratio,
        "median_rmse_ratio": median_ratio,
        "best_for_factors": [
            {"model": name, "ratio": data["rmse_ratio"]}
            for name, data in best_for_factors
        ],
        "worst_for_factors": [
            {"model": name, "ratio": data["rmse_ratio"]}
            for name, data in worst_for_factors
        ],
        "conclusion": (
            "Factors appear sufficient"
            if n_sufficient >= n_models * 0.5
            else "Full features outperform factors"
        ),
    }
