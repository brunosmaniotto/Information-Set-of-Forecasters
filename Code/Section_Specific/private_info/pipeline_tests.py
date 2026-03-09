"""Pipeline-Based Private Information Tests.

Tests whether survey forecasts contain private information using the full
forecasting pipeline + interpretability approach (consistent with paper methodology).

Two main tests:
1. Survey Value Test: Does adding survey forecast to features improve predictions?
2. Orthogonalized Test: Does the unexplained part of the gap predict inflation?

Statistical significance via Diebold-Mariano test.
Interpretation via SHAP importance.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from ...Forecasting_Pipeline.models import get_model
from ...Forecasting_Pipeline.evaluation.metrics import rmse

logger = logging.getLogger(__name__)

# Models to use (all 18 from main pipeline)
PRIVATE_INFO_MODELS = [
    "random_walk",
    "historical_mean",
    "ar1",
    "ridge",
    "lasso",
    "elastic_net",
    "random_forest",
    "xgboost",
    "lightgbm",
    "gpr_matern15",
    "gpr_matern25",
    "gpr_rq",
    "rolling_enet",
    "tvp",
    "bsts",
    "ucm",
    "llt",
    "markov_switching",
]


@dataclass
class ModelComparisonResult:
    """Result of comparing models with and without survey."""

    model_name: str
    rmse_without_survey: float
    rmse_with_survey: float
    rmse_improvement: float  # (without - with) / without * 100
    dm_statistic: float
    dm_pvalue: float
    survey_improves: bool  # DM significant and positive improvement
    shap_importance_survey: Optional[float] = None

    def to_dict(self) -> Dict:
        return {
            "model_name": self.model_name,
            "rmse_without_survey": self.rmse_without_survey,
            "rmse_with_survey": self.rmse_with_survey,
            "rmse_improvement_pct": self.rmse_improvement,
            "dm_statistic": self.dm_statistic,
            "dm_pvalue": self.dm_pvalue,
            "survey_improves": self.survey_improves,
            "shap_importance_survey": self.shap_importance_survey,
        }


@dataclass
class PrivateInfoTestResult:
    """Result of private information test."""

    test_name: str
    target: str  # e.g., "michigan_1yr"
    n_obs: int

    # Model-level results
    model_results: Dict[str, ModelComparisonResult] = field(default_factory=dict)

    # Aggregate statistics
    n_models_improved: int = 0
    n_models_significant: int = 0
    mean_rmse_improvement: float = 0.0
    median_rmse_improvement: float = 0.0

    # Overall conclusion
    has_private_info: bool = False
    conclusion: str = ""

    def to_dict(self) -> Dict:
        return {
            "test_name": self.test_name,
            "target": self.target,
            "n_obs": self.n_obs,
            "n_models_improved": self.n_models_improved,
            "n_models_significant": self.n_models_significant,
            "mean_rmse_improvement_pct": self.mean_rmse_improvement,
            "median_rmse_improvement_pct": self.median_rmse_improvement,
            "has_private_info": self.has_private_info,
            "conclusion": self.conclusion,
            "model_results": {
                name: result.to_dict()
                for name, result in self.model_results.items()
            },
        }


def diebold_mariano_test(
    errors1: np.ndarray,
    errors2: np.ndarray,
    h: int = 1,
) -> Tuple[float, float]:
    """Diebold-Mariano test for equal predictive accuracy.

    Tests H0: E[d_t] = 0 where d_t = e1_t² - e2_t²

    Args:
        errors1: Errors from model 1.
        errors2: Errors from model 2.
        h: Forecast horizon.

    Returns:
        (DM statistic, p-value). Positive statistic means model 2 is better.
    """
    d = errors1 ** 2 - errors2 ** 2
    n = len(d)

    if n < 10:
        return np.nan, np.nan

    mean_d = np.mean(d)

    # HAC variance (Newey-West)
    gamma_0 = np.var(d, ddof=1)
    var_d = gamma_0

    for k in range(1, min(h, n - 1)):
        if n > k:
            gamma_k = np.cov(d[:-k], d[k:])[0, 1]
            var_d += 2 * (1 - k / h) * gamma_k

    if var_d > 0:
        dm_stat = mean_d / np.sqrt(var_d / n)
    else:
        dm_stat = 0.0

    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    return float(dm_stat), float(p_value)


def compute_shap_importance(
    model,
    X: np.ndarray,
    feature_names: List[str],
    target_feature: str,
) -> Optional[float]:
    """Compute SHAP importance for a specific feature.

    Args:
        model: Fitted model.
        X: Feature matrix.
        feature_names: List of feature names.
        target_feature: Feature to compute importance for.

    Returns:
        Mean absolute SHAP value for the target feature, or None if fails.
    """
    try:
        import shap

        # Get the underlying model
        if hasattr(model, 'model_'):
            underlying = model.model_
        else:
            underlying = model

        # Create explainer based on model type
        model_name = model.__class__.__name__.lower()

        if 'xgboost' in model_name or 'lightgbm' in model_name:
            explainer = shap.TreeExplainer(underlying)
        elif 'randomforest' in model_name or 'forest' in model_name:
            explainer = shap.TreeExplainer(underlying)
        elif hasattr(underlying, 'coef_'):
            # Linear model - use linear explainer
            explainer = shap.LinearExplainer(underlying, X)
        else:
            # Fall back to kernel explainer (slow)
            # Use subset for speed
            X_subset = X[:min(50, len(X))]
            explainer = shap.KernelExplainer(model.predict, X_subset)

        # Compute SHAP values
        shap_values = explainer.shap_values(X)

        # Find target feature index
        if target_feature in feature_names:
            idx = feature_names.index(target_feature)
            importance = float(np.mean(np.abs(shap_values[:, idx])))
            return importance

        return None

    except Exception as e:
        logger.debug(f"SHAP computation failed: {e}")
        return None


def run_single_model_comparison(
    model_name: str,
    X_without: np.ndarray,
    X_with: np.ndarray,
    y: np.ndarray,
    feature_names_without: List[str],
    feature_names_with: List[str],
    survey_feature_name: str,
    train_ratio: float = 0.7,
) -> Optional[ModelComparisonResult]:
    """Run comparison for a single model.

    Args:
        model_name: Name of model.
        X_without: Features without survey.
        X_with: Features with survey.
        y: Target (realized inflation).
        feature_names_without: Feature names without survey.
        feature_names_with: Feature names with survey.
        survey_feature_name: Name of the survey feature.
        train_ratio: Train/test split ratio.

    Returns:
        ModelComparisonResult or None if model fails.
    """
    try:
        n = len(y)
        n_train = int(n * train_ratio)

        # Split data
        X_without_train, X_without_test = X_without[:n_train], X_without[n_train:]
        X_with_train, X_with_test = X_with[:n_train], X_with[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]

        # Model without survey
        model_without = get_model(model_name)
        model_without.fit(X_without_train, y_train, feature_names=feature_names_without)
        pred_without = model_without.predict(X_without_test)
        errors_without = y_test - pred_without
        rmse_without = rmse(y_test, pred_without)

        # Model with survey
        model_with = get_model(model_name)
        model_with.fit(X_with_train, y_train, feature_names=feature_names_with)
        pred_with = model_with.predict(X_with_test)
        errors_with = y_test - pred_with
        rmse_with = rmse(y_test, pred_with)

        # DM test
        dm_stat, dm_pval = diebold_mariano_test(errors_without, errors_with)

        # Improvement
        improvement = (rmse_without - rmse_with) / rmse_without * 100 if rmse_without > 0 else 0

        # Survey improves if: RMSE decreased AND DM test significant at 10%
        survey_improves = improvement > 0 and dm_pval < 0.10

        # SHAP importance of survey feature
        shap_importance = compute_shap_importance(
            model_with, X_with_test, feature_names_with, survey_feature_name
        )

        return ModelComparisonResult(
            model_name=model_name,
            rmse_without_survey=rmse_without,
            rmse_with_survey=rmse_with,
            rmse_improvement=improvement,
            dm_statistic=dm_stat,
            dm_pvalue=dm_pval,
            survey_improves=survey_improves,
            shap_importance_survey=shap_importance,
        )

    except Exception as e:
        logger.warning(f"{model_name} failed: {e}")
        return None


def survey_value_test(
    X: np.ndarray,
    y_realized: np.ndarray,
    survey_forecast: np.ndarray,
    feature_names: List[str],
    survey_name: str = "survey",
    models: Optional[List[str]] = None,
    train_ratio: float = 0.7,
) -> PrivateInfoTestResult:
    """Test if survey forecast adds predictive value.

    Compares models trained on:
    - Public features only
    - Public features + survey forecast

    Args:
        X: Public features matrix.
        y_realized: Realized inflation.
        survey_forecast: Survey forecast to test.
        feature_names: Names of public features.
        survey_name: Name of survey (for reporting).
        models: List of models to run (default: all 18).
        train_ratio: Train/test split ratio.

    Returns:
        PrivateInfoTestResult.
    """
    models_to_run = models or PRIVATE_INFO_MODELS

    logger.info(f"Running survey value test for {survey_name}")
    logger.info(f"  Features: {X.shape[1]}, Observations: {len(y_realized)}")

    # Prepare data
    # Remove NaN
    mask = ~(np.isnan(y_realized) | np.isnan(survey_forecast))
    for j in range(X.shape[1]):
        mask &= ~np.isnan(X[:, j])

    X_clean = X[mask]
    y_clean = y_realized[mask]
    survey_clean = survey_forecast[mask]

    n_obs = len(y_clean)
    logger.info(f"  Clean observations: {n_obs}")

    # Features without and with survey
    X_without = X_clean
    X_with = np.column_stack([X_clean, survey_clean])

    feature_names_without = feature_names.copy()
    feature_names_with = feature_names + [survey_name]

    # Run all models
    model_results = {}
    for model_name in models_to_run:
        logger.info(f"  Running {model_name}...")
        result = run_single_model_comparison(
            model_name=model_name,
            X_without=X_without,
            X_with=X_with,
            y=y_clean,
            feature_names_without=feature_names_without,
            feature_names_with=feature_names_with,
            survey_feature_name=survey_name,
            train_ratio=train_ratio,
        )
        if result is not None:
            model_results[model_name] = result
            logger.info(
                f"    RMSE: {result.rmse_without_survey:.4f} -> {result.rmse_with_survey:.4f} "
                f"({result.rmse_improvement:+.1f}%), p={result.dm_pvalue:.3f}"
            )

    # Aggregate results
    improvements = [r.rmse_improvement for r in model_results.values()]
    n_improved = sum(1 for r in model_results.values() if r.rmse_improvement > 0)
    n_significant = sum(1 for r in model_results.values() if r.survey_improves)

    mean_improvement = np.mean(improvements) if improvements else 0
    median_improvement = np.median(improvements) if improvements else 0

    # Conclusion: private info if majority of models improve significantly
    has_private_info = n_significant >= len(model_results) * 0.3  # 30% threshold

    if has_private_info:
        conclusion = (
            f"Evidence of private information: {n_significant}/{len(model_results)} models "
            f"show significant improvement (mean {mean_improvement:+.1f}%)"
        )
    else:
        conclusion = (
            f"No strong evidence of private information: only {n_significant}/{len(model_results)} "
            f"models show significant improvement"
        )

    return PrivateInfoTestResult(
        test_name="survey_value_test",
        target=survey_name,
        n_obs=n_obs,
        model_results=model_results,
        n_models_improved=n_improved,
        n_models_significant=n_significant,
        mean_rmse_improvement=mean_improvement,
        median_rmse_improvement=median_improvement,
        has_private_info=has_private_info,
        conclusion=conclusion,
    )


def orthogonalized_test(
    X: np.ndarray,
    y_realized: np.ndarray,
    gap: np.ndarray,
    feature_names: List[str],
    survey_name: str = "survey",
    models: Optional[List[str]] = None,
    train_ratio: float = 0.7,
) -> PrivateInfoTestResult:
    """Test if unexplained gap contains private information.

    Step 1: Predict gap from public features, get residual (unexplained gap)
    Step 2: Compare models with and without gap_residual for predicting realized

    This tests specifically for information NOT in public features.

    Args:
        X: Public features matrix.
        y_realized: Realized inflation.
        gap: Gap = survey - benchmark.
        feature_names: Names of public features.
        survey_name: Name of survey (for reporting).
        models: List of models to run (default: all 18).
        train_ratio: Train/test split ratio.

    Returns:
        PrivateInfoTestResult.
    """
    models_to_run = models or PRIVATE_INFO_MODELS

    logger.info(f"Running orthogonalized test for {survey_name}")

    # Remove NaN
    mask = ~(np.isnan(y_realized) | np.isnan(gap))
    for j in range(X.shape[1]):
        mask &= ~np.isnan(X[:, j])

    X_clean = X[mask]
    y_clean = y_realized[mask]
    gap_clean = gap[mask]

    n_obs = len(y_clean)
    n_train = int(n_obs * train_ratio)

    logger.info(f"  Clean observations: {n_obs}")

    # Step 1: Get unexplained gap (orthogonalized)
    # Use Ridge to predict gap from features, take residual
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    # Fit on training data only to avoid leakage
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_scaled[:n_train], gap_clean[:n_train])

    # Predict gap for all observations
    gap_predicted = ridge.predict(X_scaled)
    gap_residual = gap_clean - gap_predicted

    logger.info(f"  Gap R² from public features: {ridge.score(X_scaled, gap_clean):.3f}")
    logger.info(f"  Gap residual std: {np.std(gap_residual):.4f}")

    # Step 2: Compare models with and without gap_residual
    X_without = X_clean
    X_with = np.column_stack([X_clean, gap_residual])

    feature_names_without = feature_names.copy()
    feature_names_with = feature_names + ["gap_residual"]

    # Run all models
    model_results = {}
    for model_name in models_to_run:
        logger.info(f"  Running {model_name}...")
        result = run_single_model_comparison(
            model_name=model_name,
            X_without=X_without,
            X_with=X_with,
            y=y_clean,
            feature_names_without=feature_names_without,
            feature_names_with=feature_names_with,
            survey_feature_name="gap_residual",
            train_ratio=train_ratio,
        )
        if result is not None:
            model_results[model_name] = result
            logger.info(
                f"    RMSE: {result.rmse_without_survey:.4f} -> {result.rmse_with_survey:.4f} "
                f"({result.rmse_improvement:+.1f}%), p={result.dm_pvalue:.3f}"
            )

    # Aggregate results
    improvements = [r.rmse_improvement for r in model_results.values()]
    n_improved = sum(1 for r in model_results.values() if r.rmse_improvement > 0)
    n_significant = sum(1 for r in model_results.values() if r.survey_improves)

    mean_improvement = np.mean(improvements) if improvements else 0
    median_improvement = np.median(improvements) if improvements else 0

    # Conclusion
    has_private_info = n_significant >= len(model_results) * 0.3

    if has_private_info:
        conclusion = (
            f"Evidence of private information (orthogonalized): {n_significant}/{len(model_results)} "
            f"models improve with unexplained gap (mean {mean_improvement:+.1f}%)"
        )
    else:
        conclusion = (
            f"No private information detected: unexplained gap does not improve predictions "
            f"({n_significant}/{len(model_results)} significant)"
        )

    return PrivateInfoTestResult(
        test_name="orthogonalized_test",
        target=survey_name,
        n_obs=n_obs,
        model_results=model_results,
        n_models_improved=n_improved,
        n_models_significant=n_significant,
        mean_rmse_improvement=mean_improvement,
        median_rmse_improvement=median_improvement,
        has_private_info=has_private_info,
        conclusion=conclusion,
    )


def cross_survey_test(
    X: np.ndarray,
    y_realized: np.ndarray,
    survey1_forecast: np.ndarray,
    survey2_forecast: np.ndarray,
    feature_names: List[str],
    survey1_name: str = "spf",
    survey2_name: str = "michigan",
    models: Optional[List[str]] = None,
    train_ratio: float = 0.7,
) -> Dict[str, PrivateInfoTestResult]:
    """Test if different surveys have different private information.

    Compares:
    - Features + survey1 vs features only
    - Features + survey2 vs features only
    - Features + both surveys vs features + one survey

    Args:
        X: Public features matrix.
        y_realized: Realized inflation.
        survey1_forecast: First survey forecast.
        survey2_forecast: Second survey forecast.
        feature_names: Names of public features.
        survey1_name: Name of first survey.
        survey2_name: Name of second survey.
        models: List of models to run.
        train_ratio: Train/test split ratio.

    Returns:
        Dictionary of test results.
    """
    logger.info(f"Running cross-survey test: {survey1_name} vs {survey2_name}")

    results = {}

    # Test 1: Does survey1 add value?
    results[f"{survey1_name}_value"] = survey_value_test(
        X=X,
        y_realized=y_realized,
        survey_forecast=survey1_forecast,
        feature_names=feature_names,
        survey_name=survey1_name,
        models=models,
        train_ratio=train_ratio,
    )

    # Test 2: Does survey2 add value?
    results[f"{survey2_name}_value"] = survey_value_test(
        X=X,
        y_realized=y_realized,
        survey_forecast=survey2_forecast,
        feature_names=feature_names,
        survey_name=survey2_name,
        models=models,
        train_ratio=train_ratio,
    )

    # Test 3: Does survey2 add value beyond survey1?
    # Add survey1 to features first
    mask = ~(np.isnan(y_realized) | np.isnan(survey1_forecast) | np.isnan(survey2_forecast))
    for j in range(X.shape[1]):
        mask &= ~np.isnan(X[:, j])

    X_with_s1 = np.column_stack([X[mask], survey1_forecast[mask]])
    features_with_s1 = feature_names + [survey1_name]

    results[f"{survey2_name}_beyond_{survey1_name}"] = survey_value_test(
        X=X_with_s1,
        y_realized=y_realized[mask],
        survey_forecast=survey2_forecast[mask],
        feature_names=features_with_s1,
        survey_name=survey2_name,
        models=models,
        train_ratio=train_ratio,
    )

    # Test 4: Does survey1 add value beyond survey2?
    X_with_s2 = np.column_stack([X[mask], survey2_forecast[mask]])
    features_with_s2 = feature_names + [survey2_name]

    results[f"{survey1_name}_beyond_{survey2_name}"] = survey_value_test(
        X=X_with_s2,
        y_realized=y_realized[mask],
        survey_forecast=survey1_forecast[mask],
        feature_names=features_with_s2,
        survey_name=survey1_name,
        models=models,
        train_ratio=train_ratio,
    )

    return results


def summarize_private_info_results(
    results: Dict[str, PrivateInfoTestResult],
) -> pd.DataFrame:
    """Create summary table of private info test results.

    Args:
        results: Dictionary of test name -> PrivateInfoTestResult.

    Returns:
        Summary DataFrame.
    """
    rows = []
    for test_name, result in results.items():
        rows.append({
            "test": test_name,
            "target": result.target,
            "n_obs": result.n_obs,
            "n_models": len(result.model_results),
            "n_improved": result.n_models_improved,
            "n_significant": result.n_models_significant,
            "mean_improvement_pct": result.mean_rmse_improvement,
            "has_private_info": result.has_private_info,
            "conclusion": result.conclusion,
        })

    return pd.DataFrame(rows)
