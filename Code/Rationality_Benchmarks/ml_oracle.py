"""ML Oracle Benchmark - Full Implementation.

The ML Oracle provides the rationality benchmark for computing gaps between
survey expectations and optimal forecasts. It uses the SAME methodology as
the main forecasting pipeline to ensure fair comparison.

Design Principles:
1. Consistency: Same models, same tuning, same CV as main pipeline
2. Feature superset: Includes inflation at survey time (lagged relative to t+h target)
3. 30 models: 5 fixed + 18 tuned + 7 ensembles (matching main pipeline)

Pipeline Structure:
- Phase 1: Tune hyperparameters on first 70% using expanding CV
- Phase 2: Generate rolling predictions for FULL sample (all 23 base models)
- Phase 3: Generate ensemble predictions by combining base model forecasts

Target Construction:
- At survey time t, predict inflation at t+h
- h = 4Q (1yr), 20Q (5yr), 40Q (10yr)
- Inflation at t IS included (it's lagged relative to the t+h target)
- Inflation at t+h is the TARGET (excluded from features)

Gap Requirement:
- Gap targets must exist for the full sample so the main forecasting pipeline
  can train on them with the standard 70/30 split.

SYNC NOTE - IMPORTANT:
=======================
The ML Oracle should be a SUPERSET of the main forecasting pipeline:
- Same 18 tuned models (from Code.Forecasting_Pipeline.models.MODEL_REGISTRY)
- Same 7 ensemble methods (from Code.Forecasting_Pipeline.ensemble)
- Same CV structure (ExpandingWindowCV with horizon-appropriate gap)
- Additional fixed baseline models (5) for benchmark comparison

When updating the main pipeline, CHECK if ML Oracle needs corresponding updates:
- New models added to MODEL_REGISTRY → add to TUNED_MODELS list here
- New ensemble methods → add to ensemble_configs in generate_ensemble_predictions()
- CV parameter changes → verify consistency with this file

Key differences (by design):
- ML Oracle uses ROLLING predictions (refit at each t); main pipeline uses fixed split
- ML Oracle includes inflation at t as feature; main pipeline excludes for survey targets
- ML Oracle produces predictions for FULL sample; main pipeline only for eval period
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from .config import (
    DATA_BENCHMARKS,
    DATA_PROCESSED,
    RANDOM_SEED,
    SURVEY_HORIZONS,
)

logger = logging.getLogger(__name__)

# =============================================================================
# Configuration
# =============================================================================

# Forecast horizons in quarters
FORECAST_HORIZONS = [4, 20, 40]

# Target column (realized inflation)
TARGET_COLUMN = "cpi_headline_yoy"

# Minimum training observations
MIN_TRAIN_OBS = 40

# CV gap: MUST match forecast horizon to avoid look-ahead bias
# The gap ensures we're tuning for h-step-ahead prediction, not 1-step-ahead
# CV_GAP is set dynamically per horizon (4, 20, or 40 quarters)
# DO NOT use a fixed CV_GAP=1 here - that causes severe bias at long horizons

# Tuning uses first 70% of data (same as main pipeline)
TUNING_END_RATIO = 0.7

# =============================================================================
# Fixed Models (5) - No tuning, baseline comparison
# =============================================================================

FIXED_MODELS = {
    "ridge_fixed": {
        "class": Ridge,
        "params": {"alpha": 1.0, "random_state": RANDOM_SEED},
    },
    "lasso_fixed": {
        "class": Lasso,
        "params": {"alpha": 1.0, "random_state": RANDOM_SEED, "max_iter": 5000},
    },
    "elastic_net_fixed": {
        "class": ElasticNet,
        "params": {"alpha": 1.0, "l1_ratio": 0.5, "random_state": RANDOM_SEED, "max_iter": 5000},
    },
    "random_forest_fixed": {
        "class": RandomForestRegressor,
        "params": {"n_estimators": 100, "max_depth": 10, "random_state": RANDOM_SEED, "n_jobs": 1},
    },
    "gradient_boosting_fixed": {
        "class": GradientBoostingRegressor,
        "params": {"n_estimators": 100, "max_depth": 3, "random_state": RANDOM_SEED},
    },
}

# =============================================================================
# Tuned Models (18) - Same as main forecasting pipeline
# =============================================================================

# These use the full Optuna tuning from the main pipeline
TUNED_MODEL_NAMES = [
    # Naive (3) - these don't use features, just target history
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
    # Time-Varying (3)
    "rolling_enet",
    "tvp",
    "bsts",
    # State Space (3)
    "ucm",
    "llt",
    "markov_switching",
    # Nonparametric / GPR (3)
    "gpr_matern15",
    "gpr_matern25",
    "gpr_rq",
]

# Models that don't use features (operate on target series only)
NAIVE_MODELS = {"random_walk", "historical_mean", "ar1"}

# Models with convergence risks (need fallback handling)
CONVERGENCE_RISK_MODELS = {"tvp", "ucm", "llt", "bsts", "markov_switching"}

# =============================================================================
# Ensemble Methods (7) - Same as main pipeline
# =============================================================================

ENSEMBLE_METHODS = [
    "mean",
    "median",
    "inverse_rmse",
    "top_5",
    "bma",
    "stacking",               # positive=True (constrained weights)
    "stacking_unconstrained",  # positive=False (allows negative weights)
]

# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class ModelResult:
    """Result from a single model."""

    model_name: str
    horizon: int
    rmse: float
    mae: float
    r2: float
    predictions: np.ndarray
    dates: pd.DatetimeIndex
    is_tuned: bool
    params: Dict[str, Any] = field(default_factory=dict)
    tuning_time: float = 0.0
    fit_time: float = 0.0
    n_train: int = 0
    n_test: int = 0
    fallback_used: bool = False
    fitted_model: Any = None  # Final fitted model for extension/interpretability
    feature_names: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        """Convert to dictionary (excluding large arrays)."""
        return {
            "model_name": self.model_name,
            "horizon": self.horizon,
            "rmse": self.rmse,
            "mae": self.mae,
            "r2": self.r2,
            "is_tuned": self.is_tuned,
            "params": self.params,
            "tuning_time": self.tuning_time,
            "fit_time": self.fit_time,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "fallback_used": self.fallback_used,
        }


@dataclass
class HorizonResult:
    """Results for a single forecast horizon."""

    horizon: int
    model_results: Dict[str, ModelResult]
    best_model: str
    best_rmse: float
    predictions_df: pd.DataFrame

    def get_best_predictions(self) -> pd.Series:
        """Get predictions from the best model."""
        result = self.model_results[self.best_model]
        return pd.Series(result.predictions, index=result.dates, name=f"ml_oracle_{self.horizon}q")


@dataclass
class OracleResult:
    """Complete ML Oracle results."""

    horizon_results: Dict[int, HorizonResult]
    summary_df: pd.DataFrame

    def get_forecasts_df(self) -> pd.DataFrame:
        """Get all forecasts in long format."""
        dfs = []
        for horizon, hr in self.horizon_results.items():
            best = hr.model_results[hr.best_model]
            df = pd.DataFrame({
                "date": best.dates,
                "horizon": horizon,
                "forecast": best.predictions,
                "best_model": hr.best_model,
                "best_rmse": hr.best_rmse,
            })
            dfs.append(df)
        return pd.concat(dfs, ignore_index=True)


def compute_common_sample_metrics(
    model_results: Dict[str, ModelResult],
    actuals: np.ndarray,
    dates: pd.DatetimeIndex,
) -> Tuple[Dict[str, Dict], List[str], Dict]:
    """Compute metrics on the intersection of dates where ALL models have predictions.

    This provides apples-to-apples comparison across models with different
    prediction windows (e.g., base models vs ensembles).

    Parameters
    ----------
    model_results : dict
        Dictionary of model name -> ModelResult
    actuals : np.ndarray
        Full array of actual target values
    dates : pd.DatetimeIndex
        Full array of dates corresponding to actuals

    Returns
    -------
    common_metrics : dict
        Dictionary of model name -> {"rmse": float, "mae": float, "r2": float}
    common_dates : list
        List of dates in the intersection
    sample_info : dict
        Summary info: n_obs, date_range, mean, std, tss
    """
    from Code.Forecasting_Pipeline.evaluation.metrics import rmse, mae, r2

    # Find intersection of all dates
    date_sets = []
    for name, result in model_results.items():
        if result.dates is not None and len(result.dates) > 0:
            date_sets.append(set(pd.to_datetime(result.dates)))

    if not date_sets:
        return {}, [], {}

    common_dates_set = date_sets[0]
    for ds in date_sets[1:]:
        common_dates_set = common_dates_set.intersection(ds)

    common_dates = sorted(list(common_dates_set))

    if len(common_dates) == 0:
        return {}, [], {}

    # Create lookup for actuals
    dates_dt = pd.to_datetime(dates)
    date_to_actual = dict(zip(dates_dt, actuals))

    # Get actuals for common dates
    y_common = np.array([date_to_actual.get(d, np.nan) for d in common_dates])
    valid_mask = ~np.isnan(y_common)
    common_dates = [d for d, v in zip(common_dates, valid_mask) if v]
    y_common = y_common[valid_mask]

    if len(y_common) == 0:
        return {}, [], {}

    # Sample info
    y_mean = y_common.mean()
    y_std = y_common.std()
    tss = ((y_common - y_mean) ** 2).sum()

    sample_info = {
        "n_obs": len(y_common),
        "date_range": [str(common_dates[0].date()), str(common_dates[-1].date())],
        "mean": float(y_mean),
        "std": float(y_std),
        "tss": float(tss),
    }

    # Compute metrics for each model on common sample
    common_metrics = {}
    for name, result in model_results.items():
        if result.dates is None or len(result.dates) == 0:
            continue

        # Create lookup for this model's predictions
        result_dates = pd.to_datetime(result.dates)
        date_to_pred = dict(zip(result_dates, result.predictions))

        # Get predictions for common dates
        y_pred = np.array([date_to_pred.get(d, np.nan) for d in common_dates])

        if np.any(np.isnan(y_pred)):
            # Model missing some common dates
            logger.warning(f"{name} missing predictions for some common dates")
            continue

        common_metrics[name] = {
            "rmse": float(rmse(y_common, y_pred)),
            "mae": float(mae(y_common, y_pred)),
            "r2": float(r2(y_common, y_pred)),
        }

    return common_metrics, common_dates, sample_info


# =============================================================================
# Feature Preparation
# =============================================================================


def load_features() -> pd.DataFrame:
    """Load feature matrix.

    Returns
    -------
    pd.DataFrame
        Features with date index
    """
    features_path = DATA_PROCESSED / "features_imputed.csv"

    if not features_path.exists():
        features_path = DATA_PROCESSED / "features.csv"

    if not features_path.exists():
        raise FileNotFoundError(
            f"Features file not found at {features_path}. "
            "Run: python -m Code.Data_Pipeline.build_features"
        )

    df = pd.read_csv(features_path, parse_dates=["date"])
    df = df.set_index("date")

    # Convert to quarter-end dates
    df.index = df.index + pd.offsets.QuarterEnd(0)
    df = df[~df.index.duplicated(keep="first")]

    return df.sort_index()


def prepare_oracle_features(
    df: pd.DataFrame,
    horizon: int,
    target_type: str = "level",
) -> Tuple[np.ndarray, np.ndarray, List[str], pd.DatetimeIndex]:
    """Prepare features for ML Oracle at a specific horizon.

    KEY DIFFERENCE from main pipeline:
    - Contemporaneous inflation IS included (it's available at survey time t)
    - Target is inflation at t+h (level) or change Δπ = π_{t+h} - π_t (delta)

    Parameters
    ----------
    df : pd.DataFrame
        Raw features with date index
    horizon : int
        Forecast horizon in quarters
    target_type : str
        'level' for π_{t+h} or 'delta' for Δπ_{t+h} = π_{t+h} - π_t

    Returns
    -------
    tuple
        (X, y, feature_names, dates) where y is the target
    """
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found")

    y_raw = df[TARGET_COLUMN].values

    if target_type == "delta":
        # Delta target: inflation change from t to t+h
        # At time t, target is π_{t+h} - π_t
        y_shifted = np.full(len(y_raw), np.nan)
        y_shifted[:-horizon] = y_raw[horizon:] - y_raw[:-horizon]  # y[t] = π_{t+h} - π_t
        target_desc = "inflation change (delta)"
    else:
        # Level target: inflation at t+h
        # At time t, target is π_{t+h}
        y_shifted = np.full(len(y_raw), np.nan)
        y_shifted[:-horizon] = y_raw[horizon:]  # y[t] = π_{t+h}
        target_desc = "inflation level"

    # Feature columns: ALL columns except the target column itself
    # NOTE: We INCLUDE contemporaneous inflation measures because they're
    # known at survey time t (lagged relative to the t+h target)
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]

    X = df[feature_cols].values
    dates = df.index

    # Remove rows where target is NaN (last h observations)
    valid_mask = ~np.isnan(y_shifted)

    # Also remove rows with any NaN in features
    feature_nan_mask = ~np.any(np.isnan(X), axis=1)
    valid_mask = valid_mask & feature_nan_mask

    X = X[valid_mask]
    y = y_shifted[valid_mask]
    dates = dates[valid_mask]

    logger.info(
        f"Horizon {horizon}Q ({target_type}): {len(y)} observations, "
        f"{X.shape[1]} features - target is {target_desc}"
    )

    return X, y, feature_cols, dates


def prepare_naive_data(
    df: pd.DataFrame,
    horizon: int,
    target_type: str = "level",
) -> Tuple[np.ndarray, pd.DatetimeIndex]:
    """Prepare data for naive models (target series only).

    Parameters
    ----------
    df : pd.DataFrame
        Features DataFrame (only need TARGET_COLUMN)
    horizon : int
        Forecast horizon
    target_type : str
        'level' for π_{t+h} or 'delta' for Δπ_{t+h} = π_{t+h} - π_t

    Returns
    -------
    tuple
        (y_series, dates) - the target series and valid dates
    """
    y_raw = df[TARGET_COLUMN].values
    y_shifted = np.full(len(y_raw), np.nan)

    if target_type == "delta":
        y_shifted[:-horizon] = y_raw[horizon:] - y_raw[:-horizon]
    else:
        y_shifted[:-horizon] = y_raw[horizon:]

    dates = df.index
    valid_mask = ~np.isnan(y_shifted)

    return y_shifted[valid_mask], dates[valid_mask]


# =============================================================================
# Phase 1: Hyperparameter Tuning (on first 70% only)
# =============================================================================


def tune_model(
    model_name: str,
    X_tune: np.ndarray,
    y_tune: np.ndarray,
    horizon: int,
    n_trials: int = 50,
    verbose: bool = True,
    log_dir: Path = None,
) -> Tuple[Dict[str, Any], float]:
    """Tune a model's hyperparameters on the tuning set.

    Phase 1 of the two-phase approach: tune on first 70% of data.

    CRITICAL: CV gap must equal the forecast horizon to avoid look-ahead bias.
    Using gap=1 when horizon=40 would tune for 1-step-ahead prediction but
    evaluate on 40-step-ahead, causing severe model selection bias.

    Parameters
    ----------
    model_name : str
        Registry name of the model
    X_tune, y_tune : arrays
        Tuning data (first 70%)
    horizon : int
        Forecast horizon (4, 20, or 40 quarters) - used as CV gap
    n_trials : int
        Number of Optuna trials
    verbose : bool
        Print trial-by-trial progress
    log_dir : Path
        Directory for per-model trial logs

    Returns
    -------
    tuple
        (best_params, tuning_time)
    """
    import time
    from Code.Forecasting_Pipeline.cv.expanding import ExpandingWindowCV
    from Code.Forecasting_Pipeline.tuning.optuna_tuner import tune_model as optuna_tune
    from Code.Forecasting_Pipeline.tuning.optuna_tuner import get_param_space
    from Code.Forecasting_Pipeline.models import MODEL_REGISTRY

    # CRITICAL: CV gap must match forecast horizon
    # This ensures we tune for h-step-ahead prediction, not 1-step-ahead
    cv = ExpandingWindowCV(
        min_train_size=MIN_TRAIN_OBS,
        gap=horizon,  # Use horizon as gap, NOT a fixed value like 1
        step_size=1,
    )

    # Fewer trials for slow/risky models
    if model_name in CONVERGENCE_RISK_MODELS:
        n_trials = min(n_trials, 20)

    # Get model class and param space
    if model_name not in MODEL_REGISTRY:
        logger.warning(f"Model {model_name} not in registry. Using defaults.")
        return {}, 0.0

    model_class = MODEL_REGISTRY[model_name]
    param_space = get_param_space(model_name)

    if not param_space:
        # No tunable parameters for this model
        logger.info(f"{model_name} has no param space, skipping tuning")
        return {}, 0.0

    start = time.time()
    try:
        result = optuna_tune(
            model_class=model_class,
            X=X_tune,
            y=y_tune,
            param_space=param_space,
            n_trials=n_trials,
            cv=cv,
            random_state=RANDOM_SEED,
            model_name=model_name,
            verbose=verbose,
            log_dir=log_dir,
            target_name="ml_oracle",
        )
        best_params = result["best_params"]
    except Exception as e:
        logger.warning(f"Tuning failed for {model_name}: {e}. Using defaults.")
        best_params = {}
    tuning_time = time.time() - start

    logger.info(f"Tuned {model_name}: {best_params} ({tuning_time:.1f}s)")
    return best_params, tuning_time


# =============================================================================
# Phase 2: Rolling Predictions (for full sample)
# =============================================================================


def generate_rolling_predictions(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    horizon: int,
    params: Dict[str, Any] = None,
    is_fixed: bool = False,
    feature_names: List[str] = None,
) -> ModelResult:
    """Generate rolling predictions for the full sample.

    Phase 2: At each time t, train on [0:t-horizon], predict t.
    This produces predictions for ALL periods from min_train+horizon onwards.

    CRITICAL: The gap must equal the forecast horizon to avoid look-ahead bias.
    At time t, we can only observe y values up to y[t-horizon] because
    y[i] = inflation[i+horizon], and we can only know inflation up to time t.

    Parameters
    ----------
    model_name : str
        Model name (registry name for tuned, key for fixed)
    X, y : arrays
        Full data
    dates : DatetimeIndex
        All dates
    horizon : int
        Forecast horizon (4, 20, or 40) - also used as the prediction gap
    params : dict
        Hyperparameters (from tuning for tuned models, defaults for fixed)
    is_fixed : bool
        Whether this is a fixed-hyperparameter model
    feature_names : list
        Feature names for models that need them

    Returns
    -------
    ModelResult
        Predictions for all valid periods
    """
    import time

    start = time.time()
    n = len(y)
    predictions = np.full(n, np.nan)
    fallback_used = False
    final_fitted_model = None  # Track final fitted model for extension

    # Rolling prediction: gap = horizon to avoid look-ahead bias
    # At time t, train on [0:t-horizon], predict y[t]
    for t in range(MIN_TRAIN_OBS + horizon, n):
        train_end = t - horizon  # Gap equals forecast horizon
        X_train, y_train = X[:train_end], y[:train_end]
        X_test = X[t : t + 1]

        try:
            if is_fixed:
                # Fixed model: use sklearn directly
                config = FIXED_MODELS[model_name]
                model = config["class"](**config["params"])
                model.fit(X_train, y_train)
                pred = model.predict(X_test)[0]
            else:
                # Tuned model: use pipeline infrastructure
                from Code.Forecasting_Pipeline.models import get_model, fit_with_fallback

                model = get_model(model_name)
                if params:
                    model.set_params(**params)

                if model_name in CONVERGENCE_RISK_MODELS:
                    fitted = fit_with_fallback(model, X_train, y_train, feature_names=feature_names)
                    if hasattr(fitted, "_fallback_used") and fitted._fallback_used:
                        fallback_used = True
                else:
                    model.fit(X_train, y_train, feature_names=feature_names)
                    fitted = model

                # For state-space models, pass y_eval for one-step-ahead filtering
                # y_eval contains values between train_end and t for state updating
                try:
                    y_eval_chunk = y[train_end:t+1]  # Values from train_end to t
                    pred = fitted.predict(X_test, y_eval=y_eval_chunk)[-1]
                except TypeError:
                    # Model doesn't accept y_eval
                    pred = fitted.predict(X_test)[0]

            predictions[t] = pred

            # Save the model from the last iteration for extension/interpretability
            if t == n - 1:
                if is_fixed:
                    final_fitted_model = model
                else:
                    final_fitted_model = fitted

        except Exception as e:
            logger.warning(f"Rolling prediction failed at t={t} for {model_name}: {e}")
            predictions[t] = np.nan

    fit_time = time.time() - start

    # Compute metrics on valid predictions
    valid_mask = ~np.isnan(predictions)
    if valid_mask.sum() == 0:
        logger.error(f"No valid predictions for {model_name}")
        return ModelResult(
            model_name=model_name,
            horizon=horizon,
            rmse=np.inf,
            mae=np.inf,
            r2=-np.inf,
            predictions=np.array([]),
            dates=pd.DatetimeIndex([]),
            is_tuned=not is_fixed,
            params=params or {},
            fit_time=fit_time,
            n_train=MIN_TRAIN_OBS,
            n_test=0,
            fallback_used=fallback_used,
            fitted_model=None,
            feature_names=feature_names or [],
        )

    y_valid = y[valid_mask]
    pred_valid = predictions[valid_mask]
    dates_valid = dates[valid_mask]

    rmse = np.sqrt(mean_squared_error(y_valid, pred_valid))
    mae = mean_absolute_error(y_valid, pred_valid)
    r2 = r2_score(y_valid, pred_valid)

    logger.info(f"{model_name} @ {horizon}Q: RMSE={rmse:.4f}, {len(pred_valid)} predictions ({fit_time:.1f}s)")

    return ModelResult(
        model_name=model_name,
        horizon=horizon,
        rmse=rmse,
        mae=mae,
        r2=r2,
        predictions=pred_valid,
        dates=dates_valid,
        is_tuned=not is_fixed,
        params=params or {},
        fit_time=fit_time,
        n_train=MIN_TRAIN_OBS,
        n_test=len(pred_valid),
        fallback_used=fallback_used,
        fitted_model=final_fitted_model,
        feature_names=feature_names or [],
    )


def generate_naive_rolling_predictions(
    model_name: str,
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    horizon: int,
) -> ModelResult:
    """Generate rolling predictions for naive models (no features).

    Naive models operate on target series only: random_walk, historical_mean, ar1.

    CRITICAL: Gap must equal horizon to avoid look-ahead bias.

    Parameters
    ----------
    model_name : str
        One of: random_walk, historical_mean, ar1
    y : array
        Target series
    dates : DatetimeIndex
        All dates
    horizon : int
        Forecast horizon (also used as gap)

    Returns
    -------
    ModelResult
    """
    import time

    start = time.time()
    n = len(y)
    predictions = np.full(n, np.nan)
    final_params = {}  # Track final AR(1) params for extension

    # Gap = horizon to avoid look-ahead bias
    for t in range(MIN_TRAIN_OBS + horizon, n):
        train_end = t - horizon
        y_train = y[:train_end]

        if model_name == "random_walk":
            pred = y_train[-1]
        elif model_name == "historical_mean":
            pred = np.mean(y_train)
        elif model_name == "ar1":
            if len(y_train) < 3:
                pred = y_train[-1]
            else:
                y_lag = y_train[:-1]
                y_curr = y_train[1:]
                rho = np.cov(y_curr, y_lag)[0, 1] / np.var(y_lag)
                c = np.mean(y_curr) - rho * np.mean(y_lag)
                pred = c + rho * y_train[-1]
                # Save final AR(1) params for extension
                if t == n - 1:
                    final_params = {"c": c, "rho": rho, "last_y": y_train[-1]}
        else:
            pred = np.mean(y_train)

        predictions[t] = pred

    fit_time = time.time() - start

    # Metrics
    valid_mask = ~np.isnan(predictions)
    y_valid = y[valid_mask]
    pred_valid = predictions[valid_mask]
    dates_valid = dates[valid_mask]

    rmse = np.sqrt(mean_squared_error(y_valid, pred_valid))
    mae = mean_absolute_error(y_valid, pred_valid)
    r2 = r2_score(y_valid, pred_valid)

    logger.info(f"{model_name} @ {horizon}Q: RMSE={rmse:.4f}, {len(pred_valid)} predictions ({fit_time:.1f}s)")

    return ModelResult(
        model_name=model_name,
        horizon=horizon,
        rmse=rmse,
        mae=mae,
        r2=r2,
        predictions=pred_valid,
        dates=dates_valid,
        is_tuned=True,  # Naive models still go through rolling procedure
        params=final_params,  # AR(1) params for extension
        fit_time=fit_time,
        n_train=MIN_TRAIN_OBS,
        n_test=len(pred_valid),
        fitted_model=None,  # Naive models don't have sklearn-style fitted objects
        feature_names=[],
    )


# =============================================================================
# Phase 3: Ensemble Predictions
# =============================================================================


def generate_ensemble_predictions(
    base_results: Dict[str, ModelResult],
    y: np.ndarray,
    dates: pd.DatetimeIndex,
    horizon: int,
) -> Dict[str, ModelResult]:
    """Generate ensemble predictions from base model results.

    Phase 3: Combine base model predictions using 7 ensemble methods.
    At each time t, fit ensemble weights on historical data [0:t-gap],
    then combine predictions at time t.

    Parameters
    ----------
    base_results : dict
        Dictionary of base model results (from fixed + tuned models)
    y : array
        True target values
    dates : DatetimeIndex
        All dates
    horizon : int
        Forecast horizon

    Returns
    -------
    dict
        Dictionary of ensemble ModelResults
    """
    import time
    from Code.Forecasting_Pipeline.ensemble import (
        MeanEnsemble,
        MedianEnsemble,
        InverseRMSEEnsemble,
        TopKEnsemble,
        BayesianModelAveraging,
        StackingEnsemble,
    )

    # Get all base model names that have valid predictions
    base_model_names = [
        name for name, result in base_results.items()
        if len(result.predictions) > 0
    ]

    if len(base_model_names) < 3:
        logger.warning("Not enough base models for ensembles")
        return {}

    # Create aligned prediction matrix
    # First, find the common date range across all models
    all_dates = set()
    for result in base_results.values():
        all_dates.update(result.dates.tolist())
    common_dates = sorted(all_dates)

    # Build prediction matrix aligned by date
    n_total = len(y)
    pred_matrix = {}  # model_name -> full-length array with NaN where missing

    for name in base_model_names:
        result = base_results[name]
        full_preds = np.full(n_total, np.nan)

        # Map result predictions back to full array positions
        date_to_idx = {d: i for i, d in enumerate(dates)}
        for i, (d, p) in enumerate(zip(result.dates, result.predictions)):
            if d in date_to_idx:
                full_preds[date_to_idx[d]] = p

        pred_matrix[name] = full_preds

    # Ensemble configurations
    ensemble_configs = {
        "ensemble_mean": MeanEnsemble(),
        "ensemble_median": MedianEnsemble(),
        "ensemble_inverse_rmse": InverseRMSEEnsemble(),
        "ensemble_top_5": TopKEnsemble(k=5),
        "ensemble_bma": BayesianModelAveraging(),
        "ensemble_stacking": StackingEnsemble(cv=3, positive=True),  # Constrained weights
        "ensemble_stacking_unconstrained": StackingEnsemble(cv=3, positive=False),  # Allows negative
    }

    ensemble_results = {}

    for ensemble_name, ensemble in ensemble_configs.items():
        start = time.time()
        predictions = np.full(n_total, np.nan)

        # Rolling ensemble: gap = horizon to avoid look-ahead bias
        # For long horizons (e.g., 40Q), we have limited prediction history.
        # Base models start at MIN_TRAIN_OBS + horizon, so available history is limited.
        #
        # Adaptive minimum history: use 10% of available history (min 5)
        # This ensures we get more ensemble predictions for longer horizons
        # while still having enough training data for the ensemble.
        available_history = n_total - (MIN_TRAIN_OBS + horizon)
        min_ensemble_history = max(5, available_history // 10)

        for t in range(MIN_TRAIN_OBS + horizon, n_total):
            train_end = t - horizon

            # Collect historical predictions and actuals
            hist_preds = {}
            valid_models = []
            for name in base_model_names:
                model_preds = pred_matrix[name][:train_end]
                valid_mask = ~np.isnan(model_preds)
                if valid_mask.sum() >= min_ensemble_history:  # Adaptive history requirement
                    valid_models.append(name)

            if len(valid_models) < 3:
                continue

            # Build aligned historical data (drop rows with any NaN)
            hist_data = np.column_stack([pred_matrix[name][:train_end] for name in valid_models])
            y_hist = y[:train_end]

            # Find rows where all models have predictions
            valid_rows = ~np.any(np.isnan(hist_data), axis=1) & ~np.isnan(y_hist)
            if valid_rows.sum() < min_ensemble_history:
                continue

            hist_data_clean = hist_data[valid_rows]
            y_hist_clean = y_hist[valid_rows]

            # Build prediction dict for this time
            hist_pred_dict = {
                name: hist_data_clean[:, i]
                for i, name in enumerate(valid_models)
            }

            try:
                # Fit ensemble on historical data
                ensemble.fit(hist_pred_dict, y_hist_clean)

                # Collect current predictions from valid models
                current_preds = {}
                all_valid = True
                for name in valid_models:
                    p = pred_matrix[name][t]
                    if np.isnan(p):
                        all_valid = False
                        break
                    current_preds[name] = np.array([p])

                if all_valid:
                    # Combine predictions
                    combined = ensemble.predict(current_preds)
                    predictions[t] = combined[0]

            except Exception as e:
                logger.debug(f"{ensemble_name} failed at t={t}: {e}")
                continue

        fit_time = time.time() - start

        # Compute metrics on valid predictions
        valid_mask = ~np.isnan(predictions)
        if valid_mask.sum() == 0:
            logger.warning(f"No valid predictions for {ensemble_name}")
            continue

        y_valid = y[valid_mask]
        pred_valid = predictions[valid_mask]
        dates_valid = dates[valid_mask]

        rmse_val = np.sqrt(mean_squared_error(y_valid, pred_valid))
        mae_val = mean_absolute_error(y_valid, pred_valid)
        r2_val = r2_score(y_valid, pred_valid)

        logger.info(f"{ensemble_name} @ {horizon}Q: RMSE={rmse_val:.4f}, {len(pred_valid)} predictions ({fit_time:.1f}s)")

        ensemble_results[ensemble_name] = ModelResult(
            model_name=ensemble_name,
            horizon=horizon,
            rmse=rmse_val,
            mae=mae_val,
            r2=r2_val,
            predictions=pred_valid,
            dates=dates_valid,
            is_tuned=True,  # Ensembles are fit rolling
            params={"ensemble_type": ensemble_name.replace("ensemble_", "")},
            fit_time=fit_time,
            n_train=MIN_TRAIN_OBS,
            n_test=len(pred_valid),
        )

    return ensemble_results


# =============================================================================
# Main Oracle Class
# =============================================================================


class MLOracle:
    """Full ML Oracle with 30 models per horizon (23 base + 7 ensembles).

    Three-phase approach matching main forecasting pipeline:
    - Phase 1: Tune 18 models on first 70% using expanding CV
    - Phase 2: Rolling predictions for full sample (all 23 base models)
    - Phase 3: Ensemble predictions combining base model forecasts
    - 5 fixed-hyperparameter baselines (skip Phase 1)

    Parameters
    ----------
    horizons : list
        Forecast horizons in quarters (default: [4, 20, 40])
    n_trials : int
        Optuna trials for tuned models (default: 50)
    n_jobs : int
        Parallel jobs for model fitting (default: -1 for all cores)
    target_type : str
        'level' for π_{t+h} or 'delta' for Δπ_{t+h} = π_{t+h} - π_t
    """

    def __init__(
        self,
        horizons: List[int] = None,
        n_trials: int = 50,
        n_jobs: int = -1,
        target_type: str = "level",
    ):
        self.horizons = horizons or FORECAST_HORIZONS
        self.n_trials = n_trials
        self.n_jobs = n_jobs
        self.target_type = target_type
        self.results_: Optional[OracleResult] = None
        # Store actuals and dates per horizon for common-sample metrics
        self._actuals: Dict[int, np.ndarray] = {}
        self._dates: Dict[int, pd.DatetimeIndex] = {}

    def fit(
        self,
        df: pd.DataFrame = None,
        verbose: bool = True,
    ) -> OracleResult:
        """Run the full ML Oracle.

        Parameters
        ----------
        df : pd.DataFrame, optional
            Features DataFrame (loads from disk if not provided)
        verbose : bool
            Print progress

        Returns
        -------
        OracleResult
            Complete results for all horizons
        """
        if df is None:
            df = load_features()

        if verbose:
            print("=" * 60)
            print("ML ORACLE - FULL IMPLEMENTATION")
            print("=" * 60)
            n_base = 5 + len(TUNED_MODEL_NAMES)
            n_ensembles = len(ENSEMBLE_METHODS)
            print(f"Models: 5 fixed + {len(TUNED_MODEL_NAMES)} tuned + {n_ensembles} ensembles = {n_base + n_ensembles} total")
            print(f"Horizons: {self.horizons}")
            print(f"Target type: {self.target_type}")
            print(f"Optuna trials: {self.n_trials}")
            print()

        horizon_results = {}

        for horizon in self.horizons:
            if verbose:
                print(f"\n{'='*60}")
                print(f"HORIZON: {horizon} quarters ({horizon//4} years)")
                print("=" * 60)

            hr = self._fit_horizon(df, horizon, verbose)
            horizon_results[horizon] = hr

        # Create summary DataFrame
        summary_rows = []
        for horizon, hr in horizon_results.items():
            for name, result in hr.model_results.items():
                summary_rows.append({
                    "horizon": horizon,
                    "model": name,
                    "rmse": result.rmse,
                    "mae": result.mae,
                    "r2": result.r2,
                    "is_tuned": result.is_tuned,
                    "is_best": name == hr.best_model,
                })

        summary_df = pd.DataFrame(summary_rows)

        self.results_ = OracleResult(
            horizon_results=horizon_results,
            summary_df=summary_df,
        )

        if verbose:
            print("\n" + "=" * 60)
            print("ML ORACLE COMPLETE")
            print("=" * 60)
            for horizon, hr in horizon_results.items():
                print(f"  {horizon}Q: Best = {hr.best_model} (RMSE = {hr.best_rmse:.4f})")

        return self.results_

    def _fit_horizon(
        self,
        df: pd.DataFrame,
        horizon: int,
        verbose: bool,
    ) -> HorizonResult:
        """Fit all models for a single horizon using three-phase approach.

        Phase 1: Tune hyperparameters on first 70% of data
        Phase 2: Generate rolling predictions for full sample (23 base models)
        Phase 3: Generate ensemble predictions from base model forecasts
        """
        from joblib import Parallel, delayed

        # Prepare data (with target_type for level vs delta)
        X, y, feature_names, dates = prepare_oracle_features(df, horizon, self.target_type)
        y_naive, dates_naive = prepare_naive_data(df, horizon, self.target_type)

        # Store actuals and dates for common-sample metrics computation
        self._actuals[horizon] = y.copy()
        self._dates[horizon] = dates.copy()

        n = len(y)
        tune_end = int(n * TUNING_END_RATIO)

        if verbose:
            print(f"Data: {n} observations, {X.shape[1]} features")
            print(f"Tuning set: first {tune_end} obs ({TUNING_END_RATIO:.0%})")
            print(f"Rolling predictions: all {n} obs from t={MIN_TRAIN_OBS + horizon} onwards")
            print(f"CV gap = forecast horizon = {horizon}Q (avoids look-ahead bias)")

        # Data splits
        X_tune, y_tune = X[:tune_end], y[:tune_end]

        model_results = {}
        tuned_params = {}  # Store tuned params for Phase 2

        # =====================================================================
        # PHASE 1: Hyperparameter Tuning (tuned models only, on 70%)
        # =====================================================================
        tuned_names = [n for n in TUNED_MODEL_NAMES if n not in NAIVE_MODELS]

        if verbose:
            print(f"\n--- Phase 1: Tuning {len(tuned_names)} models on first {TUNING_END_RATIO:.0%} ---")

        # Set up log directory for trial-by-trial progress
        log_dir = Path("Logs/ml_oracle") / f"{horizon}q"
        log_dir.mkdir(parents=True, exist_ok=True)

        tune_results = Parallel(n_jobs=self.n_jobs, verbose=10 if verbose else 0)(
            delayed(tune_model)(
                name, X_tune, y_tune, horizon,  # horizon used as CV gap
                n_trials=self.n_trials,
                verbose=False,  # Disable console (would be garbled in parallel)
                log_dir=log_dir,  # File-based logging instead
            )
            for name in tuned_names
        )

        for name, (params, tune_time) in zip(tuned_names, tune_results):
            tuned_params[name] = params
            if verbose:
                print(f"  {name}: {params}")

        # =====================================================================
        # PHASE 2: Rolling Predictions (all 23 models, full sample)
        # =====================================================================
        if verbose:
            print(f"\n--- Phase 2: Rolling predictions for full sample ---")

        # --- Fixed models (parallel) ---
        if verbose:
            print(f"\nRolling {len(FIXED_MODELS)} fixed models...")

        fixed_results = Parallel(n_jobs=self.n_jobs, verbose=0)(
            delayed(generate_rolling_predictions)(
                name, X, y, dates, horizon,
                params=FIXED_MODELS[name]["params"],
                is_fixed=True,
                feature_names=feature_names,
            )
            for name in FIXED_MODELS.keys()
        )

        for result in fixed_results:
            model_results[result.model_name] = result
            if verbose:
                print(f"  {result.model_name}: RMSE = {result.rmse:.4f} ({result.n_test} preds)")

        # --- Naive models (parallel) ---
        if verbose:
            print(f"\nRolling {len(NAIVE_MODELS)} naive models...")

        naive_results = Parallel(n_jobs=self.n_jobs, verbose=0)(
            delayed(generate_naive_rolling_predictions)(name, y_naive, dates_naive, horizon)
            for name in NAIVE_MODELS
        )

        for result in naive_results:
            model_results[result.model_name] = result
            if verbose:
                print(f"  {result.model_name}: RMSE = {result.rmse:.4f} ({result.n_test} preds)")

        # --- Tuned models (parallel) ---
        if verbose:
            print(f"\nRolling {len(tuned_names)} tuned models...")

        tuned_results = Parallel(n_jobs=self.n_jobs, verbose=10 if verbose else 0)(
            delayed(generate_rolling_predictions)(
                name, X, y, dates, horizon,
                params=tuned_params.get(name, {}),
                is_fixed=False,
                feature_names=feature_names,
            )
            for name in tuned_names
        )

        for result in tuned_results:
            model_results[result.model_name] = result
            if verbose:
                print(f"  {result.model_name}: RMSE = {result.rmse:.4f} ({result.n_test} preds)")

        # =====================================================================
        # PHASE 3: Ensemble Predictions (combine base model forecasts)
        # =====================================================================
        if verbose:
            print(f"\n--- Phase 3: Generating {len(ENSEMBLE_METHODS)} ensemble predictions ---")

        ensemble_results = generate_ensemble_predictions(model_results, y, dates, horizon)

        for result in ensemble_results.values():
            model_results[result.model_name] = result
            if verbose:
                print(f"  {result.model_name}: RMSE = {result.rmse:.4f} ({result.n_test} preds)")

        # Find best model
        best_model = min(model_results.keys(), key=lambda k: model_results[k].rmse)
        best_rmse = model_results[best_model].rmse

        # Create predictions DataFrame
        pred_rows = []
        for name, result in model_results.items():
            for date, pred in zip(result.dates, result.predictions):
                pred_rows.append({
                    "date": date,
                    "model": name,
                    "prediction": pred,
                })
        predictions_df = pd.DataFrame(pred_rows)

        if verbose:
            print(f"\nBest model: {best_model} (RMSE = {best_rmse:.4f})")

        return HorizonResult(
            horizon=horizon,
            model_results=model_results,
            best_model=best_model,
            best_rmse=best_rmse,
            predictions_df=predictions_df,
        )

    def save_results(self, output_dir: Path = None) -> None:
        """Save results to disk.

        Output structure (per v2 spec):
        - {horizon}q/tuning/best_params.json    - Phase 1 tuned params
        - {horizon}q/predictions/*.csv          - All model predictions
        - {horizon}q/metrics/all_models.json    - All model metrics
        - {horizon}q/gaps/*.csv                 - Gap series (survey - oracle)
        - summary/                              - Cross-horizon comparisons

        For delta targets, outputs go to Output/ML_Oracle_Delta/

        Parameters
        ----------
        output_dir : Path
            Output directory (default: Output/ML_Oracle/ or Output/ML_Oracle_Delta/)
        """
        import json

        if self.results_ is None:
            raise ValueError("No results to save. Run fit() first.")

        if output_dir is None:
            if self.target_type == "delta":
                output_dir = Path("Output/ML_Oracle_Delta")
            else:
                output_dir = Path("Output/ML_Oracle")

        output_dir.mkdir(parents=True, exist_ok=True)

        # Save per-horizon results
        for horizon, hr in self.results_.horizon_results.items():
            horizon_dir = output_dir / f"{horizon}q"
            horizon_dir.mkdir(exist_ok=True)

            # Tuning directory - save tuned params from Phase 1
            tuning_dir = horizon_dir / "tuning"
            tuning_dir.mkdir(exist_ok=True)

            tuned_params = {
                name: result.params
                for name, result in hr.model_results.items()
                if result.is_tuned and name not in NAIVE_MODELS
            }
            with open(tuning_dir / "best_params.json", "w") as f:
                json.dump(tuned_params, f, indent=2)

            # Predictions directory
            pred_dir = horizon_dir / "predictions"
            pred_dir.mkdir(exist_ok=True)

            for name, result in hr.model_results.items():
                pred_df = pd.DataFrame({
                    "date": result.dates,
                    "prediction": result.predictions,
                    "train_size": [result.n_train] * len(result.predictions),
                })
                pred_df.to_csv(pred_dir / f"{name}.csv", index=False)

            # Best model copy
            best_result = hr.model_results[hr.best_model]
            best_df = pd.DataFrame({
                "date": best_result.dates,
                "prediction": best_result.predictions,
            })
            best_df.to_csv(pred_dir / "best_model.csv", index=False)

            # Models directory - save fitted model objects
            models_dir = horizon_dir / "models"
            models_dir.mkdir(exist_ok=True)

            import joblib
            for name, result in hr.model_results.items():
                if result.fitted_model is not None:
                    model_path = models_dir / f"{name}.joblib"
                    try:
                        joblib.dump({
                            "model": result.fitted_model,
                            "params": result.params,
                            "feature_names": result.feature_names,
                            "horizon": horizon,
                            "rmse": result.rmse,
                        }, model_path)
                    except Exception as e:
                        logger.warning(f"Could not save model {name}: {e}")

            # Save best model separately for easy access
            if best_result.fitted_model is not None:
                try:
                    joblib.dump({
                        "model": best_result.fitted_model,
                        "params": best_result.params,
                        "feature_names": best_result.feature_names,
                        "horizon": horizon,
                        "rmse": best_result.rmse,
                        "model_name": hr.best_model,
                    }, models_dir / "best_model.joblib")
                except Exception as e:
                    logger.warning(f"Could not save best model: {e}")

            # Metrics directory
            metrics_dir = horizon_dir / "metrics"
            metrics_dir.mkdir(exist_ok=True)

            # Full-sample metrics (each model on its own available predictions)
            metrics = {name: result.to_dict() for name, result in hr.model_results.items()}
            with open(metrics_dir / "all_models.json", "w") as f:
                json.dump(metrics, f, indent=2)

            # Common-sample metrics (all models on intersection of dates)
            # This provides apples-to-apples comparison
            if horizon in self._actuals and horizon in self._dates:
                common_metrics, common_dates, sample_info = compute_common_sample_metrics(
                    hr.model_results,
                    self._actuals[horizon],
                    self._dates[horizon],
                )
                if common_metrics:
                    # Save common-sample metrics
                    common_sample_data = {
                        "sample_info": sample_info,
                        "metrics": common_metrics,
                    }
                    with open(metrics_dir / "common_sample_metrics.json", "w") as f:
                        json.dump(common_sample_data, f, indent=2)

                    # Also create a sorted ranking table
                    ranking = sorted(
                        [(name, m["rmse"], m["mae"], m["r2"]) for name, m in common_metrics.items()],
                        key=lambda x: x[1]  # Sort by RMSE
                    )
                    ranking_data = {
                        "sample_info": sample_info,
                        "ranking": [
                            {"rank": i+1, "model": name, "rmse": rmse, "mae": mae, "r2": r2}
                            for i, (name, rmse, mae, r2) in enumerate(ranking)
                        ],
                    }
                    with open(metrics_dir / "common_sample_ranking.json", "w") as f:
                        json.dump(ranking_data, f, indent=2)

                    logger.info(f"{horizon}Q: Common-sample metrics computed on {sample_info['n_obs']} obs")

            # Fixed vs tuned comparison
            fixed_vs_tuned = {}
            for base_name in ["ridge", "lasso", "elastic_net", "random_forest"]:
                fixed_name = f"{base_name}_fixed"
                tuned_name = base_name
                if fixed_name in hr.model_results and tuned_name in hr.model_results:
                    fixed_rmse = hr.model_results[fixed_name].rmse
                    tuned_rmse = hr.model_results[tuned_name].rmse
                    improvement = (fixed_rmse - tuned_rmse) / fixed_rmse * 100
                    fixed_vs_tuned[base_name] = {
                        "fixed_rmse": fixed_rmse,
                        "tuned_rmse": tuned_rmse,
                        "improvement_pct": improvement,
                    }
            with open(metrics_dir / "fixed_vs_tuned.json", "w") as f:
                json.dump(fixed_vs_tuned, f, indent=2)

        # Save summary
        summary_dir = output_dir / "summary"
        summary_dir.mkdir(exist_ok=True)

        # Full-sample comparison (original)
        self.results_.summary_df.to_csv(summary_dir / "full_comparison.csv", index=False)

        best_by_horizon = {
            str(h): {"model": hr.best_model, "rmse": hr.best_rmse}
            for h, hr in self.results_.horizon_results.items()
        }
        with open(summary_dir / "best_models_by_horizon.json", "w") as f:
            json.dump(best_by_horizon, f, indent=2)

        # Common-sample comparison (apples-to-apples)
        common_sample_rows = []
        common_sample_summary = {}
        for horizon, hr in self.results_.horizon_results.items():
            if horizon in self._actuals and horizon in self._dates:
                common_metrics, _, sample_info = compute_common_sample_metrics(
                    hr.model_results,
                    self._actuals[horizon],
                    self._dates[horizon],
                )
                if common_metrics:
                    common_sample_summary[str(horizon)] = {
                        "sample_info": sample_info,
                        "best_model": min(common_metrics.items(), key=lambda x: x[1]["rmse"])[0],
                        "best_rmse": min(m["rmse"] for m in common_metrics.values()),
                    }
                    for name, m in common_metrics.items():
                        common_sample_rows.append({
                            "horizon": horizon,
                            "model": name,
                            "rmse": m["rmse"],
                            "mae": m["mae"],
                            "r2": m["r2"],
                        })

        if common_sample_rows:
            common_df = pd.DataFrame(common_sample_rows)
            common_df.to_csv(summary_dir / "common_sample_comparison.csv", index=False)

            with open(summary_dir / "common_sample_best_by_horizon.json", "w") as f:
                json.dump(common_sample_summary, f, indent=2)

            logger.info("Common-sample summary saved")

        # Save forecasts for gap computation (main output file)
        forecasts_df = self.results_.get_forecasts_df()
        DATA_BENCHMARKS.mkdir(parents=True, exist_ok=True)

        if self.target_type == "delta":
            forecasts_path = DATA_BENCHMARKS / "ml_oracle_delta_forecasts.csv"
        else:
            forecasts_path = DATA_BENCHMARKS / "ml_oracle_forecasts.csv"

        forecasts_df.to_csv(forecasts_path, index=False)

        logger.info(f"Results saved to {output_dir}")
        logger.info(f"Forecasts saved to {forecasts_path}")


# =============================================================================
# Convenience Functions
# =============================================================================


def run_ml_oracle(
    horizons: List[int] = None,
    n_trials: int = 50,
    n_jobs: int = -1,
    target_type: str = "level",
    verbose: bool = True,
) -> OracleResult:
    """Run the full ML Oracle.

    Parameters
    ----------
    horizons : list
        Forecast horizons (default: [4, 20, 40])
    n_trials : int
        Optuna trials per model
    n_jobs : int
        Parallel jobs (-1 for all cores)
    target_type : str
        'level' for π_{t+h} or 'delta' for Δπ_{t+h} = π_{t+h} - π_t
    verbose : bool
        Print progress

    Returns
    -------
    OracleResult
    """
    oracle = MLOracle(
        horizons=horizons,
        n_trials=n_trials,
        n_jobs=n_jobs,
        target_type=target_type,
    )
    results = oracle.fit(verbose=verbose)
    oracle.save_results()
    return results


def load_oracle_forecasts() -> pd.DataFrame:
    """Load pre-computed ML Oracle forecasts.

    Returns
    -------
    pd.DataFrame
        Forecasts with columns: date, horizon, forecast, best_model, best_rmse
    """
    path = DATA_BENCHMARKS / "ml_oracle_forecasts.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"ML Oracle forecasts not found at {path}. "
            "Run: python -m Code.Rationality_Benchmarks.run_ml_oracle"
        )
    return pd.read_csv(path, parse_dates=["date"])


def get_oracle_for_survey(survey_name: str) -> pd.Series:
    """Get ML Oracle forecasts matching a survey's horizon.

    Parameters
    ----------
    survey_name : str
        e.g., 'michigan_1yr', 'spf_10yr'

    Returns
    -------
    pd.Series
        Forecasts indexed by date
    """
    if survey_name not in SURVEY_HORIZONS:
        raise ValueError(f"Unknown survey: {survey_name}")

    horizon = SURVEY_HORIZONS[survey_name]
    df = load_oracle_forecasts()
    subset = df[df["horizon"] == horizon].set_index("date")["forecast"]
    subset.name = f"ml_oracle_{survey_name}"
    return subset.sort_index()


def extend_oracle_forecasts(
    features_df: pd.DataFrame = None,
    start_date: str = "1992-03-31",
    end_date: str = "2025-12-31",
    verbose: bool = True,
) -> pd.DataFrame:
    """Extend ML Oracle forecasts to cover all survey dates using AR(1).

    For dates beyond where realized inflation is available (forward) or
    before validated rolling predictions start (backward), we use AR(1)
    to generate "unvalidated" forecasts. This allows gap computation
    for all survey dates.

    Parameters
    ----------
    features_df : pd.DataFrame, optional
        Features with inflation data. If None, loads from disk.
    start_date : str
        Start date for extension (default: 1992Q1 to match survey start).
    end_date : str
        End date for extension.
    verbose : bool
        Print progress.

    Returns
    -------
    pd.DataFrame
        Extended forecasts with 'validated' column.
    """
    # Load existing forecasts
    existing = load_oracle_forecasts()
    existing["validated"] = True

    if verbose:
        print("Extending ML Oracle forecasts...")
        print(f"Target range: {start_date} to {end_date}")
        for h in FORECAST_HORIZONS:
            h_data = existing[existing["horizon"] == h]
            print(f"  {h}Q: {len(h_data)} validated forecasts, ends {h_data['date'].max().date()}")

    # Load features to get inflation series
    if features_df is None:
        features_df = load_features()

    # Get inflation series
    if TARGET_COLUMN not in features_df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found")

    inflation = features_df[TARGET_COLUMN].dropna()

    # Generate target dates (from start_date, not existing.min())
    all_dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="QE"
    )

    extended_rows = []

    for horizon in FORECAST_HORIZONS:
        h_existing = existing[existing["horizon"] == horizon]
        existing_dates = set(h_existing["date"])

        # Find missing dates
        missing_dates = [d for d in all_dates if d not in existing_dates]

        if not missing_dates:
            continue

        # Use AR(1) to extend: forecast = c + rho * y_{t-1}
        # Estimate AR(1) on available inflation data
        y = inflation.values
        y_lag = y[:-1]
        y_curr = y[1:]
        rho = np.cov(y_curr, y_lag)[0, 1] / np.var(y_lag)
        c = np.mean(y_curr) - rho * np.mean(y_lag)

        for date in missing_dates:
            # Find the most recent inflation value
            prior_inflation = inflation[inflation.index <= date]
            if len(prior_inflation) == 0:
                continue

            last_inflation = prior_inflation.iloc[-1]
            forecast = c + rho * last_inflation

            extended_rows.append({
                "date": date,
                "horizon": horizon,
                "forecast": forecast,
                "best_model": "ar1_extended",
                "best_rmse": np.nan,
                "validated": False,
            })

    if extended_rows:
        extended_df = pd.DataFrame(extended_rows)
        result = pd.concat([existing, extended_df], ignore_index=True)
        result = result.sort_values(["horizon", "date"]).reset_index(drop=True)

        if verbose:
            print("\nAfter extension:")
            for h in FORECAST_HORIZONS:
                h_data = result[result["horizon"] == h]
                n_val = h_data["validated"].sum()
                n_total = len(h_data)
                print(f"  {h}Q: {n_total} total ({n_val} validated, {n_total - n_val} unvalidated)")

        return result
    else:
        return existing


def save_extended_oracle_forecasts(output_path: Path = None, verbose: bool = True):
    """Extend and save ML Oracle forecasts.

    Parameters
    ----------
    output_path : Path, optional
        Output path. If None, overwrites ml_oracle_forecasts.csv
    verbose : bool
        Print progress.
    """
    extended = extend_oracle_forecasts(verbose=verbose)

    if output_path is None:
        output_path = DATA_BENCHMARKS / "ml_oracle_forecasts.csv"

    extended.to_csv(output_path, index=False)

    if verbose:
        print(f"\nSaved to {output_path}")


def extend_oracle_delta_forecasts(
    features_df: pd.DataFrame = None,
    start_date: str = "1992-03-31",
    end_date: str = "2025-12-31",
    verbose: bool = True,
) -> pd.DataFrame:
    """Extend ML Oracle delta forecasts using the best model per horizon.

    For dates where we can't compute validated rolling predictions, we use
    the saved best model to generate extended forecasts. Falls back to AR(1)
    if the saved model cannot be loaded or used.

    Parameters
    ----------
    features_df : pd.DataFrame, optional
        Feature matrix with inflation. Loaded if not provided.
    start_date : str
        Earliest date to extend to (default: Q1 1992)
    end_date : str
        Latest date to extend to (default: Q4 2025)
    verbose : bool
        Print progress.

    Returns
    -------
    pd.DataFrame
        Extended delta forecasts with 'validated' column
    """
    import joblib

    # Load existing delta forecasts
    delta_path = DATA_BENCHMARKS / "ml_oracle_delta_forecasts.csv"
    if not delta_path.exists():
        raise FileNotFoundError(
            f"Delta forecasts not found at {delta_path}. "
            "Run: python -m Code.Rationality_Benchmarks.ml_oracle --target-type delta"
        )

    existing = pd.read_csv(delta_path, parse_dates=["date"])
    existing["validated"] = True

    if verbose:
        print("\nExtending ML Oracle delta forecasts...")
        print(f"Target range: {start_date} to {end_date}")
        print("\nBefore extension:")
        for h in FORECAST_HORIZONS:
            h_data = existing[existing["horizon"] == h]
            if len(h_data) > 0:
                print(f"  {h}Q: {len(h_data)} obs ({h_data['date'].min().strftime('%Y-%m-%d')} to {h_data['date'].max().strftime('%Y-%m-%d')})")

    # Load features
    if features_df is None:
        features_df = load_features()

    if TARGET_COLUMN not in features_df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found")

    inflation = features_df[TARGET_COLUMN].dropna()

    # Prepare feature matrix (same as oracle training)
    feature_cols = [c for c in features_df.columns if c != TARGET_COLUMN]
    X_full = features_df[feature_cols].values
    feature_dates = features_df.index

    # AR(1) fallback parameters
    y = inflation.values
    y_lag = y[:-1]
    y_curr = y[1:]
    rho = np.cov(y_curr, y_lag)[0, 1] / np.var(y_lag)
    c = np.mean(y_curr) - rho * np.mean(y_lag)

    # Generate target dates
    all_dates = pd.date_range(start=start_date, end=end_date, freq="QE")

    extended_rows = []

    for horizon in FORECAST_HORIZONS:
        h_existing = existing[existing["horizon"] == horizon]
        existing_dates = set(h_existing["date"])
        best_model_name = h_existing["best_model"].iloc[0] if len(h_existing) > 0 else "ar1"

        # Try to load saved best model
        model_path = Path(f"Output/ML_Oracle_Delta/{horizon}q/models/best_model.joblib")
        saved_model = None
        if model_path.exists():
            try:
                saved_data = joblib.load(model_path)
                saved_model = saved_data.get("model")
                if verbose:
                    print(f"\n  {horizon}Q: Loaded {saved_data.get('model_name', 'unknown')} for extension")
            except Exception as e:
                if verbose:
                    print(f"\n  {horizon}Q: Could not load model ({e}), using AR(1) fallback")

        # Find missing dates
        missing_dates = [d for d in all_dates if d not in existing_dates]

        if not missing_dates:
            continue

        for date in missing_dates:
            # Get inflation at survey time t
            prior_inflation = inflation[inflation.index <= date]
            if len(prior_inflation) == 0:
                continue

            inflation_t = prior_inflation.iloc[-1]
            delta_forecast = None
            extension_model = "ar1_extended"

            # Try using saved model
            if saved_model is not None:
                try:
                    # Get features for this date
                    date_mask = feature_dates <= date
                    if date_mask.sum() > 0:
                        X_t = X_full[date_mask][-1:, :]  # Last available features

                        # Handle different model types
                        try:
                            # Try y_eval for state-space models
                            y_history = inflation[inflation.index <= date].values
                            pred = saved_model.predict(X_t, y_eval=y_history)
                            delta_forecast = pred[-1] if hasattr(pred, '__len__') else pred
                        except TypeError:
                            # Standard sklearn-style predict
                            pred = saved_model.predict(X_t)
                            delta_forecast = pred[0] if hasattr(pred, '__len__') else pred

                        extension_model = f"{best_model_name}_extended"
                except Exception as e:
                    if verbose and date == missing_dates[0]:
                        print(f"    Model prediction failed, using AR(1): {e}")

            # AR(1) fallback
            if delta_forecast is None:
                if horizon <= 20:
                    level_forecast = c * (1 - rho**horizon) / (1 - rho) + (rho**horizon) * inflation_t
                else:
                    level_forecast = c / (1 - rho)
                delta_forecast = level_forecast - inflation_t
                extension_model = "ar1_extended"

            extended_rows.append({
                "date": date,
                "horizon": horizon,
                "forecast": delta_forecast,
                "best_model": extension_model,
                "best_rmse": np.nan,
                "validated": False,
            })

    if extended_rows:
        extended_df = pd.DataFrame(extended_rows)
        result = pd.concat([existing, extended_df], ignore_index=True)
        result = result.sort_values(["horizon", "date"]).reset_index(drop=True)

        if verbose:
            print("\nAfter extension:")
            for h in FORECAST_HORIZONS:
                h_data = result[result["horizon"] == h]
                n_val = h_data["validated"].sum()
                n_total = len(h_data)
                print(f"  {h}Q: {n_total} total ({n_val} validated, {n_total - n_val} extended)")

        return result
    else:
        return existing


def save_extended_oracle_delta_forecasts(output_path: Path = None, verbose: bool = True):
    """Extend and save ML Oracle delta forecasts.

    Parameters
    ----------
    output_path : Path, optional
        Output path. If None, overwrites ml_oracle_delta_forecasts.csv
    verbose : bool
        Print progress.
    """
    extended = extend_oracle_delta_forecasts(verbose=verbose)

    if output_path is None:
        output_path = DATA_BENCHMARKS / "ml_oracle_delta_forecasts.csv"

    extended.to_csv(output_path, index=False)

    if verbose:
        print(f"\nSaved to {output_path}")


# =============================================================================
# Command-Line Interface
# =============================================================================


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run ML Oracle benchmark for inflation forecasting",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run level oracle (default) for all horizons
  python -m Code.Rationality_Benchmarks.ml_oracle

  # Run delta oracle for expected changes
  python -m Code.Rationality_Benchmarks.ml_oracle --target-type delta

  # Run for specific horizons only
  python -m Code.Rationality_Benchmarks.ml_oracle --horizons 4 20

  # Dev mode with fewer trials
  python -m Code.Rationality_Benchmarks.ml_oracle --n-trials 5 --target-type delta

  # Extend existing forecasts to full sample (no retraining)
  python -m Code.Rationality_Benchmarks.ml_oracle --extend
  python -m Code.Rationality_Benchmarks.ml_oracle --extend --target-type delta
        """,
    )

    parser.add_argument(
        "--target-type",
        type=str,
        choices=["level", "delta"],
        default="level",
        help="Target type: 'level' for π_{t+h} or 'delta' for Δπ_{t+h} = π_{t+h} - π_t",
    )

    parser.add_argument(
        "--horizons",
        type=int,
        nargs="+",
        default=None,
        help="Forecast horizons in quarters (default: 4 20 40)",
    )

    parser.add_argument(
        "--n-trials",
        type=int,
        default=50,
        help="Optuna trials per model (default: 50)",
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel jobs, -1 for all cores (default: -1)",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output",
    )

    parser.add_argument(
        "--extend",
        action="store_true",
        help="Extend existing forecasts to full sample using AR(1) (no retraining)",
    )

    args = parser.parse_args()

    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    if args.extend:
        # Extension mode: extend existing forecasts without retraining
        print(f"\nExtending ML Oracle {args.target_type} forecasts...")
        if args.target_type == "delta":
            save_extended_oracle_delta_forecasts(verbose=not args.quiet)
        else:
            save_extended_oracle_forecasts(verbose=not args.quiet)
    else:
        # Training mode: run full oracle
        print(f"\nRunning ML Oracle with target_type='{args.target_type}'")
        print(f"Horizons: {args.horizons or FORECAST_HORIZONS}")
        print()

        run_ml_oracle(
            horizons=args.horizons,
            n_trials=args.n_trials,
            n_jobs=args.n_jobs,
            target_type=args.target_type,
            verbose=not args.quiet,
        )
