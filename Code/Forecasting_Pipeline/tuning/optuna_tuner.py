"""Hyperparameter Tuning with Optuna.

Uses expanding window CV for evaluation.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Type
import warnings

import numpy as np
import optuna

from ..models.base import BaseForecaster
from ..cv.expanding import ExpandingWindowCV
from ..evaluation.metrics import rmse

logger = logging.getLogger(__name__)


def create_objective(
    model_class: Type[BaseForecaster],
    X: np.ndarray,
    y: np.ndarray,
    cv: ExpandingWindowCV,
    param_space: Dict[str, Any],
    fixed_params: Optional[Dict[str, Any]] = None,
    metric_fn: Callable = rmse,
    model_name: Optional[str] = None,
    target_name: Optional[str] = None,
) -> Callable:
    """Create Optuna objective function.

    Args:
        model_class: Model class to tune.
        X: Feature matrix.
        y: Target vector.
        cv: Cross-validation splitter.
        param_space: Parameter search space definitions.
        fixed_params: Parameters to keep fixed.
        metric_fn: Metric function (lower is better).
        model_name: Name of the model (for model-specific pruning).
        target_name: Name of the target (for logging).

    Returns:
        Objective function for Optuna.
    """
    if fixed_params is None:
        fixed_params = {}

    # Compute target std for dynamic pruning (used by unstable models like Markov Switching)
    target_std = np.std(y)
    # Dynamic threshold: 5x target std (adapts to each target's scale)
    dynamic_prune_threshold = 5.0 * target_std

    def objective(trial):
        # Sample hyperparameters
        params = {}
        for name, spec in param_space.items():
            if isinstance(spec, dict):
                if "low" in spec and "high" in spec:
                    if spec.get("log", False):
                        params[name] = trial.suggest_float(
                            name, spec["low"], spec["high"], log=True
                        )
                    elif isinstance(spec["low"], int) and isinstance(spec["high"], int):
                        params[name] = trial.suggest_int(name, spec["low"], spec["high"])
                    else:
                        params[name] = trial.suggest_float(name, spec["low"], spec["high"])
                elif "choices" in spec:
                    params[name] = trial.suggest_categorical(name, spec["choices"])
            else:
                params[name] = spec

        # Combine with fixed params
        all_params = {**fixed_params, **params}

        # Cross-validation
        scores = []
        for train_idx, test_idx in cv.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            model = model_class(**all_params)
            try:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                score = metric_fn(y_test, y_pred)
                scores.append(score)
            except Exception:
                # Return large value on error
                return float("inf")

        mean_score = np.mean(scores)

        # Prune trials with extreme RMSE values (numerical instability)
        # This prevents wasted compute on clearly broken hyperparameter regions
        # Common with TVP model when n_features=10 + n_em_iter=20
        if mean_score > 100:
            raise optuna.TrialPruned(f"RMSE {mean_score:.2f} > 100: numerical instability")

        # Dynamic pruning for Markov Switching model
        # Markov Switching is sensitive to initialization and can produce degenerate solutions
        # with extremely high RMSE (e.g., repeated 6.8497 spikes in tuning logs).
        # Prune if RMSE > 5x target std (adapts to each target's scale).
        if model_name == "markov_switching" and mean_score > dynamic_prune_threshold:
            target_info = f" on {target_name}" if target_name else ""
            logger.info(
                f"[markov_switching] Pruning trial{target_info}: "
                f"RMSE={mean_score:.4f} > threshold={dynamic_prune_threshold:.4f} "
                f"(5 × target_std={target_std:.4f})"
            )
            raise optuna.TrialPruned(
                f"RMSE {mean_score:.4f} > {dynamic_prune_threshold:.4f} "
                f"(5 × target_std): degenerate Markov Switching solution"
            )

        return mean_score

    return objective


def _create_trial_callback(
    model_name: str,
    n_trials: int,
    verbose: bool = False,
    log_file: Optional[Path] = None,
):
    """Create a callback to log trial completion.

    Args:
        model_name: Name of the model being tuned.
        n_trials: Total number of trials.
        verbose: Whether to log to console.
        log_file: Optional path to write trial logs (for parallel mode).

    Returns:
        Callback function for Optuna.
    """
    # Open file handle if log_file provided
    file_handle = None
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handle = open(log_file, 'w')
        file_handle.write(f"# Tuning log for {model_name}\n")
        file_handle.write(f"# Started: {datetime.now().isoformat()}\n")
        file_handle.write(f"# Trials: {n_trials}\n\n")
        file_handle.flush()

    def callback(study, trial):
        trial_num = trial.number + 1
        value = trial.value if trial.value is not None else float("inf")
        best_value = study.best_value if study.best_value is not None else float("inf")

        # Format params concisely
        params_str = ", ".join(
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in trial.params.items()
        )

        # Build log message
        if value == float("inf"):
            msg = f"[{model_name}] Trial {trial_num}/{n_trials}: FAILED"
        elif trial.number == study.best_trial.number:
            msg = (f"[{model_name}] Trial {trial_num}/{n_trials}: "
                   f"RMSE={value:.4f} [NEW BEST] ({params_str})")
        else:
            msg = (f"[{model_name}] Trial {trial_num}/{n_trials}: "
                   f"RMSE={value:.4f} (best={best_value:.4f})")

        # Write to file (always, if file provided)
        if file_handle is not None:
            timestamp = datetime.now().strftime("%H:%M:%S")
            file_handle.write(f"[{timestamp}] {msg}\n")
            file_handle.flush()

        # Write to console logger (only if verbose)
        if verbose:
            logger.info(f"  {msg}")

    def cleanup():
        """Close file handle when done."""
        if file_handle is not None:
            file_handle.write(f"\n# Completed: {datetime.now().isoformat()}\n")
            file_handle.close()

    # Attach cleanup to callback for later use
    callback.cleanup = cleanup

    return callback


def tune_model(
    model_class: Type[BaseForecaster],
    X: np.ndarray,
    y: np.ndarray,
    param_space: Dict[str, Any],
    n_trials: int = 50,
    cv: Optional[ExpandingWindowCV] = None,
    fixed_params: Optional[Dict[str, Any]] = None,
    random_state: int = 42,
    verbose: bool = False,
    model_name: Optional[str] = None,
    log_dir: Optional[Path] = None,
    target_name: Optional[str] = None,
    optuna_n_jobs: int = 1,
) -> Dict[str, Any]:
    """Tune model hyperparameters with Optuna.

    Args:
        model_class: Model class to tune.
        X: Feature matrix.
        y: Target vector.
        param_space: Parameter search space.
        n_trials: Number of Optuna trials.
        cv: Cross-validation splitter.
        fixed_params: Parameters to keep fixed.
        random_state: Random seed.
        verbose: Whether to print progress to console.
        model_name: Name of model for logging.
        log_dir: Directory for per-model trial logs.
        target_name: Name of target (for log file naming).
        optuna_n_jobs: Number of parallel Optuna trials (default: 1 = sequential).
            Set > 1 to run multiple trials concurrently for faster tuning.
            Memory scales linearly with this value.

    Returns:
        Dictionary with best params and trial results.
    """
    try:
        import optuna
    except ImportError:
        raise ImportError("Install optuna: pip install optuna")

    if cv is None:
        cv = ExpandingWindowCV(min_train_size=40, gap=1)

    if model_name is None:
        model_name = model_class.__name__

    # Create objective
    objective = create_objective(
        model_class=model_class,
        X=X,
        y=y,
        cv=cv,
        param_space=param_space,
        fixed_params=fixed_params,
        model_name=model_name,
        target_name=target_name,
    )

    # Create sampler with seed
    sampler = optuna.samplers.TPESampler(seed=random_state)

    # Determine log file path
    log_file = None
    if log_dir is not None:
        log_dir = Path(log_dir)
        prefix = f"{target_name}_" if target_name else ""
        log_file = log_dir / f"{prefix}{model_name}.log"

    # Create trial callback for logging
    trial_callback = _create_trial_callback(
        model_name, n_trials, verbose=verbose, log_file=log_file
    )

    # Create study
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Suppress Optuna's internal logging (we use our own callback)
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
        )

        study.optimize(
            objective,
            n_trials=n_trials,
            n_jobs=optuna_n_jobs,  # Parallel trial execution
            show_progress_bar=False,  # We use callback instead
            callbacks=[trial_callback],
        )

    # Cleanup file handle
    if hasattr(trial_callback, 'cleanup'):
        trial_callback.cleanup()

    if verbose:
        logger.info(
            f"  [{model_name}] Tuning complete: best RMSE={study.best_value:.4f}"
        )

    return {
        "best_params": study.best_params,
        "best_value": study.best_value,
        "n_trials": len(study.trials),
        "fixed_params": fixed_params or {},
    }


# Default parameter spaces for each model
PARAM_SPACES = {
    "ridge": {
        "alpha": {"low": 0.001, "high": 1000.0, "log": True},
    },
    "lasso": {
        "alpha": {"low": 0.001, "high": 100.0, "log": True},
    },
    "elastic_net": {
        "alpha": {"low": 0.001, "high": 100.0, "log": True},
        "l1_ratio": {"low": 0.01, "high": 0.99},
    },
    # RandomForest: Aggressive regularization to prevent overfitting on small N (~130)
    # Previous runs showed avg overfit ratio of 4.3x with 41/78 targets severely overfitting
    "random_forest": {
        # Fewer trees (ensemble averaging still works)
        "n_estimators": {"low": 30, "high": 100},
        # Shallow trees
        "max_depth": {"low": 2, "high": 5},
        # Require more samples to split
        "min_samples_split": {"low": 10, "high": 30},
        # Require more samples per leaf
        "min_samples_leaf": {"low": 5, "high": 20},
        # Limit features per tree
        "max_features": {"low": 0.3, "high": 0.7},
    },
    # XGBoost: Aggressive regularization to prevent overfitting on small N (~130)
    # Previous runs showed avg overfit ratio of 1493x with 66/78 targets severely overfitting
    "xgboost": {
        # Fewer trees with higher learning rate (prevents gradual overfitting)
        "n_estimators": {"low": 20, "high": 100},
        "learning_rate": {"low": 0.1, "high": 0.3},
        # Shallow trees can't memorize as easily
        "max_depth": {"low": 2, "high": 4},
        # Force minimum samples per leaf (prevents memorization)
        "min_child_weight": {"low": 10, "high": 30},
        # Aggressive subsampling (each tree sees less data)
        "subsample": {"low": 0.5, "high": 0.7},
        "colsample_bytree": {"low": 0.5, "high": 0.7},
        # L1 and L2 regularization
        "reg_alpha": {"low": 1.0, "high": 10.0, "log": True},
        "reg_lambda": {"low": 1.0, "high": 10.0, "log": True},
    },
    # LightGBM: Aggressive regularization to prevent overfitting on small N (~130)
    # Previous runs showed avg overfit ratio of 36x with 48/78 targets severely overfitting
    "lightgbm": {
        # Fewer trees with higher learning rate
        "n_estimators": {"low": 20, "high": 100},
        "learning_rate": {"low": 0.1, "high": 0.3},
        # Shallow trees
        "max_depth": {"low": 2, "high": 4},
        # Limit leaves (LightGBM grows leaf-wise)
        "num_leaves": {"low": 4, "high": 15},
        # Minimum samples per leaf
        "min_child_samples": {"low": 10, "high": 30},
        # Subsampling
        "subsample": {"low": 0.5, "high": 0.7},
        "colsample_bytree": {"low": 0.5, "high": 0.7},
        # L1 and L2 regularization
        "reg_alpha": {"low": 1.0, "high": 10.0, "log": True},
        "reg_lambda": {"low": 1.0, "high": 10.0, "log": True},
    },
    # GPR variants - use fewer features to reduce overfitting
    # Analysis showed n_features=50 had severe overfitting (avg ratio 4.6, 73% with ratio>3)
    # Reduced from [20,30,50] to [5,10,15,20,25,30] based on empirical results
    # Matern kernels: tune length_scale and noise_level
    "gpr_matern15": {
        "n_features": {"choices": [5, 10, 15, 20, 25, 30]},
        "length_scale": {"low": 0.1, "high": 10.0, "log": True},
        "noise_level": {"low": 1e-3, "high": 1.0, "log": True},
    },
    "gpr_matern25": {
        "n_features": {"choices": [5, 10, 15, 20, 25, 30]},
        "length_scale": {"low": 0.1, "high": 10.0, "log": True},
        "noise_level": {"low": 1e-3, "high": 1.0, "log": True},
    },
    # RQ kernel: also tune alpha (mixture parameter)
    "gpr_rq": {
        "n_features": {"choices": [5, 10, 15, 20, 25, 30]},
        "length_scale": {"low": 0.1, "high": 10.0, "log": True},
        "noise_level": {"low": 1e-3, "high": 1.0, "log": True},
        "alpha": {"low": 0.1, "high": 10.0, "log": True},
    },
    # Rolling/Time-Varying Models
    "rolling_enet": {
        # window_size: Number of recent observations to use
        # Smaller = more adaptive, larger = more stable
        "window_size": {"choices": [20, 30, 40, 60]},
        # alpha: Regularization strength (same as ElasticNet)
        "alpha": {"low": 0.001, "high": 100.0, "log": True},
        # l1_ratio: L1/L2 mixing (0 = Ridge, 1 = Lasso)
        "l1_ratio": {"low": 0.01, "high": 0.99},
    },
    "tvp": {
        # n_features: Number of top correlated features to use
        # Reduced from [3, 5, 10] - n_features=10 causes numerical instability
        "n_features": {"choices": [3, 5]},
        # n_em_iter: EM iterations for covariance estimation
        # Reduced from [5, 10, 20] - n_em_iter=20 causes EM divergence
        "n_em_iter": {"choices": [5, 10]},
    },
    "bsts": {
        # n_features: Max features for regression on residuals
        "n_features": {"choices": [3, 5, 10, 15]},
    },
    "markov_switching": {
        # n_regimes: Number of regimes (2 = expansion/recession, 3 = low/medium/high)
        "n_regimes": {"choices": [2, 3]},
        # n_exog: Number of exogenous regressors
        "n_exog": {"choices": [3, 5, 7]},
    },
    # UCM: Unobserved Components Model
    # Conditional logic handled in model: stochastic_trend/damped_trend ignored if trend=False
    "ucm": {
        # n_exog: Number of exogenous features (same grid as BSTS)
        "n_exog": {"choices": [3, 5, 10, 15]},
        # stochastic_level: Local level (True) vs fixed intercept (False)
        "stochastic_level": {"choices": [True, False]},
        # trend: Whether to include trend component
        "trend": {"choices": [True, False]},
        # stochastic_trend: Stochastic vs deterministic trend (only if trend=True)
        "stochastic_trend": {"choices": [True, False]},
        # damped_trend: Damped vs undamped trend (only if trend=True)
        "damped_trend": {"choices": [True, False]},
        # cycle: Whether to include cycle component
        "cycle": {"choices": [True, False]},
        # stochastic_cycle: Stochastic vs deterministic cycle (only if cycle=True)
        "stochastic_cycle": {"choices": [True, False]},
    },
    # LLT: Local Linear Trend Model
    "llt": {
        # n_exog: Number of exogenous features (same grid as BSTS)
        "n_exog": {"choices": [3, 5, 10, 15]},
        # damped: Damped trend (mean-reverting) vs standard local linear trend
        "damped": {"choices": [True, False]},
        # initialization: State initialization method
        "initialization": {"choices": ["approximate_diffuse", "stationary"]},
        # loglikelihood_burn: Periods to skip in likelihood calculation
        "loglikelihood_burn": {"low": 0, "high": 3},
    },
}


def get_param_space(model_name: str) -> Dict[str, Any]:
    """Get default parameter space for a model.

    Args:
        model_name: Model name.

    Returns:
        Parameter space dictionary.
    """
    return PARAM_SPACES.get(model_name, {})
