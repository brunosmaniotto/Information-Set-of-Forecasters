"""Recursive forecasting engine.

One function, `recursive_predict`, produces the forecasts for a block of
quarters. It is used both for the evaluation sample and, restricted to the
training window, as the cross-validation objective for tuning, so the two can
never use different forecasting schemes.

Information sets
    own        the target's own realized past (and, for forecast errors, the
               survey forecast itself): no macro data
    macro      the macro features only
    macro_own  both

In `macro_own` the machine-learning models forecast the change from the last
known value (so a model that learns nothing reproduces the no-change
forecast), with the own-history regressors added to the features. The
state-space models use the target's past through their filter.
"""

import warnings
from typing import Any, Dict, List, Optional

import numpy as np

from Code.Forecasting_Pipeline.models import MODEL_REGISTRY
from Code.Forecasting_Pipeline.tuning.optuna_tuner import PARAM_SPACES

from .design import TargetData, impute_block

OWN_MODELS = ["zero", "no_change", "hist_mean", "ar_direct", "local_level"]
FEATURE_MODELS = [
    "ridge", "lasso", "elastic_net",
    "random_forest", "xgboost", "lightgbm",
    "gpr_matern15", "gpr_matern25", "gpr_rq",
    "rolling_enet", "tvp",
]
FILTER_MODELS = ["bsts", "ucm", "llt"]
TREE_MODELS = {"random_forest", "xgboost", "lightgbm"}

N_TRIALS = {
    "ridge": 20, "lasso": 20, "elastic_net": 25,
    "random_forest": 15, "xgboost": 20, "lightgbm": 20,
    "gpr_matern15": 12, "gpr_matern25": 12, "gpr_rq": 12,
    "rolling_enet": 15, "tvp": 4,
    "bsts": 4, "ucm": 12, "llt": 8, "markov_switching": 6,
}


def models_for(info_set: str, kind: str) -> List[str]:
    """Models that are meaningful in an information set."""
    if info_set == "own":
        return [m for m in OWN_MODELS if m != "zero" or kind == "error"]
    if info_set == "macro":
        return FEATURE_MODELS + ["markov_switching"]
    if info_set == "macro_own":
        return FEATURE_MODELS + FILTER_MODELS + ["markov_switching"]
    raise ValueError(f"unknown information set: {info_set}")


class LeastSquares:
    """Ordinary least squares with an intercept, for small feature sets."""

    def __init__(self, random_state: Optional[int] = None):
        self.coef_ = None

    def fit(self, X, y, feature_names=None):
        A = np.column_stack([np.ones(len(X)), X])
        self.coef_ = np.linalg.lstsq(A, y, rcond=None)[0]
        return self

    def predict(self, X):
        return np.column_stack([np.ones(len(X)), X]) @ self.coef_


def _make(model_name: str, params: Dict[str, Any], seed: int):
    if model_name == "ols":
        return LeastSquares()
    kwargs = {"random_state": seed, **params}
    if model_name in TREE_MODELS:
        kwargs["n_jobs"] = 1
    return MODEL_REGISTRY[model_name](**kwargs)


def _own_forecast(model_name: str, data: TargetData, train: np.ndarray,
                  block: np.ndarray) -> np.ndarray:
    """Benchmarks that use the target's own past only."""
    y, d = data.y, data.spec.delay
    if model_name == "zero":
        return np.zeros(len(block))
    if model_name == "no_change":
        return data.last_known[block]
    if model_name == "hist_mean":
        # Expanding mean of the values known at each forecast date.
        return np.array([y[: t - d + 1].mean() for t in block])
    if model_name == "ar_direct":
        A = np.column_stack([np.ones(len(train)), data.own[train]])
        coef = np.linalg.lstsq(A, y[train], rcond=None)[0]
        return np.column_stack([np.ones(len(block)), data.own[block]]) @ coef
    if model_name == "local_level":
        from statsmodels.tsa.statespace.structural import UnobservedComponents
        from Code.Forecasting_Pipeline.models.statespace import _steps_ahead_predictions
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = UnobservedComponents(y[train], level="local level").fit(disp=False, maxiter=200)
            rows = np.arange(train[-1] + 1, block[-1] + 1)
            preds = _steps_ahead_predictions(fit, len(train), y[rows], d)
        return preds[-len(block):]
    raise ValueError(model_name)


def recursive_predict(
    data: TargetData,
    info_set: str,
    model_name: str,
    params: Optional[Dict[str, Any]] = None,
    start: Optional[int] = None,
    end: Optional[int] = None,
    refit_every: int = 4,
    seed: int = 42,
) -> np.ndarray:
    """Forecasts for rows start..end-1, re-estimating every `refit_every` quarters.

    A model estimated for the block beginning at row t0 is trained on rows
    whose target was known in quarter t0, that is rows up to t0 - delay. Rows
    of the block are then forecast from their own features and, where the
    information set includes it, the target's realized past up to `delay`
    quarters before each row.
    """
    params = params or {}
    start = data.eval_start if start is None else start
    end = len(data.y) if end is None else end
    d = data.spec.delay
    y = data.y
    preds = np.full(end - start, np.nan)

    for t0 in range(start, end, refit_every):
        t1 = min(t0 + refit_every, end)
        train = np.arange(0, t0 - d + 1)
        block = np.arange(t0, t1)
        if len(train) < 12:
            raise ValueError("fewer than 12 training rows")
        out = slice(t0 - start, t1 - start)

        if info_set == "own":
            preds[out] = _own_forecast(model_name, data, train, block)
            continue

        filtered = info_set == "macro_own" and (
            model_name in FILTER_MODELS or model_name == "markov_switching"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if filtered:
                # Level target; the model's filter reads the realized past.
                rows = np.arange(train[-1] + 1, t1)
                Xtr, Xte, keep = impute_block(data.X[train], data.X[rows])
                names = [data.feature_names[j] for j in keep]
                model = _make(model_name, params, seed)
                model.fit(Xtr, y[train], feature_names=names)
                p = model.predict(Xte, y_eval=y[rows], steps=d)
                preds[out] = p[-len(block):]
            else:
                Xtr, Xte, keep = impute_block(data.X[train], data.X[block])
                names = [data.feature_names[j] for j in keep]
                if info_set == "macro_own":
                    Xtr = np.column_stack([Xtr, data.own[train]])
                    Xte = np.column_stack([Xte, data.own[block]])
                    names = names + data.own_names
                    target = y[train] - data.base[train]
                    offset = data.base[block]
                else:
                    target = y[train]
                    offset = 0.0
                model = _make(model_name, params, seed)
                model.fit(Xtr, target, feature_names=names)
                preds[out] = offset + model.predict(Xte)
    return preds


def tune(
    data: TargetData,
    info_set: str,
    model_name: str,
    n_trials: Optional[int] = None,
    cv_step: int = 4,
    min_train: int = 40,
    seed: int = 42,
) -> Dict[str, Any]:
    """Choose hyperparameters on the training window only.

    The objective is the RMSE of recursive forecasts over the part of the
    training window that follows the first `min_train` usable rows. Nothing
    from the evaluation sample enters: the data are cut at the last row whose
    target was known when the evaluation sample starts.
    """
    import optuna

    space = PARAM_SPACES.get(model_name, {})
    if info_set == "own" or not space:
        return {}
    d = data.spec.delay
    n_tune = data.eval_start - d + 1          # rows with a known target at eval start
    first = min(min_train, max(n_tune // 2, 12)) + d - 1
    if n_tune - first < 4:
        return {}
    n_trials = N_TRIALS.get(model_name, 10) if n_trials is None else n_trials

    def objective(trial):
        params = {}
        for name, spec in space.items():
            if "choices" in spec:
                params[name] = trial.suggest_categorical(name, spec["choices"])
            elif isinstance(spec["low"], int) and isinstance(spec["high"], int):
                params[name] = trial.suggest_int(name, spec["low"], spec["high"])
            else:
                params[name] = trial.suggest_float(
                    name, spec["low"], spec["high"], log=spec.get("log", False))
        try:
            p = recursive_predict(data, info_set, model_name, params,
                                  start=first, end=n_tune, refit_every=cv_step, seed=seed)
        except Exception:
            return float("inf")
        err = p - data.y[first:n_tune]
        if not np.all(np.isfinite(err)):
            return float("inf")
        return float(np.sqrt(np.mean(err ** 2)))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    if not np.isfinite(study.best_value):
        return {}
    return dict(study.best_params)
