"""Master runner for the forecasting pipeline.

Orchestrates execution of all targets, handles waves, checkpointing, and results.

Parallelization:
- Models within each target run in parallel (--parallel N)
- When parallel > 1, tree models use n_jobs=1 to avoid oversubscription
- When parallel = 1 (sequential), tree models use n_jobs=-1 for max speed

Two-Phase Execution (GCP):
- Use --models to run specific models (comma-separated)
- Set N_CPUS env var to control internal parallelization (tree n_jobs, BLAS threads)
- Phase 1: Run non-parallelizable models concurrently (--models <list> --parallel 12)
- Phase 2: Run parallelizable models sequentially with full CPUs (--models <list> --parallel 1)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple
import warnings
import os

# Configure parallelization from environment variables (must be set BEFORE importing numpy/scipy)
# N_CPUS: Total CPUs available for this job
# OPTUNA_N_JOBS: Number of parallel Optuna trials (for Phase 2 models)
# When both are set, each trial gets N_CPUS // OPTUNA_N_JOBS cores
_n_cpus = os.environ.get("N_CPUS")
_optuna_n_jobs = int(os.environ.get("OPTUNA_N_JOBS", 1))
_cpus_per_trial = None  # Will be set below if N_CPUS is defined

# Calculate per-trial CPU allocation for BLAS threads
if _n_cpus:
    _n_cpus_int = int(_n_cpus)
    _cpus_per_trial = max(1, _n_cpus_int // _optuna_n_jobs) if _optuna_n_jobs > 1 else _n_cpus_int
    os.environ.setdefault("OMP_NUM_THREADS", str(_cpus_per_trial))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_cpus_per_trial))
    os.environ.setdefault("MKL_NUM_THREADS", str(_cpus_per_trial))
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", str(_cpus_per_trial))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(_cpus_per_trial))

import numpy as np
import pandas as pd

from ..Utils.logging import setup_logger, set_all_seeds, ProgressTracker
from ..Utils.io import save_json
from ..Utils.scaling import fit_transform_train_test
from ..Forecasting_Pipeline.models.base import MODEL_REGISTRY
from ..Forecasting_Pipeline.cv.expanding import ExpandingWindowCV
from ..Forecasting_Pipeline.tuning import tune_model, get_param_space
from ..Forecasting_Pipeline.evaluation import evaluate, select_top_k
from ..Forecasting_Pipeline.ensemble import get_ensemble

from .checkpoint import (
    TargetCheckpoint,
    ModelResult,
    get_or_create_checkpoint,
    save_checkpoint,
    finalize_checkpoint,
)
from .wave_manager import WaveManager, Target

# Models that support n_jobs parameter
TREE_MODELS = {"random_forest", "xgboost", "lightgbm"}


# 18 models (6 classes)
MODELS_TO_RUN = [
    # Naive (3) - instant
    "random_walk",
    "historical_mean",
    "ar1",
    # Penalized Linear (3) - fast
    "ridge",
    "lasso",
    "elastic_net",
    # Trees (3) - fast
    "random_forest",
    "xgboost",
    "lightgbm",
    # Nonparametric/GPR (3) - moderate
    "gpr_matern15",  # Matern(ν=1.5), rougher patterns
    "gpr_matern25",  # Matern(ν=2.5), smoother patterns
    "gpr_rq",        # Rational Quadratic, multi-scale
    # Time-Varying (3) - moderate
    "rolling_enet",
    "tvp",
    "bsts",
    # State Space (3) - slower
    "ucm",
    "llt",
    "markov_switching",
]

# Ensembles to compute (7)
ENSEMBLES_TO_RUN = [
    "mean",
    "median",
    "inverse_rmse",
    "top_5",
    "bma",
    "stacking",              # positive=True (constrained weights)
    "stacking_unconstrained",  # positive=False (allows negative weights)
]

# CV settings
CV_MIN_TRAIN = 40  # quarters
CV_GAP = 1  # quarter
TUNING_END_RATIO = 0.7  # 70% for tuning, 30% for evaluation

# Target aliases: map user-friendly names to actual column names
TARGET_ALIASES = {
    "realized_inflation": "cpi_headline_yoy",
}

# Columns to exclude from features when target is from features file
# (to prevent data leakage from related columns)
RELATED_COLUMNS = {
    "cpi_headline_yoy": [
        "cpi_headline_yoy",
        "cpi_headline_yoy_L1Q",
        "cpi_headline_yoy_L4Q",
        "cpi_headline_zscore_60m",
        "cpi_headline_ma_12m",
        "cpi_headline_vol_12m",
    ],
}

# Optuna trials by model type (18 models)
OPTUNA_TRIALS = {
    # Naive (3) - no tuning needed
    "random_walk": 0,
    "historical_mean": 0,
    "ar1": 0,
    # Penalized Linear (3) - moderate tuning
    "ridge": 50,
    "lasso": 50,
    "elastic_net": 50,
    # Trees (3) - moderate tuning
    "random_forest": 50,
    "xgboost": 50,
    "lightgbm": 50,
    # Nonparametric/GPR (3) - moderate tuning
    "gpr_matern15": 30,
    "gpr_matern25": 30,
    "gpr_rq": 30,
    # Time-Varying (3) - moderate tuning
    "rolling_enet": 30,
    "tvp": 20,
    "bsts": 20,
    # State Space (3) - UCM/LLT now have proper search spaces
    "ucm": 25,  # ~30 combinations: 2×5×3 (level×trend×cycle)
    "llt": 15,  # 16 combinations: 2×2×4 (damped×init×burn)
    "markov_switching": 10,
}


def load_data(data_dir: Path) -> tuple:
    """Load features and all target files.

    Loads and merges:
    - survey_levels.csv (Section 2: expectations)
    - survey_errors.csv (Section 3: forecast errors)
    - rationality_gaps.csv (Section 4: gaps vs benchmarks)
    - michigan_disagreement.csv (Section 5: Michigan disagreement)
    - spf_disagreement.csv (Section 5: SPF disagreement)
    - intersurvey_heterogeneity.csv (Section 5: cross-survey)
    - Gap disagreement files (Section 5: gap disagreement)

    Note: Features use mid-month dates (15th), targets use end-of-quarter dates (31st).
    Both are merged on quarter to align properly.

    Args:
        data_dir: Path to processed data directory.

    Returns:
        Tuple of (features_df, targets_df) with aligned quarter column.
    """
    features_path = data_dir / "features_imputed.csv"
    if not features_path.exists():
        features_path = data_dir / "features.csv"

    features = pd.read_csv(features_path, parse_dates=["date"])

    # Add quarter column for merging (features use mid-month dates)
    features["quarter"] = features["date"].dt.to_period("Q")

    # Load all target files and merge on quarter
    target_files = [
        "survey_levels.csv",
        "survey_errors.csv",
        "rationality_gaps.csv",
        "michigan_disagreement.csv",
        "spf_disagreement.csv",
        "spf_10yr_disagreement.csv",
        "intersurvey_heterogeneity.csv",
        # Gap disagreement files - Michigan
        "michigan_gap_oracle_1yr_disagreement.csv",
        "michigan_gap_oracle_5yr_disagreement.csv",
        "michigan_gap_pcbma_1yr_disagreement.csv",
        "michigan_gap_pcbma_5yr_disagreement.csv",
        "michigan_gap_bvar_1yr_disagreement.csv",
        "michigan_gap_bvar_5yr_disagreement.csv",
        # Gap disagreement files - SPF 1yr
        "spf_gap_oracle_disagreement.csv",
        "spf_gap_pcbma_disagreement.csv",
        "spf_gap_bvar_disagreement.csv",
        # Gap disagreement files - SPF 10yr
        "spf_gap_oracle_10yr_disagreement.csv",
        "spf_gap_pcbma_10yr_disagreement.csv",
        "spf_gap_bvar_10yr_disagreement.csv",
        # Section 6: Dynamics - revisions, expected changes, slopes
        "new_targets_all.csv",
        # Section 7: Expected change gaps and errors
        "targets/expected_change_targets.csv",
        # Section 6 extension: Term structure of disagreement
        "spf_disagreement_term_structure.csv",
    ]

    targets = None
    for filename in target_files:
        filepath = data_dir / filename
        if filepath.exists():
            # Handle both 'date' and 'quarter' column formats
            df = pd.read_csv(filepath)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df["quarter"] = df["date"].dt.to_period("Q")
                df = df.drop(columns=["date"])
            elif "quarter" in df.columns:
                df["quarter"] = pd.PeriodIndex(df["quarter"], freq="Q")
            else:
                raise ValueError(f"File {filename} has neither 'date' nor 'quarter' column")

            if targets is None:
                targets = df
            else:
                # Drop duplicate columns from new df before merging
                # (keep first occurrence from earlier files)
                existing_cols = set(targets.columns) - {"quarter"}
                new_cols = set(df.columns) - {"quarter"}
                duplicate_cols = existing_cols & new_cols
                if duplicate_cols:
                    df = df.drop(columns=list(duplicate_cols))
                # Merge on quarter, keeping all quarters from either side
                targets = targets.merge(df, on="quarter", how="outer")

    if targets is None:
        raise FileNotFoundError(f"No target files found in {data_dir}")

    # Sort by quarter
    targets = targets.sort_values("quarter").reset_index(drop=True)

    return features, targets


def prepare_data_for_target(
    features: pd.DataFrame,
    targets: pd.DataFrame,
    target_name: str,
) -> tuple:
    """Prepare X, y arrays for a target.

    Checks multiple sources for the target:
    1. First, targets DataFrame (merged from all target files)
    2. If not found, features DataFrame (e.g., realized inflation)

    Merges on quarter since features and targets use different date conventions.
    Supports aliases (e.g., 'realized_inflation' -> 'cpi_headline_yoy').

    Args:
        features: Feature DataFrame (with 'quarter' column).
        targets: Target DataFrame (with 'quarter' column).
        target_name: Name of target column (or alias).

    Returns:
        Tuple of (X, y, dates, feature_names).
    """
    # Resolve alias to actual column name
    actual_name = TARGET_ALIASES.get(target_name, target_name)

    # Training sample start (1992Q1) - exclude earlier observations used only for
    # computing derived targets like revisions
    TRAINING_START = pd.Period("1992Q1", freq="Q")

    # Try targets file first (survey expectations, errors, gaps, disagreement)
    if actual_name in targets.columns:
        merged = features.merge(
            targets[["quarter", actual_name]],
            on="quarter",
            how="inner",
        ).dropna(subset=[actual_name])

        # Filter to training sample (1992Q1 onwards)
        merged = merged[merged["quarter"] >= TRAINING_START]

        dates = merged["date"].values
        y = merged[actual_name].values
        # Exclude date, quarter, and target from features
        feature_cols = [c for c in merged.columns if c not in ["date", "quarter", actual_name]]
        X = merged[feature_cols].values
        feature_names = feature_cols

        return X, y, dates, feature_names

    # Fall back to features file (e.g., realized inflation, macro series)
    if actual_name in features.columns:
        # Get columns to exclude (target + related columns to prevent leakage)
        exclude_cols = set(RELATED_COLUMNS.get(actual_name, [actual_name]))
        exclude_cols.add(actual_name)
        exclude_cols.add("date")
        exclude_cols.add("quarter")

        # Filter to rows with non-null target
        df = features.dropna(subset=[actual_name]).copy()

        dates = df["date"].values
        y = df[actual_name].values

        # Exclude target and related columns from features
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        X = df[feature_cols].values
        feature_names = feature_cols

        return X, y, dates, feature_names

    # Not found anywhere
    raise KeyError(
        f"Target '{target_name}' (resolved to '{actual_name}') not found in "
        f"targets or features. "
        f"Available targets: {[c for c in targets.columns if c != 'quarter'][:10]}..."
    )


def run_single_model(
    model_name: str,
    X_tune: np.ndarray,
    y_tune: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    feature_names: List[str],
    cv: ExpandingWindowCV,
    random_state: int = 42,
    model_n_jobs: int = -1,
    verbose: bool = True,
    log_dir: Optional[Path] = None,
    target_name: Optional[str] = None,
    n_trials_override: Optional[int] = None,
    optuna_n_jobs: int = 1,
) -> ModelResult:
    """Run a single model: tune, fit, predict, evaluate.

    Args:
        model_name: Name of model to run.
        X_tune: Tuning period features.
        y_tune: Tuning period target.
        X_eval: Evaluation period features.
        y_eval: Evaluation period target.
        feature_names: Feature names.
        cv: Cross-validation object.
        random_state: Random seed.
        model_n_jobs: n_jobs for tree models (-1 = all cores, 1 = single core).
        verbose: Whether to print progress.
        log_dir: Directory for Optuna trial logs (for parallel mode).
        target_name: Name of target (for log file naming).
        n_trials_override: Override number of Optuna trials (for dev-test mode).
        optuna_n_jobs: Number of parallel Optuna trials (default: 1 = sequential).

    Returns:
        ModelResult with predictions and metrics.
    """
    import time
    start_time = time.time()

    n_trials = OPTUNA_TRIALS.get(model_name, 0)
    if n_trials_override is not None and n_trials > 0:
        n_trials = n_trials_override

    # Get model class
    model_class = MODEL_REGISTRY[model_name]

    # Build fixed_params for tuning (includes n_jobs for tree models)
    fixed_params = {"random_state": random_state}
    if model_name in TREE_MODELS:
        fixed_params["n_jobs"] = model_n_jobs

    # Tune if needed
    if n_trials > 0:
        param_space = get_param_space(model_name)

        # Adjust GPR noise floor for gap targets to prevent overfitting
        # Gap targets have near-zero variance; low noise_level allows perfect fit on noise
        if "_gap_" in target_name and model_name.startswith("gpr_"):
            if "noise_level" in param_space:
                param_space = param_space.copy()  # Don't mutate global
                param_space["noise_level"] = {"low": 0.01, "high": 1.0, "log": True}

        tune_result = tune_model(
            model_class=model_class,
            X=X_tune,
            y=y_tune,
            param_space=param_space,
            n_trials=n_trials,
            cv=cv,
            fixed_params=fixed_params,
            random_state=random_state,
            verbose=verbose,
            model_name=model_name,
            log_dir=log_dir,
            target_name=target_name,
            optuna_n_jobs=optuna_n_jobs,
        )
        best_params = {**fixed_params, **tune_result["best_params"]}
    else:
        best_params = fixed_params.copy()

    # Fit on full tuning period
    model = model_class(**best_params)
    model.fit(X_tune, y_tune, feature_names=feature_names)

    # Predict on tuning period (no y_eval since in-sample)
    tune_preds = model.predict(X_tune)

    # Predict on evaluation period
    # Pass y_eval to state-space models for proper one-step-ahead filtering
    try:
        eval_preds = model.predict(X_eval, y_eval=y_eval)
    except TypeError:
        # Model doesn't accept y_eval (standard models)
        eval_preds = model.predict(X_eval)

    # Evaluate
    tune_metrics = evaluate(y_tune, tune_preds)
    eval_metrics = evaluate(y_eval, eval_preds)

    # Feature importance
    importance = model.get_feature_importance()

    elapsed = time.time() - start_time

    return ModelResult(
        model_name=model_name,
        params=best_params,
        tuning_predictions=tune_preds,
        eval_predictions=eval_preds,
        tuning_metrics=tune_metrics,
        eval_metrics=eval_metrics,
        tuning_time=elapsed,
        feature_importance=importance,
    )


def _model_worker(args: Tuple) -> Tuple[str, Optional[ModelResult], Optional[str]]:
    """Worker function for parallel model execution.

    Args:
        args: Tuple of (model_name, X_tune, y_tune, X_eval, y_eval,
              feature_names, cv_min_train, cv_gap, random_state, model_n_jobs,
              log_dir, target_name, n_trials_override, optuna_n_jobs)

    Returns:
        Tuple of (model_name, result or None, error message or None)
    """
    (model_name, X_tune, y_tune, X_eval, y_eval,
     feature_names, cv_min_train, cv_gap, random_state, model_n_jobs,
     log_dir, target_name, n_trials_override, optuna_n_jobs) = args

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv = ExpandingWindowCV(min_train_size=cv_min_train, gap=cv_gap)
            result = run_single_model(
                model_name=model_name,
                X_tune=X_tune,
                y_tune=y_tune,
                X_eval=X_eval,
                y_eval=y_eval,
                feature_names=feature_names,
                cv=cv,
                random_state=random_state,
                model_n_jobs=model_n_jobs,
                verbose=False,
                log_dir=log_dir,
                target_name=target_name,
                n_trials_override=n_trials_override,
                optuna_n_jobs=optuna_n_jobs,
            )
        return (model_name, result, None)
    except Exception as e:
        return (model_name, None, str(e))


def run_target(
    target: Target,
    features: pd.DataFrame,
    targets: pd.DataFrame,
    output_dir: Path,
    resume: bool = True,
    random_state: int = 42,
    parallel_models: int = 1,
    verbose: bool = True,
    verbose_tuning: bool = False,
    progress_tracker: Optional[ProgressTracker] = None,
    target_idx: int = 0,
    total_targets: int = 0,
    tuning_log_dir: Optional[Path] = None,
    n_trials_override: Optional[int] = None,
    models_filter: Optional[List[str]] = None,
) -> TargetCheckpoint:
    """Run all models for a single target.

    Args:
        target: Target to run.
        features: Feature DataFrame.
        targets: Target DataFrame.
        output_dir: Output directory.
        resume: Whether to resume from checkpoint.
        random_state: Random seed.
        parallel_models: Number of models to run in parallel (1 = sequential).
        verbose: Whether to print progress.
        verbose_tuning: Whether to log Optuna trials (only works with parallel=1).
        progress_tracker: Optional progress tracker.
        target_idx: Index of this target (for progress).
        total_targets: Total number of targets (for progress).
        tuning_log_dir: Directory for per-model Optuna trial logs.
        n_trials_override: Override Optuna trials (for dev-test mode).
        models_filter: Optional list of model names to run (default: all models).

    Returns:
        Completed checkpoint.
    """
    logger = setup_logger(f"target_{target.name}")

    if verbose:
        logger.info(f"Starting target: {target.name}")
        if parallel_models > 1:
            logger.info(f"  Running {parallel_models} models in parallel")
            if tuning_log_dir:
                logger.info(f"  Tuning logs: {tuning_log_dir}")
            if verbose_tuning:
                logger.warning("  --verbose-tuning ignored in parallel mode (use --parallel 1)")

    # Log to progress tracker
    if progress_tracker:
        progress_tracker.start_target(target.name, target_idx, total_targets)

    # Get or create checkpoint
    target_output = output_dir / target.name
    checkpoint = get_or_create_checkpoint(
        target.name,
        target_output,
        force_new=not resume,
    )

    try:
        # Prepare data
        X, y, dates, feature_names = prepare_data_for_target(
            features, targets, target.name
        )

        # Split into tuning and evaluation
        n_total = len(y)
        n_tune = int(n_total * TUNING_END_RATIO)

        X_tune, y_tune = X[:n_tune], y[:n_tune]
        X_eval, y_eval = X[n_tune:], y[n_tune:]

        # Scale features
        X_tune_scaled, X_eval_scaled, scaler = fit_transform_train_test(X_tune, X_eval)
        checkpoint.scaler = scaler

        # Determine which models to run
        # 1. Start with all models or filtered subset
        if models_filter:
            base_models = [m for m in MODELS_TO_RUN if m in models_filter]
            if verbose and len(base_models) < len(models_filter):
                unknown = set(models_filter) - set(MODELS_TO_RUN)
                if unknown:
                    logger.warning(f"  Unknown models ignored: {unknown}")
        else:
            base_models = MODELS_TO_RUN

        # 2. Skip already completed models (for resume)
        models_to_run = [
            m for m in base_models
            if not checkpoint.is_model_done(m)
        ]

        if verbose and len(models_to_run) < len(base_models):
            skipped = len(base_models) - len(models_to_run)
            logger.info(f"  Skipping {skipped} already completed models")

        # Set n_jobs for tree models and optuna_n_jobs for parallel trials
        # Priority: Environment variables > parallel_models logic > defaults
        #
        # Two-phase execution (GCP/SLURM):
        #   N_CPUS=18 OPTUNA_N_JOBS=6 → 6 parallel trials, 3 CPUs each
        #   N_CPUS=18 (no OPTUNA_N_JOBS) → 1 trial, 18 CPUs
        #
        # Legacy mode (no env vars):
        #   parallel_models > 1 → n_jobs=1, optuna_n_jobs=1
        #   parallel_models = 1 → n_jobs=-1, optuna_n_jobs=1
        n_cpus_env = os.environ.get("N_CPUS")
        optuna_n_jobs = int(os.environ.get("OPTUNA_N_JOBS", 1))

        if n_cpus_env:
            # Explicit CPU count from environment (e.g., GCP/SLURM two-phase)
            n_cpus_int = int(n_cpus_env)
            # Divide CPUs between parallel Optuna trials
            model_n_jobs = max(1, n_cpus_int // optuna_n_jobs) if optuna_n_jobs > 1 else n_cpus_int
        elif parallel_models > 1:
            # Running models in parallel: use n_jobs=1 to avoid oversubscription
            model_n_jobs = 1
            optuna_n_jobs = 1  # No parallel trials when running models in parallel
        else:
            # Running sequentially: use all available CPUs
            model_n_jobs = -1

        if verbose and optuna_n_jobs > 1:
            logger.info(f"  Parallel Optuna trials: {optuna_n_jobs} (model n_jobs: {model_n_jobs})")

        if parallel_models > 1 and len(models_to_run) > 1:
            # PARALLEL EXECUTION
            n_workers = min(parallel_models, len(models_to_run))
            logger.info(f"  Running {len(models_to_run)} models with {n_workers} workers...")

            # Prepare worker arguments (include log_dir and target_name for trial logging)
            worker_args = [
                (model_name, X_tune_scaled, y_tune, X_eval_scaled, y_eval,
                 feature_names, CV_MIN_TRAIN, CV_GAP, random_state, model_n_jobs,
                 tuning_log_dir, target.name, n_trials_override, optuna_n_jobs)
                for model_name in models_to_run
            ]

            # Run in parallel
            completed = 0
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                futures = {
                    executor.submit(_model_worker, args): args[0]
                    for args in worker_args
                }

                for future in as_completed(futures):
                    model_name = futures[future]
                    completed += 1

                    try:
                        name, result, error = future.result()

                        if result is not None:
                            checkpoint.add_model_result(result)
                            if verbose:
                                logger.info(
                                    f"    [{completed}/{len(models_to_run)}] {name}: "
                                    f"RMSE={result.eval_metrics['rmse']:.4f} "
                                    f"({result.tuning_time:.1f}s)"
                                )
                            if progress_tracker:
                                progress_tracker.complete_model(
                                    name,
                                    rmse=result.eval_metrics.get('rmse'),
                                    time_sec=result.tuning_time,
                                )
                        else:
                            checkpoint.mark_model_failed(name, error)
                            logger.error(f"    [{completed}/{len(models_to_run)}] {name} failed: {error}")
                            if progress_tracker:
                                progress_tracker.fail_model(name, error)

                        # Save checkpoint after EACH model (even in parallel mode)
                        # This ensures progress is preserved if the job is killed
                        save_checkpoint(checkpoint, target_output)

                    except Exception as e:
                        checkpoint.mark_model_failed(model_name, str(e))
                        logger.error(f"    [{completed}/{len(models_to_run)}] {model_name} failed: {e}")
                        save_checkpoint(checkpoint, target_output)

        else:
            # SEQUENTIAL EXECUTION
            cv = ExpandingWindowCV(min_train_size=CV_MIN_TRAIN, gap=CV_GAP)

            for model_idx, model_name in enumerate(models_to_run, 1):
                try:
                    if verbose:
                        logger.info(f"  [{model_idx}/{len(models_to_run)}] Running {model_name}...")
                    if progress_tracker:
                        progress_tracker.start_model(model_name, model_idx, len(models_to_run))

                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        result = run_single_model(
                            model_name=model_name,
                            X_tune=X_tune_scaled,
                            y_tune=y_tune,
                            X_eval=X_eval_scaled,
                            y_eval=y_eval,
                            feature_names=feature_names,
                            cv=cv,
                            random_state=random_state,
                            model_n_jobs=model_n_jobs,
                            verbose=verbose_tuning,
                            log_dir=tuning_log_dir,
                            target_name=target.name,
                            n_trials_override=n_trials_override,
                            optuna_n_jobs=optuna_n_jobs,
                        )

                    checkpoint.add_model_result(result)
                    if verbose:
                        logger.info(
                            f"    Eval RMSE: {result.eval_metrics['rmse']:.4f} "
                            f"({result.tuning_time:.1f}s)"
                        )
                    if progress_tracker:
                        progress_tracker.complete_model(
                            model_name,
                            rmse=result.eval_metrics.get('rmse'),
                            time_sec=result.tuning_time,
                        )

                except Exception as e:
                    checkpoint.mark_model_failed(model_name, str(e))
                    logger.error(f"  {model_name} failed: {e}")
                    if progress_tracker:
                        progress_tracker.fail_model(model_name, str(e))

                # Save checkpoint after each model (sequential mode)
                save_checkpoint(checkpoint, target_output)

        # Run ensembles
        if len(checkpoint.completed_models) >= 3:
            # Extract predictions from both periods
            tune_preds = {
                name: r.tuning_predictions
                for name, r in checkpoint.completed_models.items()
                if not name.startswith("ensemble_")
            }
            eval_preds = {
                name: r.eval_predictions
                for name, r in checkpoint.completed_models.items()
                if not name.startswith("ensemble_")
            }

            for ensemble_name in ENSEMBLES_TO_RUN:
                try:
                    ensemble = get_ensemble(ensemble_name)
                    # Fit on tuning period (held-out from individual model training)
                    ensemble.fit(tune_preds, y_tune)
                    # Predict and evaluate on eval period (held-out from ensemble fitting)
                    ens_eval_preds = ensemble.predict(eval_preds)
                    ens_tune_preds = ensemble.predict(tune_preds)
                    ens_eval_metrics = evaluate(y_eval, ens_eval_preds)
                    ens_tune_metrics = evaluate(y_tune, ens_tune_preds)

                    # Store as a pseudo-model result
                    ens_result = ModelResult(
                        model_name=f"ensemble_{ensemble_name}",
                        params={"type": ensemble_name},
                        tuning_predictions=ens_tune_preds,
                        eval_predictions=ens_eval_preds,
                        tuning_metrics=ens_tune_metrics,
                        eval_metrics=ens_eval_metrics,
                        tuning_time=0,
                        feature_importance=None,
                    )
                    checkpoint.add_model_result(ens_result)

                    if verbose:
                        logger.info(f"  Ensemble {ensemble_name}: RMSE={ens_eval_metrics['rmse']:.4f}")

                except Exception as e:
                    logger.error(f"  Ensemble {ensemble_name} failed: {e}")

        finalize_checkpoint(checkpoint, target_output, success=True)

        # Log target completion
        if progress_tracker:
            # Find best model
            best_model, best_rmse = None, float('inf')
            for name, result in checkpoint.completed_models.items():
                if not name.startswith("ensemble_"):
                    rmse = result.eval_metrics.get('rmse', float('inf'))
                    if rmse < best_rmse:
                        best_rmse = rmse
                        best_model = name
            progress_tracker.complete_target(
                target.name,
                n_models=len(checkpoint.completed_models),
                best_model=best_model,
                best_rmse=best_rmse if best_rmse < float('inf') else None,
            )

    except Exception as e:
        logger.error(f"Target {target.name} failed: {e}")
        finalize_checkpoint(checkpoint, target_output, success=False)
        if progress_tracker:
            progress_tracker.log_error(f"Target {target.name} failed: {e}")

    return checkpoint


def save_results(
    checkpoint: TargetCheckpoint,
    output_dir: Path,
) -> None:
    """Save final results for a target.

    Args:
        checkpoint: Completed checkpoint.
        output_dir: Output directory.
    """
    target_dir = output_dir / checkpoint.target_name
    target_dir.mkdir(parents=True, exist_ok=True)

    # Summary
    summary = {
        "target": checkpoint.target_name,
        "status": checkpoint.status,
        "n_models": len(checkpoint.completed_models),
        "n_failed": len(checkpoint.failed_models),
        "models": {},
    }

    for name, result in checkpoint.completed_models.items():
        summary["models"][name] = {
            "eval_rmse": result.eval_metrics.get("rmse"),
            "eval_mae": result.eval_metrics.get("mae"),
            "eval_r2": result.eval_metrics.get("r2"),
        }

    # Backfill cv_rmse from tuning logs if missing (e.g., older checkpoints)
    from .run_target import backfill_cv_rmse_from_logs
    log_dir = Path("Logs/tuning")
    backfill_cv_rmse_from_logs(checkpoint, log_dir)

    # Model diagnostics with overfit ratios
    # Interpretation:
    #   ratio ≈ 1.0: Model generalizes well (eval ≈ tuning)
    #   ratio = 1.5-2.0: Moderate overfitting
    #   ratio > 3.0: Severe overfitting (fitting noise)
    #   ratio > 100: Critical overfitting - DO NOT use for individual analysis
    #   ratio < 1.0: Unusual — better on held-out data (possible leakage or lucky split)
    model_diagnostics = {}
    critical_overfit_models = []
    for name, result in checkpoint.completed_models.items():
        tuning_rmse = result.tuning_metrics.get("rmse")
        eval_rmse = result.eval_metrics.get("rmse")
        cv_rmse = getattr(result, 'cv_rmse', None)

        # Prefer cv_rmse (cross-validated) over tuning_rmse (in-sample) for overfit ratio
        if cv_rmse is not None and eval_rmse is not None and cv_rmse > 0:
            overfit_ratio = eval_rmse / cv_rmse
            ratio_type = "cv"
        elif tuning_rmse is not None and eval_rmse is not None and tuning_rmse > 0:
            overfit_ratio = eval_rmse / tuning_rmse
            ratio_type = "in_sample"
        else:
            overfit_ratio = None
            ratio_type = None

        diag = {
            "tuning_rmse": tuning_rmse,
            "cv_rmse": cv_rmse,
            "eval_rmse": eval_rmse,
            "overfit_ratio": round(overfit_ratio, 3) if overfit_ratio is not None else None,
            "overfit_ratio_type": ratio_type,
        }

        # Flag critical overfitting (ratio > 100)
        if overfit_ratio is not None and overfit_ratio > 100:
            diag["warning"] = "CRITICAL_OVERFIT"
            diag["exclude_from_ranking"] = True
            critical_overfit_models.append(name)

        model_diagnostics[name] = diag

    summary["model_diagnostics"] = model_diagnostics
    if critical_overfit_models:
        summary["critical_overfit_models"] = critical_overfit_models

    # Find top models - two rankings for different purposes
    # 1. Base models only (for interpretability - ensembles can't be interpreted)
    base_results = {
        name: result.eval_metrics
        for name, result in checkpoint.completed_models.items()
        if not name.startswith("ensemble_")
    }
    # 2. All models including ensembles (for true performance comparison)
    all_results = {
        name: result.eval_metrics
        for name, result in checkpoint.completed_models.items()
    }

    if base_results:
        top_5_base = select_top_k(base_results, k=5, metric="rmse")
        summary["top_5"] = top_5_base  # Backwards compatibility
        summary["top_models_base"] = select_top_k(base_results, k=10, metric="rmse")

    if all_results:
        summary["top_models_all"] = select_top_k(all_results, k=10, metric="rmse")

    save_json(summary, target_dir / "summary.json")

    # Save fitted models to separate joblib files for interpretability (SHAP, ALE)
    import joblib
    models_dir = target_dir / "models"
    models_dir.mkdir(exist_ok=True)

    for name, result in checkpoint.completed_models.items():
        if result.fitted_model is not None:
            model_path = models_dir / f"{name}.joblib"
            try:
                joblib.dump({
                    "model": result.fitted_model,
                    "params": result.params,
                    "feature_names": result.feature_names,
                    "eval_rmse": result.eval_metrics.get("rmse"),
                    "target_name": checkpoint.target_name,
                }, model_path)
            except Exception as e:
                # Some models may not be picklable - log but don't fail
                import logging
                logging.getLogger(__name__).warning(f"Could not save model {name}: {e}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Run forecasting pipeline")
    parser.add_argument("--wave", type=int, choices=[1, 2], help="Wave to run")
    parser.add_argument("--target", type=str, help="Single target to run")
    parser.add_argument(
        "--parallel", type=int, default=18,
        help="Number of models to run in parallel within each target (default: 18)"
    )
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--data-dir", type=str, help="Data directory")
    parser.add_argument("--output-dir", type=str, help="Output directory")
    parser.add_argument("--no-progress-log", action="store_true", help="Disable progress log file")
    parser.add_argument(
        "--verbose-tuning", action="store_true",
        help="Show detailed Optuna trial logs (only works with --parallel 1)"
    )
    parser.add_argument(
        "--dev-test", action="store_true",
        help="Development test mode: sequential execution, 1 Optuna trial per model"
    )
    parser.add_argument(
        "--models", type=str, default=None,
        help="Comma-separated list of models to run (default: all 18 models). "
             "Use with --parallel to implement two-phase execution."
    )
    args = parser.parse_args()

    # Dev-test mode overrides
    n_trials_override = None
    if args.dev_test:
        args.parallel = 1  # Force sequential
        n_trials_override = 1  # 1 trial per model
        args.no_progress_log = True  # Skip progress logging for quick test

    # Parse models filter
    models_filter = None
    if args.models:
        models_filter = [m.strip() for m in args.models.split(",")]

    # Setup
    set_all_seeds(args.seed)
    logger = setup_logger("pipeline")

    # Paths
    project_root = Path(__file__).parent.parent.parent
    data_dir = Path(args.data_dir) if args.data_dir else project_root / "Input" / "Data" / "processed"
    output_dir = Path(args.output_dir) if args.output_dir else project_root / "Output" / "Forecasting"

    logger.info("=" * 60)
    logger.info("FORECASTING PIPELINE")
    logger.info("=" * 60)
    if args.dev_test:
        logger.info("MODE: DEV-TEST (sequential, 1 trial per model)")
    logger.info(f"Parallel models: {args.parallel}")
    if models_filter:
        logger.info(f"Models filter: {models_filter}")
    if _n_cpus:
        logger.info(f"N_CPUS: {_n_cpus} (total CPUs available)")
        if _optuna_n_jobs > 1 and _cpus_per_trial:
            logger.info(f"OPTUNA_N_JOBS: {_optuna_n_jobs} ({_cpus_per_trial} CPUs per trial)")

    # Initialize progress tracker
    progress_tracker = None
    tuning_log_dir = None
    if not args.no_progress_log:
        log_dir = project_root / "Logs" / "pipeline"
        run_name = f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        progress_tracker = ProgressTracker(run_name, log_dir=log_dir)
        logger.info(f"Progress log: {progress_tracker.log_path}")
        logger.info(f"Monitor with: tail -f {progress_tracker.log_path}")

        # Create tuning log directory for per-model trial logs
        tuning_log_dir = project_root / "Logs" / "tuning"
        tuning_log_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Tuning logs: {tuning_log_dir}/<target>_<model>.log")

    # Load data
    logger.info("Loading data...")
    features, targets = load_data(data_dir)
    logger.info(f"Features: {features.shape}, Targets: {targets.shape}")

    # Initialize wave manager
    wave_manager = WaveManager()

    # Determine targets to run
    if args.target:
        target_list = [wave_manager.get_target(args.target)]
    elif args.wave:
        target_list = wave_manager.get_wave_targets(args.wave)
    else:
        target_list = wave_manager.wave_1  # Default to wave 1

    logger.info(f"Running {len(target_list)} targets")

    # Start progress tracking
    if progress_tracker:
        progress_tracker.start_pipeline(
            n_targets=len(target_list),
            n_models=len(MODELS_TO_RUN),
            description=f"Wave {args.wave}" if args.wave else args.target or "All targets",
        )

    # Run targets
    failed_targets = []
    for target_idx, target in enumerate(target_list, 1):
        try:
            checkpoint = run_target(
                target=target,
                features=features,
                targets=targets,
                output_dir=output_dir,
                resume=args.resume,
                random_state=args.seed,
                parallel_models=args.parallel,
                verbose=True,
                verbose_tuning=args.verbose_tuning,
                progress_tracker=progress_tracker,
                target_idx=target_idx,
                total_targets=len(target_list),
                tuning_log_dir=tuning_log_dir,
                n_trials_override=n_trials_override,
                models_filter=models_filter,
            )
            save_results(checkpoint, output_dir)
            wave_manager.mark_completed(target.name)
        except Exception as e:
            logger.error(f"Target {target.name} failed: {e}")
            wave_manager.mark_failed(target.name)
            failed_targets.append(target.name)

    # Summary
    progress = wave_manager.get_progress_summary()
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"Completed: {progress['completed']}/{progress['total']}")
    logger.info(f"Failed: {progress['failed']}")
    logger.info("=" * 60)

    # Complete progress tracking
    if progress_tracker:
        progress_tracker.complete_pipeline(
            total_models=progress['completed'] * len(MODELS_TO_RUN),
            failed_targets=failed_targets if failed_targets else None,
        )


if __name__ == "__main__":
    main()
