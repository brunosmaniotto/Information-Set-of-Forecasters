"""Integration tests for the forecasting pipeline.

These tests verify the full pipeline works end-to-end:
1. Data loading and preparation
2. Model tuning with Optuna
3. Model evaluation
4. Checkpoint saving/loading
5. Ensemble creation

Run before deployment to catch integration issues.
"""

import numpy as np
import pandas as pd
import pytest
import tempfile
import warnings
from pathlib import Path

from Code.Forecasting_Pipeline.models.base import MODEL_REGISTRY, get_model
from Code.Forecasting_Pipeline.cv.expanding import ExpandingWindowCV
from Code.Forecasting_Pipeline.tuning import tune_model, get_param_space
from Code.Forecasting_Pipeline.evaluation import evaluate, select_top_k
from Code.Forecasting_Pipeline.ensemble import get_ensemble, ENSEMBLE_REGISTRY


@pytest.fixture
def synthetic_features():
    """Create synthetic feature DataFrame."""
    np.random.seed(42)
    n = 120
    dates = pd.date_range('1990-01-01', periods=n, freq='QS')

    df = pd.DataFrame({'date': dates})
    for i in range(20):
        df[f'feature_{i}'] = np.random.randn(n)

    # Add target that depends on features
    df['target'] = (
        2 * df['feature_0'] +
        0.5 * df['feature_1'] +
        np.random.randn(n) * 0.3
    )
    return df


@pytest.fixture
def cv():
    """Standard CV object."""
    return ExpandingWindowCV(min_train_size=40, gap=1, step_size=5)


class TestTuningIntegration:
    """Integration tests for tuning pipeline."""

    def test_tune_ridge(self, synthetic_features, cv):
        """Ridge tuning works end-to-end."""
        df = synthetic_features
        X = df[[f'feature_{i}' for i in range(20)]].values
        y = df['target'].values

        result = tune_model(
            model_class=MODEL_REGISTRY['ridge'],
            X=X,
            y=y,
            param_space=get_param_space('ridge'),
            n_trials=5,
            cv=cv,
            random_state=42,
            verbose=False,
        )

        assert 'best_params' in result
        assert 'alpha' in result['best_params']
        assert 'best_value' in result
        assert result['best_value'] > 0
        assert result['n_trials'] == 5

    def test_tune_elastic_net(self, synthetic_features, cv):
        """Elastic Net tuning works end-to-end."""
        df = synthetic_features
        X = df[[f'feature_{i}' for i in range(20)]].values
        y = df['target'].values

        result = tune_model(
            model_class=MODEL_REGISTRY['elastic_net'],
            X=X,
            y=y,
            param_space=get_param_space('elastic_net'),
            n_trials=5,
            cv=cv,
            random_state=42,
            verbose=False,
        )

        assert 'alpha' in result['best_params']
        assert 'l1_ratio' in result['best_params']

    def test_tune_random_forest(self, synthetic_features, cv):
        """Random Forest tuning works end-to-end."""
        df = synthetic_features
        X = df[[f'feature_{i}' for i in range(20)]].values
        y = df['target'].values

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = tune_model(
                model_class=MODEL_REGISTRY['random_forest'],
                X=X,
                y=y,
                param_space=get_param_space('random_forest'),
                n_trials=3,  # Fewer trials for speed
                cv=cv,
                random_state=42,
                verbose=False,
            )

        assert 'n_estimators' in result['best_params']
        assert result['best_value'] > 0

    @pytest.mark.slow
    def test_tune_with_log_file(self, synthetic_features, cv):
        """Tuning writes to log file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_dir = Path(tmpdir)

            df = synthetic_features
            X = df[[f'feature_{i}' for i in range(20)]].values
            y = df['target'].values

            result = tune_model(
                model_class=MODEL_REGISTRY['ridge'],
                X=X,
                y=y,
                param_space=get_param_space('ridge'),
                n_trials=5,
                cv=cv,
                random_state=42,
                verbose=False,
                log_dir=log_dir,
                target_name='test_target',
            )

            # Check log file was created
            log_file = log_dir / 'test_target_Ridge.log'
            assert log_file.exists(), f"Log file not created: {log_file}"

            # Check log has content
            content = log_file.read_text()
            assert 'Trial' in content
            assert 'RMSE' in content


class TestEvaluationIntegration:
    """Integration tests for evaluation pipeline."""

    def test_evaluate_predictions(self, synthetic_features):
        """Evaluation metrics work correctly."""
        df = synthetic_features
        y_true = df['target'].values[-20:]
        y_pred = y_true + np.random.randn(20) * 0.1  # Small noise

        metrics = evaluate(y_true, y_pred)

        assert 'rmse' in metrics
        assert 'mae' in metrics
        assert 'r2' in metrics
        assert metrics['rmse'] > 0
        assert metrics['r2'] > 0.5  # Should be high given small noise

    def test_select_top_k(self, synthetic_features):
        """Top-k model selection works."""
        results = {
            'model_a': {'rmse': 0.5, 'mae': 0.4},
            'model_b': {'rmse': 0.3, 'mae': 0.2},
            'model_c': {'rmse': 0.7, 'mae': 0.6},
            'model_d': {'rmse': 0.4, 'mae': 0.35},
        }

        top_2 = select_top_k(results, k=2, metric='rmse')

        assert len(top_2) == 2
        assert 'model_b' in top_2  # Best RMSE
        assert 'model_d' in top_2  # Second best


class TestEnsembleIntegration:
    """Integration tests for ensemble methods."""

    @pytest.fixture
    def model_predictions(self, synthetic_features):
        """Generate predictions from multiple models."""
        df = synthetic_features
        X = df[[f'feature_{i}' for i in range(20)]].values
        y = df['target'].values

        # Split data
        n_train = 80
        X_train, X_test = X[:n_train], X[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]

        predictions = {}
        for name in ['ridge', 'lasso', 'random_forest']:
            model = get_model(name, random_state=42)
            if name == 'random_forest':
                model = get_model(name, n_estimators=10, random_state=42)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X_train, y_train)
                predictions[name] = model.predict(X_test)

        return predictions, y_test

    def test_mean_ensemble(self, model_predictions):
        """Mean ensemble works."""
        predictions, y_true = model_predictions

        ensemble = get_ensemble('mean')
        ensemble.fit(predictions, y_true)
        ens_preds = ensemble.predict(predictions)

        assert len(ens_preds) == len(y_true)
        assert np.all(np.isfinite(ens_preds))

    def test_inverse_rmse_ensemble(self, model_predictions):
        """Inverse RMSE ensemble works."""
        predictions, y_true = model_predictions

        ensemble = get_ensemble('inverse_rmse')
        ensemble.fit(predictions, y_true)
        ens_preds = ensemble.predict(predictions)

        assert len(ens_preds) == len(y_true)
        # Weights should sum to 1
        assert abs(sum(ensemble.weights.values()) - 1.0) < 0.01

    def test_stacking_ensemble(self, model_predictions):
        """Stacking ensemble works."""
        predictions, y_true = model_predictions

        ensemble = get_ensemble('stacking')
        ensemble.fit(predictions, y_true)
        ens_preds = ensemble.predict(predictions)

        assert len(ens_preds) == len(y_true)
        assert np.all(np.isfinite(ens_preds))

    def test_all_ensembles_registered(self):
        """All 7 ensembles are registered."""
        expected = ['mean', 'median', 'inverse_rmse', 'top_5', 'bma', 'stacking', 'stacking_unconstrained']
        for name in expected:
            assert name in ENSEMBLE_REGISTRY, f"Ensemble '{name}' not registered"


class TestCVIntegration:
    """Integration tests for cross-validation."""

    def test_expanding_cv_splits(self, synthetic_features):
        """Expanding CV produces correct splits."""
        df = synthetic_features
        X = df[[f'feature_{i}' for i in range(20)]].values

        cv = ExpandingWindowCV(min_train_size=40, gap=1, step_size=5)
        splits = list(cv.split(X))

        assert len(splits) > 0

        # Check first split
        train_idx, test_idx = splits[0]
        assert len(train_idx) >= 40  # min_train_size
        assert min(test_idx) > max(train_idx) + 1  # gap of 1

    def test_expanding_cv_no_leakage(self, synthetic_features):
        """CV splits have no data leakage."""
        df = synthetic_features
        X = df[[f'feature_{i}' for i in range(20)]].values

        cv = ExpandingWindowCV(min_train_size=40, gap=1)

        for train_idx, test_idx in cv.split(X):
            # No overlap
            assert len(set(train_idx) & set(test_idx)) == 0
            # Test comes after train + gap
            assert min(test_idx) > max(train_idx)


class TestFullPipelineIntegration:
    """Full pipeline integration tests."""

    @pytest.mark.slow
    def test_train_evaluate_workflow(self, synthetic_features):
        """Full train-evaluate workflow."""
        df = synthetic_features
        feature_cols = [f'feature_{i}' for i in range(20)]
        X = df[feature_cols].values
        y = df['target'].values

        # Split into tuning and evaluation
        n_tune = int(len(y) * 0.7)
        X_tune, X_eval = X[:n_tune], X[n_tune:]
        y_tune, y_eval = y[:n_tune], y[n_tune:]

        # Create CV
        cv = ExpandingWindowCV(min_train_size=30, gap=1)

        # Tune model
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tune_result = tune_model(
                model_class=MODEL_REGISTRY['ridge'],
                X=X_tune,
                y=y_tune,
                param_space={'alpha': {'low': 0.01, 'high': 10.0, 'log': True}},
                n_trials=5,
                cv=cv,
                random_state=42,
                verbose=False,
            )

        # Fit with best params
        best_params = tune_result['best_params']
        model = get_model('ridge', **best_params)
        model.fit(X_tune, y_tune, feature_names=feature_cols)

        # Evaluate
        eval_preds = model.predict(X_eval)
        metrics = evaluate(y_eval, eval_preds)

        assert metrics['rmse'] > 0
        assert metrics['rmse'] < np.std(y_eval) * 2  # Should beat naive

    @pytest.mark.slow
    def test_multi_model_comparison(self, synthetic_features):
        """Multiple models can be compared."""
        df = synthetic_features
        feature_cols = [f'feature_{i}' for i in range(20)]
        X = df[feature_cols].values
        y = df['target'].values

        n_train = 80
        X_train, X_test = X[:n_train], X[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]

        results = {}
        for name in ['ridge', 'lasso', 'historical_mean']:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = get_model(name, random_state=42)
                model.fit(X_train, y_train, feature_names=feature_cols)
                preds = model.predict(X_test)
                metrics = evaluate(y_test, preds)
                results[name] = metrics

        # All should have metrics
        assert all('rmse' in r for r in results.values())

        # Ridge/Lasso should beat historical mean on this data
        assert results['ridge']['rmse'] < results['historical_mean']['rmse']


class TestCheckpointIntegration:
    """Integration tests for checkpoint system."""

    def test_checkpoint_save_load(self, synthetic_features):
        """Checkpoints save and load correctly."""
        from Code.Orchestration.checkpoint import (
            TargetCheckpoint,
            ModelResult,
            save_checkpoint,
            load_checkpoint,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)

            # Create checkpoint
            checkpoint = TargetCheckpoint(
                target_name='test_target',
                status='running',
            )

            # Add model result
            result = ModelResult(
                model_name='ridge',
                params={'alpha': 1.0},
                tuning_predictions=np.array([1.0, 2.0]),
                eval_predictions=np.array([1.5, 2.5]),
                tuning_metrics={'rmse': 0.5},
                eval_metrics={'rmse': 0.6},
                tuning_time=10.0,
                feature_importance={'f1': 0.5, 'f2': 0.3},
            )
            checkpoint.add_model_result(result)

            # Save
            save_checkpoint(checkpoint, output_dir)

            # Load (requires target_name and output_dir)
            loaded = load_checkpoint('test_target', output_dir)

            assert loaded is not None
            assert loaded.target_name == 'test_target'
            assert 'ridge' in loaded.completed_models
            assert loaded.completed_models['ridge'].eval_metrics['rmse'] == 0.6
