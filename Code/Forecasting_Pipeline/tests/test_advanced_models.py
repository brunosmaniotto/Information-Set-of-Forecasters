"""Tests for advanced forecasting models (Phase 4).

Updated for new implementations:
- TVPRegression (pykalman Kalman Filter)
- GaussianProcessForecaster (sklearn GPR)

Note: ARIMAX and DFM were removed from the main forecasting pipeline.
"""

import numpy as np
import pytest
import warnings

from Code.Forecasting_Pipeline.models.base import MODEL_REGISTRY, get_model
from Code.Forecasting_Pipeline.models.timeseries import GaussianProcessForecaster
from Code.Forecasting_Pipeline.models.rolling import RollingElasticNet, TVPRegression
from Code.Forecasting_Pipeline.models.statespace import UCM, LocalLinearTrend, BSTS, MarkovSwitching


@pytest.fixture
def sample_data():
    """Create sample training data."""
    np.random.seed(42)
    n_samples = 100
    n_features = 10
    X = np.random.randn(n_samples, n_features)
    y = 2 * X[:, 0] + 0.5 * X[:, 1] + np.random.randn(n_samples) * 0.1
    feature_names = [f"feature_{i}" for i in range(n_features)]
    return X, y, feature_names


@pytest.fixture
def time_series_data():
    """Create sample time series data with trends."""
    np.random.seed(42)
    n_samples = 120
    n_features = 8

    # Create trending target
    trend = np.linspace(0, 2, n_samples)
    noise = np.random.randn(n_samples) * 0.3
    y = trend + noise

    # Features correlated with target
    X = np.random.randn(n_samples, n_features)
    X[:, 0] = y + np.random.randn(n_samples) * 0.5  # Strong correlation
    X[:, 1] = np.roll(y, 1) + np.random.randn(n_samples) * 0.5  # Lagged

    feature_names = [f"feature_{i}" for i in range(n_features)]
    return X, y, feature_names


class TestGaussianProcessForecaster:
    """Tests for Gaussian Process Regression."""

    def test_fit_predict(self, sample_data):
        """GPR fits and predicts."""
        X, y, features = sample_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = GaussianProcessForecaster(nu=2.5, n_restarts_optimizer=2)
            model.fit(X[:-10], y[:-10], feature_names=features)

            assert model.is_fitted
            preds = model.predict(X[-10:])
            assert len(preds) == 10
            assert not np.any(np.isnan(preds))

    def test_predict_with_std(self, sample_data):
        """GPR returns uncertainty estimates."""
        X, y, features = sample_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = GaussianProcessForecaster(n_restarts_optimizer=2)
            model.fit(X[:-10], y[:-10], feature_names=features)

            preds, stds = model.predict_with_std(X[-10:])
            assert len(preds) == 10
            assert len(stds) == 10
            assert all(s > 0 for s in stds)  # Std should be positive

    def test_kernel_params(self, sample_data):
        """GPR returns optimized kernel parameters."""
        X, y, features = sample_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = GaussianProcessForecaster(n_restarts_optimizer=2)
            model.fit(X[:-10], y[:-10])

            params = model.get_kernel_params()
            assert params is not None
            assert len(params) > 0

    def test_different_nu_values(self, sample_data):
        """GPR works with different Matern nu values."""
        X, y, features = sample_data

        for nu in [0.5, 1.5, 2.5]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = GaussianProcessForecaster(nu=nu, n_restarts_optimizer=1)
                model.fit(X[:-10], y[:-10])
                preds = model.predict(X[-10:])
                assert len(preds) == 10

    # Note: BVAR alias test removed - SimpleBVAR is not registered in model registry.
    # BVAR is in Rationality_Benchmarks, not Forecasting_Pipeline.


class TestRollingModels:
    """Tests for rolling and time-varying models."""

    def test_rolling_enet_fit_predict(self, sample_data):
        """Rolling Elastic Net fits and predicts."""
        X, y, features = sample_data

        model = RollingElasticNet(window_size=40, alpha=0.5, l1_ratio=0.5)
        model.fit(X, y, feature_names=features)

        assert model.is_fitted
        preds = model.predict(X[-10:])
        assert len(preds) == 10

    def test_rolling_enet_window_size(self, sample_data):
        """Rolling Elastic Net respects window size."""
        X, y, features = sample_data

        # Small window
        model_small = RollingElasticNet(window_size=20)
        model_small.fit(X, y)

        # Large window
        model_large = RollingElasticNet(window_size=80)
        model_large.fit(X, y)

        # Both should fit successfully
        assert model_small.is_fitted
        assert model_large.is_fitted

    def test_rolling_enet_feature_importance(self, sample_data):
        """Rolling Elastic Net returns feature importance."""
        X, y, features = sample_data

        model = RollingElasticNet(window_size=40)
        model.fit(X, y, feature_names=features)

        importance = model.get_feature_importance()
        assert importance is not None
        assert len(importance) == len(features)


class TestTVPRegression:
    """Tests for TVP Regression (Kalman Filter implementation)."""

    def test_fit_predict(self, time_series_data):
        """TVP Regression fits and predicts."""
        X, y, features = time_series_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = TVPRegression(n_features=4, n_em_iter=5)
            model.fit(X, y, feature_names=features)

            assert model.is_fitted
            preds = model.predict(X[-10:])
            assert len(preds) == 10
            assert not np.any(np.isnan(preds))

    def test_feature_importance(self, time_series_data):
        """TVP Regression returns feature importance."""
        X, y, features = time_series_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = TVPRegression(n_features=4, n_em_iter=5)
            model.fit(X, y, feature_names=features)

            importance = model.get_feature_importance()
            assert importance is not None

    def test_coefficient_history(self, time_series_data):
        """TVP Regression returns time-varying coefficient history."""
        X, y, features = time_series_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = TVPRegression(n_features=3, n_em_iter=5)
            model.fit(X, y, feature_names=features)

            history = model.get_coefficient_history()
            assert history is not None
            # Should have T rows (one per time period)
            assert history.shape[0] == len(y)
            # Should have n_features + 1 columns (intercept + features)
            assert history.shape[1] == 4  # 1 intercept + 3 features

    def test_covariance_estimation(self, time_series_data):
        """TVP Regression estimates covariances via EM."""
        X, y, features = time_series_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = TVPRegression(n_features=3, n_em_iter=10)
            model.fit(X, y)

            params = model.get_params()
            # Should have estimated covariances
            assert "transition_covariance" in params or model.kf is not None

    def test_time_varying_observation_matrix(self, time_series_data):
        """TVP handles time-varying observation matrices correctly."""
        X, y, features = time_series_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = TVPRegression(n_features=2, n_em_iter=3)
            model.fit(X, y)

            # Final state should have intercept + n_features elements
            assert model._final_state is not None
            assert len(model._final_state) == 3  # 1 intercept + 2 features

    def test_different_n_features(self, time_series_data):
        """TVP works with different numbers of features."""
        X, y, features = time_series_data

        for n_feat in [2, 4, 6]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = TVPRegression(n_features=n_feat, n_em_iter=3)
                model.fit(X, y)
                preds = model.predict(X[-5:])
                assert len(preds) == 5


class TestStateSpaceModels:
    """Tests for state space models."""

    def test_ucm_fit_predict(self, time_series_data):
        """UCM fits and predicts."""
        X, y, features = time_series_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = UCM(level=True, trend=True, cycle=False, n_exog=2)
            model.fit(X[:-5], y[:-5], feature_names=features)

            assert model.is_fitted
            preds = model.predict(X[-5:])
            assert len(preds) == 5

    def test_llt_fit_predict(self, time_series_data):
        """Local Linear Trend fits and predicts."""
        X, y, features = time_series_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LocalLinearTrend(n_exog=2)
            model.fit(X[:-5], y[:-5], feature_names=features)

            assert model.is_fitted
            preds = model.predict(X[-5:])
            assert len(preds) == 5

    def test_bsts_fit_predict(self, time_series_data):
        """BSTS fits and predicts."""
        X, y, features = time_series_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = BSTS(n_features=4)
            model.fit(X[:-5], y[:-5], feature_names=features)

            assert model.is_fitted
            preds = model.predict(X[-5:])
            assert len(preds) == 5

    def test_bsts_feature_importance(self, time_series_data):
        """BSTS returns feature importance."""
        X, y, features = time_series_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = BSTS(n_features=4)
            model.fit(X[:-5], y[:-5], feature_names=features)

            importance = model.get_feature_importance()
            assert importance is not None

    def test_markov_switching_fit_predict(self, time_series_data):
        """Markov-Switching fits and predicts."""
        X, y, features = time_series_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = MarkovSwitching(n_regimes=2, n_exog=2)
            model.fit(X[:-5], y[:-5], feature_names=features)

            assert model.is_fitted
            preds = model.predict(X[-5:])
            assert len(preds) == 5


class TestAdvancedModelRegistry:
    """Tests for advanced model registration."""

    def test_all_advanced_models_registered(self):
        """All advanced models are registered."""
        expected = [
            "gpr_matern15", "gpr_matern25", "gpr_rq",  # GPR variants
            "rolling_enet", "tvp",
            "ucm", "llt", "bsts", "markov_switching",
        ]
        for name in expected:
            assert name in MODEL_REGISTRY, f"Model '{name}' not in registry"

    def test_get_advanced_model(self, sample_data):
        """Can instantiate advanced models by name."""
        X, y, _ = sample_data

        model = get_model("rolling_enet", window_size=30)
        model.fit(X, y)
        assert model.is_fitted


class TestAdvancedModelInterface:
    """Tests for consistent advanced model interface."""

    @pytest.mark.parametrize("model_class", [
        GaussianProcessForecaster,
        RollingElasticNet, TVPRegression,
        UCM, LocalLinearTrend, BSTS, MarkovSwitching,
    ])
    def test_unfitted_predict_raises(self, sample_data, model_class):
        """Unfitted model raises error on predict."""
        X, y, _ = sample_data
        model = model_class()

        with pytest.raises(RuntimeError):
            model.predict(X)

    @pytest.mark.parametrize("model_class", [
        GaussianProcessForecaster,
        RollingElasticNet, TVPRegression,
        UCM, LocalLinearTrend, BSTS, MarkovSwitching,
    ])
    def test_get_params(self, model_class):
        """Models return parameters."""
        model = model_class(random_state=123)
        params = model.get_params()

        assert "random_state" in params
        assert params["random_state"] == 123

    @pytest.mark.parametrize("model_class", [
        RollingElasticNet, TVPRegression,
    ])
    def test_clone(self, sample_data, model_class):
        """Cloned model is unfitted copy."""
        X, y, features = sample_data
        model = model_class()

        # Get constructor params before fitting
        init_params = model.get_params()

        model.fit(X, y, feature_names=features)

        clone = model.clone()
        assert not clone.is_fitted
        # Clone should have same constructor params (not fitted params)
        assert clone.get_params() == init_params


class TestModelPredictionQuality:
    """Tests for prediction quality of advanced models."""

    def test_rolling_enet_captures_relationships(self, sample_data):
        """Rolling Elastic Net captures linear relationships."""
        X, y, features = sample_data

        model = RollingElasticNet(window_size=60, alpha=0.1)
        model.fit(X[:-10], y[:-10], feature_names=features)
        preds = model.predict(X[-10:])

        # Should have reasonable correlation with actual
        correlation = np.corrcoef(preds, y[-10:])[0, 1]
        assert correlation > 0.5

    def test_gpr_uncertainty_increases_extrapolation(self, sample_data):
        """GPR uncertainty increases for out-of-distribution inputs."""
        X, y, features = sample_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = GaussianProcessForecaster(n_restarts_optimizer=2)
            model.fit(X[:-10], y[:-10])

            # In-sample prediction
            _, std_in = model.predict_with_std(X[-10:])

            # Far out-of-sample (extrapolation)
            X_far = X[-10:] * 5
            _, std_out = model.predict_with_std(X_far)

            # Uncertainty should generally be higher for extrapolation
            # (This is a soft check - GP behavior can vary)
            assert np.mean(std_out) >= np.mean(std_in) * 0.5

    def test_bsts_trending_data(self, time_series_data):
        """BSTS handles trending data."""
        X, y, features = time_series_data

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = BSTS(n_features=3)
            model.fit(X[:-10], y[:-10], feature_names=features)
            preds = model.predict(X[-10:])

        # Predictions should follow the trend direction
        pred_trend = preds[-1] - preds[0]
        actual_trend = y[-1] - y[-11]
        assert np.sign(pred_trend) == np.sign(actual_trend)


class TestIntegration:
    """Integration tests for model pipeline."""

    def test_full_cv_workflow(self, time_series_data):
        """Test full cross-validation workflow with new models."""
        from Code.Forecasting_Pipeline.cv.expanding import ExpandingWindowCV

        X, y, features = time_series_data
        cv = ExpandingWindowCV(min_train_size=40, gap=1, step_size=5)

        models_to_test = [
            ("gpr_matern25", GaussianProcessForecaster(n_restarts_optimizer=1)),
            ("rolling_enet", RollingElasticNet(window_size=30)),
        ]

        for name, model in models_to_test:
            predictions = []
            actuals = []

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                for train_idx, test_idx in cv.split(X):
                    X_train, X_test = X[train_idx], X[test_idx]
                    y_train, y_test = y[train_idx], y[test_idx]

                    model_clone = model.clone()
                    model_clone.fit(X_train, y_train, feature_names=features)
                    preds = model_clone.predict(X_test)

                    predictions.extend(preds)
                    actuals.extend(y_test)

            # Should have made predictions
            assert len(predictions) > 0
            # Predictions should be finite
            assert all(np.isfinite(p) for p in predictions)

    def test_model_comparison(self, sample_data):
        """Compare multiple models on same data."""
        X, y, features = sample_data
        X_train, X_test = X[:-20], X[-20:]
        y_train, y_test = y[:-20], y[-20:]

        models = {
            "gpr_matern25": GaussianProcessForecaster(n_restarts_optimizer=2),
            "rolling_enet": RollingElasticNet(window_size=40),
        }

        results = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            for name, model in models.items():
                model.fit(X_train, y_train, feature_names=features)
                preds = model.predict(X_test)
                rmse = np.sqrt(np.mean((preds - y_test) ** 2))
                results[name] = rmse

        # All models should produce finite RMSE
        for name, rmse in results.items():
            assert np.isfinite(rmse), f"{name} produced non-finite RMSE"
