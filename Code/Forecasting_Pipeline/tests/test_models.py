"""Tests for forecasting models."""

import numpy as np
import pytest

from Code.Forecasting_Pipeline.models.base import get_model, MODEL_REGISTRY
from Code.Forecasting_Pipeline.models.naive import RandomWalk, HistoricalMean, AR1
from Code.Forecasting_Pipeline.models.linear import Ridge, Lasso, ElasticNet
from Code.Forecasting_Pipeline.models.tree import RandomForest, XGBoost, LightGBM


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


class TestNaiveModels:
    """Tests for naive benchmark models."""

    def test_random_walk_fit_predict(self, sample_data):
        """Random walk predicts last observed value."""
        X, y, _ = sample_data
        model = RandomWalk()
        model.fit(X[:-5], y[:-5])

        preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert all(p == y[-6] for p in preds)  # Last training value

    def test_historical_mean_fit_predict(self, sample_data):
        """Historical mean predicts mean of training data."""
        X, y, _ = sample_data
        model = HistoricalMean()
        model.fit(X[:-10], y[:-10])

        preds = model.predict(X[-10:])
        expected_mean = np.mean(y[:-10])
        np.testing.assert_array_almost_equal(preds, [expected_mean] * 10)

    def test_ar1_fit_predict(self, sample_data):
        """AR(1) model fits and predicts."""
        X, y, _ = sample_data
        model = AR1()
        model.fit(X, y)

        assert model.is_fitted
        assert model._c is not None
        assert model._phi is not None

        preds = model.predict(X[-5:])
        assert len(preds) == 5

    def test_ar1_coefficients(self):
        """AR(1) recovers correct coefficients."""
        # Create perfect AR(1) process
        np.random.seed(42)
        n = 200
        c_true, phi_true = 1.0, 0.8
        y = np.zeros(n)
        y[0] = c_true / (1 - phi_true)
        for i in range(1, n):
            y[i] = c_true + phi_true * y[i - 1] + np.random.randn() * 0.01

        X = np.random.randn(n, 5)  # Dummy features
        model = AR1()
        model.fit(X, y)

        assert model._c == pytest.approx(c_true, rel=0.25)
        assert model._phi == pytest.approx(phi_true, rel=0.15)


class TestLinearModels:
    """Tests for linear models."""

    @pytest.mark.parametrize("model_class", [Ridge, Lasso, ElasticNet])
    def test_fit_predict(self, sample_data, model_class):
        """Linear models fit and predict."""
        X, y, features = sample_data
        model = model_class()
        model.fit(X, y, feature_names=features)

        assert model.is_fitted
        preds = model.predict(X)
        assert len(preds) == len(y)

    @pytest.mark.parametrize("model_class", [Ridge, Lasso, ElasticNet])
    def test_feature_importance(self, sample_data, model_class):
        """Linear models return feature importance."""
        X, y, features = sample_data
        model = model_class()
        model.fit(X, y, feature_names=features)

        importance = model.get_feature_importance()
        assert importance is not None
        assert len(importance) == len(features)
        # First two features should have higher importance
        assert importance["feature_0"] > importance["feature_5"]

    def test_lasso_sparsity(self, sample_data):
        """Lasso with high alpha produces sparse coefficients."""
        X, y, features = sample_data
        model = Lasso(alpha=10.0)
        model.fit(X, y, feature_names=features)

        selected = model.get_selected_features()
        # Should select fewer than all features
        assert len(selected) < len(features)

    def test_deterministic_with_seed(self, sample_data):
        """Same seed produces same results."""
        X, y, features = sample_data

        model1 = Ridge(random_state=42)
        model1.fit(X, y, feature_names=features)
        preds1 = model1.predict(X)

        model2 = Ridge(random_state=42)
        model2.fit(X, y, feature_names=features)
        preds2 = model2.predict(X)

        np.testing.assert_array_equal(preds1, preds2)


class TestTreeModels:
    """Tests for tree-based models."""

    def test_random_forest_fit_predict(self, sample_data):
        """Random forest fits and predicts."""
        X, y, features = sample_data
        model = RandomForest(n_estimators=10, random_state=42)
        model.fit(X, y, feature_names=features)

        assert model.is_fitted
        preds = model.predict(X)
        assert len(preds) == len(y)

    def test_random_forest_feature_importance(self, sample_data):
        """Random forest returns feature importance."""
        X, y, features = sample_data
        model = RandomForest(n_estimators=10, random_state=42)
        model.fit(X, y, feature_names=features)

        importance = model.get_feature_importance()
        assert importance is not None
        assert len(importance) == len(features)
        assert sum(importance.values()) == pytest.approx(1.0)

    @pytest.mark.slow
    def test_xgboost_fit_predict(self, sample_data):
        """XGBoost fits and predicts."""
        X, y, features = sample_data
        model = XGBoost(n_estimators=10, random_state=42)
        model.fit(X, y, feature_names=features)

        assert model.is_fitted
        preds = model.predict(X)
        assert len(preds) == len(y)

    @pytest.mark.slow
    def test_lightgbm_fit_predict(self, sample_data):
        """LightGBM fits and predicts."""
        X, y, features = sample_data
        model = LightGBM(n_estimators=10, random_state=42)
        model.fit(X, y, feature_names=features)

        assert model.is_fitted
        preds = model.predict(X)
        assert len(preds) == len(y)


class TestModelRegistry:
    """Tests for model registry."""

    def test_all_models_registered(self):
        """All implemented models are registered."""
        expected = [
            "random_walk", "historical_mean", "ar1",
            "ridge", "lasso", "elastic_net",
            "random_forest", "xgboost", "lightgbm",
        ]
        for name in expected:
            assert name in MODEL_REGISTRY

    def test_get_model(self, sample_data):
        """Can instantiate models by name."""
        X, y, _ = sample_data

        model = get_model("ridge", alpha=0.5)
        model.fit(X, y)
        assert model.is_fitted

    def test_get_model_unknown_raises(self):
        """Unknown model name raises error."""
        with pytest.raises(KeyError):
            get_model("unknown_model")


class TestModelInterface:
    """Tests for consistent model interface."""

    @pytest.mark.parametrize("model_class", [
        RandomWalk, HistoricalMean, AR1,
        Ridge, Lasso, ElasticNet,
        RandomForest,
    ])
    def test_unfitted_predict_raises(self, sample_data, model_class):
        """Unfitted model raises error on predict."""
        X, y, _ = sample_data
        model = model_class()

        with pytest.raises(RuntimeError):
            model.predict(X)

    @pytest.mark.parametrize("model_class", [
        RandomWalk, HistoricalMean, AR1,
        Ridge, Lasso, ElasticNet,
        RandomForest,
    ])
    def test_get_params(self, model_class):
        """Models return parameters."""
        model = model_class(random_state=123)
        params = model.get_params()

        assert "random_state" in params
        assert params["random_state"] == 123

    @pytest.mark.parametrize("model_class", [
        Ridge, Lasso, ElasticNet,
        RandomForest,
    ])
    def test_clone(self, sample_data, model_class):
        """Cloned model is unfitted copy."""
        X, y, features = sample_data
        model = model_class()
        model.fit(X, y, feature_names=features)

        clone = model.clone()
        assert not clone.is_fitted
        assert clone.get_params() == model.get_params()
