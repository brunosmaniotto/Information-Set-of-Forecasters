"""Smoke tests for all models - catch API issues before deployment.

These tests verify:
1. All models can instantiate with default params
2. All models can fit on minimal synthetic data
3. All models can predict after fitting
4. Required packages are available

Run these before any deployment to catch issues like:
- BSTS n_iter → max_iter API change
- Missing pmdarima/pykalman packages
- DFM convergence issues
"""

import numpy as np
import pytest
import warnings

from Code.Forecasting_Pipeline.models.base import MODEL_REGISTRY, get_model


# Minimal synthetic data for smoke tests
@pytest.fixture
def minimal_data():
    """Minimal data for smoke tests (fast)."""
    np.random.seed(42)
    n = 60  # Minimum for most models
    n_features = 8
    X = np.random.randn(n, n_features)
    y = 2 * X[:, 0] + np.random.randn(n) * 0.5
    feature_names = [f"f{i}" for i in range(n_features)]
    return X, y, feature_names


class TestPackageAvailability:
    """Test that required packages are installed."""

    def test_pykalman_available(self):
        """pykalman is required for TVP."""
        try:
            import pykalman
            assert hasattr(pykalman, 'KalmanFilter')
        except ImportError:
            pytest.fail("pykalman not installed: pip install pykalman")

    def test_xgboost_available(self):
        """xgboost is required for XGBoost model."""
        try:
            import xgboost
            assert hasattr(xgboost, 'XGBRegressor')
        except ImportError:
            pytest.fail("xgboost not installed: pip install xgboost")

    def test_lightgbm_available(self):
        """lightgbm is required for LightGBM model."""
        try:
            import lightgbm
            assert hasattr(lightgbm, 'LGBMRegressor')
        except ImportError:
            pytest.fail("lightgbm not installed: pip install lightgbm")

    def test_statsmodels_available(self):
        """statsmodels is required for state space models."""
        try:
            import statsmodels.api as sm
            assert hasattr(sm.tsa, 'UnobservedComponents')
            assert hasattr(sm.tsa, 'MarkovAutoregression')
        except ImportError:
            pytest.fail("statsmodels not installed or outdated")


class TestModelRegistry:
    """Test all expected models are registered."""

    EXPECTED_MODELS = [
        # Naive (3)
        "random_walk", "historical_mean", "ar1",
        # Penalized Linear (3)
        "ridge", "lasso", "elastic_net",
        # Trees (3)
        "random_forest", "xgboost", "lightgbm",
        # Nonparametric/GPR (3)
        "gpr_matern15", "gpr_matern25", "gpr_rq",
        # Time-Varying (3)
        "rolling_enet", "tvp", "bsts",
        # State Space (3)
        "ucm", "llt", "markov_switching",
    ]

    def test_all_18_models_registered(self):
        """All 18 models must be in registry."""
        missing = [m for m in self.EXPECTED_MODELS if m not in MODEL_REGISTRY]
        assert not missing, f"Missing models: {missing}"

    def test_registry_count(self):
        """Registry should have at least 18 models."""
        assert len(MODEL_REGISTRY) >= 18


class TestModelInstantiation:
    """Test all models can be instantiated with defaults."""

    @pytest.mark.parametrize("model_name", [
        "random_walk", "historical_mean", "ar1",
        "ridge", "lasso", "elastic_net",
        "random_forest", "xgboost", "lightgbm",
        "gpr_matern15", "gpr_matern25", "gpr_rq",
        "rolling_enet", "tvp", "bsts",
        "ucm", "llt", "markov_switching",
    ])
    def test_instantiate_with_defaults(self, model_name):
        """Model instantiates with default parameters."""
        model = get_model(model_name)
        assert model is not None
        assert hasattr(model, 'fit')
        assert hasattr(model, 'predict')
        assert hasattr(model, 'is_fitted')


class TestModelSmokeNaive:
    """Smoke tests for naive models (should be instant)."""

    def test_random_walk_smoke(self, minimal_data):
        """Random walk fit/predict works."""
        X, y, features = minimal_data
        model = get_model("random_walk")
        model.fit(X[:-5], y[:-5])
        preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))

    def test_historical_mean_smoke(self, minimal_data):
        """Historical mean fit/predict works."""
        X, y, features = minimal_data
        model = get_model("historical_mean")
        model.fit(X[:-5], y[:-5])
        preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))

    def test_ar1_smoke(self, minimal_data):
        """AR1 fit/predict works."""
        X, y, features = minimal_data
        model = get_model("ar1")
        model.fit(X[:-5], y[:-5])
        preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))


class TestModelSmokeLinear:
    """Smoke tests for linear models."""

    @pytest.mark.parametrize("model_name", ["ridge", "lasso", "elastic_net"])
    def test_linear_smoke(self, minimal_data, model_name):
        """Linear model fit/predict works."""
        X, y, features = minimal_data
        model = get_model(model_name)
        model.fit(X[:-5], y[:-5], feature_names=features)
        preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))


class TestModelSmokeTrees:
    """Smoke tests for tree models."""

    @pytest.mark.parametrize("model_name", ["random_forest", "xgboost", "lightgbm"])
    def test_tree_smoke(self, minimal_data, model_name):
        """Tree model fit/predict works."""
        X, y, features = minimal_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = get_model(model_name, n_estimators=10, random_state=42)
            model.fit(X[:-5], y[:-5], feature_names=features)
            preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))


class TestModelSmokeNonparametric:
    """Smoke tests for nonparametric/GPR models."""

    @pytest.mark.slow
    @pytest.mark.parametrize("model_name", ["gpr_matern15", "gpr_matern25", "gpr_rq"])
    def test_gpr_variants_smoke(self, minimal_data, model_name):
        """GPR variants fit/predict works."""
        X, y, features = minimal_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = get_model(model_name, n_restarts_optimizer=1, n_features=5)
            model.fit(X[:-5], y[:-5], feature_names=features)
            preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))


class TestModelSmokeTimeVarying:
    """Smoke tests for time-varying models."""

    def test_rolling_enet_smoke(self, minimal_data):
        """Rolling Elastic Net fit/predict works."""
        X, y, features = minimal_data
        model = get_model("rolling_enet", window_size=30)
        model.fit(X[:-5], y[:-5], feature_names=features)
        preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))

    @pytest.mark.slow
    def test_tvp_smoke(self, minimal_data):
        """TVP fit/predict works."""
        X, y, features = minimal_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = get_model("tvp", n_features=3, n_em_iter=3)
            model.fit(X[:-5], y[:-5], feature_names=features)
            preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))

    @pytest.mark.slow
    def test_bsts_smoke(self, minimal_data):
        """BSTS fit/predict works - catches n_iter → max_iter API issue."""
        X, y, features = minimal_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Use small max_iter to speed up test
            model = get_model("bsts", n_features=3, max_iter=50)
            model.fit(X[:-5], y[:-5], feature_names=features)
            preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))


class TestModelSmokeStateSpace:
    """Smoke tests for state space models."""

    @pytest.mark.slow
    def test_ucm_smoke(self, minimal_data):
        """UCM fit/predict works."""
        X, y, features = minimal_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = get_model("ucm", level=True, trend=True, n_exog=2)
            model.fit(X[:-5], y[:-5], feature_names=features)
            preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))

    @pytest.mark.slow
    def test_llt_smoke(self, minimal_data):
        """Local Linear Trend fit/predict works."""
        X, y, features = minimal_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = get_model("llt", n_exog=2)
            model.fit(X[:-5], y[:-5], feature_names=features)
            preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))

    @pytest.mark.slow
    def test_markov_switching_smoke(self, minimal_data):
        """Markov Switching fit/predict works."""
        X, y, features = minimal_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = get_model("markov_switching", n_regimes=2, n_exog=2)
            model.fit(X[:-5], y[:-5], feature_names=features)
            preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))


class TestBSTSAPIValidation:
    """Specific tests to catch BSTS API issues."""

    def test_bsts_uses_bayesian_ridge(self, minimal_data):
        """BSTS uses BayesianRidge internally (which uses max_iter, not n_iter)."""
        X, y, features = minimal_data
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = get_model("bsts", n_features=3)
            model.fit(X[:-5], y[:-5], feature_names=features)

            # Verify BayesianRidge is used internally
            assert hasattr(model, 'reg_model'), "BSTS should have reg_model attribute"
            from sklearn.linear_model import BayesianRidge
            assert isinstance(model.reg_model, BayesianRidge), \
                "BSTS should use BayesianRidge for regression"

    def test_bsts_fit_predict_works(self, minimal_data):
        """BSTS fit/predict works without API errors."""
        X, y, features = minimal_data
        # This should not raise TypeError about n_iter vs max_iter
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = get_model("bsts", n_features=2)
            model.fit(X[:-5], y[:-5], feature_names=features)
            preds = model.predict(X[-5:])
        assert len(preds) == 5
        assert np.all(np.isfinite(preds))


class TestFullPipelineSmoke:
    """Integration smoke tests."""

    def test_all_models_in_cv_loop(self, minimal_data):
        """All models work in a CV loop."""
        from Code.Forecasting_Pipeline.cv.expanding import ExpandingWindowCV

        X, y, features = minimal_data
        cv = ExpandingWindowCV(min_train_size=30, gap=1, step_size=10)

        # Test a subset of models (one from each category)
        models_to_test = [
            "historical_mean",  # naive
            "ridge",            # linear
            "random_forest",    # tree
        ]

        for model_name in models_to_test:
            model = get_model(model_name, random_state=42)
            if model_name == "random_forest":
                model = get_model(model_name, n_estimators=5, random_state=42)

            for train_idx, test_idx in cv.split(X):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]

                clone = model.clone()
                clone.fit(X_train, y_train, feature_names=features)
                preds = clone.predict(X_test)

                assert len(preds) == len(y_test)
                assert np.all(np.isfinite(preds)), f"{model_name} produced NaN"

    @pytest.mark.slow
    def test_tuning_pipeline_smoke(self, minimal_data):
        """Tuning pipeline works for a simple model."""
        from Code.Forecasting_Pipeline.tuning import tune_model, get_param_space
        from Code.Forecasting_Pipeline.cv.expanding import ExpandingWindowCV

        X, y, features = minimal_data
        cv = ExpandingWindowCV(min_train_size=30, gap=1)

        # Tune ridge (fast)
        model_class = MODEL_REGISTRY["ridge"]
        param_space = get_param_space("ridge")

        result = tune_model(
            model_class=model_class,
            X=X[:-5],
            y=y[:-5],
            param_space=param_space,
            n_trials=5,  # Minimal trials
            cv=cv,
            random_state=42,
            verbose=False,
        )

        assert "best_params" in result
        assert "best_value" in result
        assert result["n_trials"] == 5
