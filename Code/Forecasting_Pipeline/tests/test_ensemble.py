"""Tests for ensemble methods."""

import numpy as np
import pytest

from Code.Forecasting_Pipeline.ensemble import (
    MeanEnsemble,
    MedianEnsemble,
    InverseRMSEEnsemble,
    TopKEnsemble,
    BayesianModelAveraging,
    StackingEnsemble,
    get_ensemble,
)


@pytest.fixture
def sample_predictions():
    """Create sample model predictions."""
    np.random.seed(42)
    n_samples = 50

    # True values
    y_true = np.random.randn(n_samples) * 2 + 5

    # Predictions from different models (varying quality)
    predictions = {
        "good_model": y_true + np.random.randn(n_samples) * 0.5,
        "medium_model": y_true + np.random.randn(n_samples) * 1.0,
        "bad_model": y_true + np.random.randn(n_samples) * 2.0,
    }

    return predictions, y_true


class TestMeanEnsemble:
    """Tests for mean ensemble."""

    def test_fit_predict(self, sample_predictions):
        """Mean ensemble fits and predicts."""
        predictions, y_true = sample_predictions

        ensemble = MeanEnsemble()
        ensemble.fit(predictions, y_true)

        result = ensemble.predict(predictions)
        assert len(result) == len(y_true)

    def test_mean_calculation(self):
        """Mean is calculated correctly."""
        predictions = {
            "a": np.array([1.0, 2.0, 3.0]),
            "b": np.array([2.0, 4.0, 6.0]),
            "c": np.array([3.0, 6.0, 9.0]),
        }

        ensemble = MeanEnsemble()
        ensemble.fit(predictions)

        result = ensemble.predict(predictions)
        expected = np.array([2.0, 4.0, 6.0])  # Mean of each column
        np.testing.assert_array_almost_equal(result, expected)

    def test_equal_weights(self, sample_predictions):
        """Weights are equal for mean ensemble."""
        predictions, y_true = sample_predictions

        ensemble = MeanEnsemble()
        ensemble.fit(predictions, y_true)

        weights = ensemble.get_weights()
        assert len(weights) == 3
        assert all(w == pytest.approx(1 / 3) for w in weights.values())


class TestMedianEnsemble:
    """Tests for median ensemble."""

    def test_median_calculation(self):
        """Median is calculated correctly."""
        predictions = {
            "a": np.array([1.0, 2.0, 3.0]),
            "b": np.array([2.0, 4.0, 6.0]),
            "c": np.array([10.0, 10.0, 10.0]),  # Outlier
        }

        ensemble = MedianEnsemble()
        ensemble.fit(predictions)

        result = ensemble.predict(predictions)
        expected = np.array([2.0, 4.0, 6.0])  # Median ignores outlier
        np.testing.assert_array_almost_equal(result, expected)


class TestInverseRMSEEnsemble:
    """Tests for inverse RMSE ensemble."""

    def test_fit_predict(self, sample_predictions):
        """Inverse RMSE ensemble fits and predicts."""
        predictions, y_true = sample_predictions

        ensemble = InverseRMSEEnsemble()
        ensemble.fit(predictions, y_true)

        result = ensemble.predict(predictions)
        assert len(result) == len(y_true)

    def test_better_model_higher_weight(self, sample_predictions):
        """Better performing model gets higher weight."""
        predictions, y_true = sample_predictions

        ensemble = InverseRMSEEnsemble()
        ensemble.fit(predictions, y_true)

        weights = ensemble.get_weights()
        assert weights["good_model"] > weights["bad_model"]

    def test_weights_sum_to_one(self, sample_predictions):
        """Weights sum to 1."""
        predictions, y_true = sample_predictions

        ensemble = InverseRMSEEnsemble()
        ensemble.fit(predictions, y_true)

        weights = ensemble.get_weights()
        assert sum(weights.values()) == pytest.approx(1.0)


class TestTopKEnsemble:
    """Tests for top K ensemble."""

    def test_selects_k_models(self, sample_predictions):
        """Selects exactly K models."""
        predictions, y_true = sample_predictions

        ensemble = TopKEnsemble(k=2)
        ensemble.fit(predictions, y_true)

        selected = ensemble.get_selected_models()
        assert len(selected) == 2

    def test_selects_best_models(self, sample_predictions):
        """Selects best performing models."""
        predictions, y_true = sample_predictions

        ensemble = TopKEnsemble(k=2)
        ensemble.fit(predictions, y_true)

        selected = ensemble.get_selected_models()
        # Good and medium should be selected, not bad
        assert "good_model" in selected
        assert "bad_model" not in selected

    def test_k_larger_than_models(self, sample_predictions):
        """Handles K > number of models."""
        predictions, y_true = sample_predictions

        ensemble = TopKEnsemble(k=10)
        ensemble.fit(predictions, y_true)

        selected = ensemble.get_selected_models()
        assert len(selected) == 3  # All models selected


class TestBMA:
    """Tests for Bayesian Model Averaging (Raftery et al. 2005 EM)."""

    def test_fit_predict(self, sample_predictions):
        """BMA fits and predicts."""
        predictions, y_true = sample_predictions

        ensemble = BayesianModelAveraging()
        ensemble.fit(predictions, y_true)

        result = ensemble.predict(predictions)
        assert len(result) == len(y_true)

    def test_weights_sum_to_one(self, sample_predictions):
        """BMA weights sum to 1."""
        predictions, y_true = sample_predictions

        ensemble = BayesianModelAveraging()
        ensemble.fit(predictions, y_true)

        weights = ensemble.get_weights()
        assert sum(weights.values()) == pytest.approx(1.0)

    def test_better_model_higher_weight(self, sample_predictions):
        """Better model gets higher mixture weight."""
        predictions, y_true = sample_predictions

        ensemble = BayesianModelAveraging()
        ensemble.fit(predictions, y_true)

        weights = ensemble.get_weights()
        assert weights["good_model"] > weights["bad_model"]

    def test_get_sigmas(self, sample_predictions):
        """BMA returns per-model error standard deviations."""
        predictions, y_true = sample_predictions

        ensemble = BayesianModelAveraging()
        ensemble.fit(predictions, y_true)

        sigmas = ensemble.get_sigmas()
        assert len(sigmas) == 3
        assert all(s > 0 for s in sigmas.values())

    def test_em_converges(self, sample_predictions):
        """EM converges before max_iter."""
        predictions, y_true = sample_predictions

        ensemble = BayesianModelAveraging(max_iter=1000)
        ensemble.fit(predictions, y_true)

        assert ensemble.n_iter < 1000


class TestStackingEnsemble:
    """Tests for stacking ensemble."""

    def test_fit_predict(self, sample_predictions):
        """Stacking ensemble fits and predicts."""
        predictions, y_true = sample_predictions

        ensemble = StackingEnsemble()
        ensemble.fit(predictions, y_true)

        result = ensemble.predict(predictions)
        assert len(result) == len(y_true)

    def test_returns_weights(self, sample_predictions):
        """Stacking returns meta-learner weights."""
        predictions, y_true = sample_predictions

        ensemble = StackingEnsemble()
        ensemble.fit(predictions, y_true)

        weights = ensemble.get_weights()
        assert len(weights) == 3


class TestEnsembleRegistry:
    """Tests for ensemble registry."""

    def test_get_ensemble(self, sample_predictions):
        """Can get ensemble by name."""
        predictions, y_true = sample_predictions

        ensemble = get_ensemble("mean")
        ensemble.fit(predictions, y_true)

        result = ensemble.predict(predictions)
        assert len(result) == len(y_true)

    def test_get_unknown_raises(self):
        """Unknown ensemble name raises error."""
        with pytest.raises(KeyError):
            get_ensemble("unknown_ensemble")

    @pytest.mark.parametrize("name", [
        "mean", "median", "inverse_rmse", "top_5", "bma", "stacking"
    ])
    def test_all_registered_ensembles(self, sample_predictions, name):
        """All registered ensembles work."""
        predictions, y_true = sample_predictions

        ensemble = get_ensemble(name)
        ensemble.fit(predictions, y_true)

        result = ensemble.predict(predictions)
        assert len(result) == len(y_true)
