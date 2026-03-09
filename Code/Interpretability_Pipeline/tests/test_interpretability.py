"""Tests for interpretability methods."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from Code.Interpretability_Pipeline import (
    permutation_importance,
    grouped_permutation_importance,
    compute_pdp,
    compute_ale,
)


@pytest.fixture
def sample_model_data():
    """Create sample data and fitted model."""
    np.random.seed(42)
    n_samples = 200
    n_features = 5

    X = np.random.randn(n_samples, n_features)
    # y depends mainly on features 0 and 1
    y = 2 * X[:, 0] + 1.5 * X[:, 1] + 0.5 * X[:, 2] + np.random.randn(n_samples) * 0.3

    feature_names = [f"feature_{i}" for i in range(n_features)]

    model = RandomForestRegressor(n_estimators=20, random_state=42)
    model.fit(X, y)

    return {
        "X": X,
        "y": y,
        "model": model,
        "feature_names": feature_names,
    }


@pytest.fixture
def linear_model_data():
    """Create sample data with linear model."""
    np.random.seed(42)
    n_samples = 200
    n_features = 5

    X = np.random.randn(n_samples, n_features)
    y = 2 * X[:, 0] + 1.5 * X[:, 1] + np.random.randn(n_samples) * 0.1

    feature_names = [f"feature_{i}" for i in range(n_features)]

    model = Ridge(alpha=0.1)
    model.fit(X, y)

    return {
        "X": X,
        "y": y,
        "model": model,
        "feature_names": feature_names,
    }


class TestPermutationImportance:
    """Tests for permutation importance."""

    def test_basic_permutation(self, sample_model_data):
        """Permutation importance runs without error."""
        result = permutation_importance(
            sample_model_data["model"],
            sample_model_data["X"],
            sample_model_data["y"],
            feature_names=sample_model_data["feature_names"],
            n_repeats=5,
        )

        assert len(result.importance_mean) == 5
        assert len(result.importance_std) == 5
        assert result.n_repeats == 5

    def test_important_features_ranked_higher(self, sample_model_data):
        """More important features should have higher importance."""
        result = permutation_importance(
            sample_model_data["model"],
            sample_model_data["X"],
            sample_model_data["y"],
            feature_names=sample_model_data["feature_names"],
            n_repeats=10,
        )

        # Features 0 and 1 should be most important
        importance = result.importance_mean
        top_features = sorted(importance, key=importance.get, reverse=True)[:2]

        assert "feature_0" in top_features or "feature_1" in top_features

    def test_grouped_permutation(self, sample_model_data):
        """Grouped permutation importance works."""
        groups = {
            "group_A": [0, 1],
            "group_B": [2, 3, 4],
        }

        result = grouped_permutation_importance(
            sample_model_data["model"],
            sample_model_data["X"],
            sample_model_data["y"],
            feature_groups=groups,
            n_repeats=5,
        )

        assert len(result.importance_mean) == 2
        assert "group_A" in result.importance_mean


class TestPDP:
    """Tests for Partial Dependence Plots."""

    def test_basic_pdp(self, sample_model_data):
        """PDP computation runs without error."""
        result = compute_pdp(
            sample_model_data["model"],
            sample_model_data["X"],
            feature_idx=0,
            feature_name="feature_0",
            n_grid_points=20,
        )

        assert result.feature_name == "feature_0"
        assert len(result.grid_values) == 20
        assert len(result.pdp_values) == 20

    def test_pdp_with_ice(self, sample_model_data):
        """PDP with ICE curves."""
        result = compute_pdp(
            sample_model_data["model"],
            sample_model_data["X"],
            feature_idx=0,
            include_ice=True,
            n_grid_points=10,
        )

        assert result.ice_values is not None
        assert result.ice_values.shape[0] == sample_model_data["X"].shape[0]
        assert result.ice_values.shape[1] == 10

    def test_pdp_monotonic_for_linear(self, linear_model_data):
        """PDP should be roughly linear for linear model."""
        result = compute_pdp(
            linear_model_data["model"],
            linear_model_data["X"],
            feature_idx=0,
            n_grid_points=20,
        )

        # Check general trend is increasing (feature 0 has positive coef)
        correlation = np.corrcoef(result.grid_values, result.pdp_values)[0, 1]
        assert correlation > 0.9


class TestALE:
    """Tests for Accumulated Local Effects."""

    def test_basic_ale(self, sample_model_data):
        """ALE computation runs without error."""
        result = compute_ale(
            sample_model_data["model"],
            sample_model_data["X"],
            feature_idx=0,
            feature_name="feature_0",
            n_bins=10,
        )

        assert result.feature_name == "feature_0"
        assert len(result.bin_edges) > 1
        assert len(result.ale_values) == len(result.bin_edges) - 1

    def test_ale_centered(self, sample_model_data):
        """ALE values should be approximately centered at zero."""
        result = compute_ale(
            sample_model_data["model"],
            sample_model_data["X"],
            feature_idx=0,
            n_bins=10,
        )

        # Mean ALE should be close to zero (within reasonable tolerance)
        # Note: simple centering might not be exact due to weighting
        assert abs(np.mean(result.ale_values)) < 1.0
