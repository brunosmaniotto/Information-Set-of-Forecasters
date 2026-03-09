"""Tests for scaling utilities."""

import numpy as np
import pandas as pd
import pytest

from Code.Utils.scaling import (
    fit_scaler,
    fit_transform_train_test,
    inverse_transform,
    scale_target,
    transform_with_scaler,
    unscale_target,
)


class TestFitScaler:
    """Tests for fit_scaler."""

    def test_standard_scaler_numpy(self):
        """Fits standard scaler on numpy array."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        scaler = fit_scaler(X, method="standard")
        assert hasattr(scaler, "mean_")
        assert hasattr(scaler, "scale_")
        np.testing.assert_array_almost_equal(scaler.mean_, [3, 4])

    def test_standard_scaler_dataframe(self):
        """Fits standard scaler on DataFrame."""
        X = pd.DataFrame({"a": [1, 3, 5], "b": [2, 4, 6]})
        scaler = fit_scaler(X, method="standard")
        np.testing.assert_array_almost_equal(scaler.mean_, [3, 4])

    def test_unknown_method_raises(self):
        """Unknown method raises ValueError."""
        X = np.array([[1, 2], [3, 4]])
        with pytest.raises(ValueError, match="Unknown scaling method"):
            fit_scaler(X, method="unknown")


class TestTransformWithScaler:
    """Tests for transform_with_scaler."""

    def test_transforms_numpy(self):
        """Transforms numpy array correctly."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        scaler = fit_scaler(X)
        X_scaled = transform_with_scaler(X, scaler)
        # Mean should be ~0, std ~1
        np.testing.assert_array_almost_equal(X_scaled.mean(axis=0), [0, 0])
        np.testing.assert_array_almost_equal(X_scaled.std(axis=0), [1, 1])

    def test_transforms_dataframe(self):
        """Transforms DataFrame and preserves structure."""
        X = pd.DataFrame({"a": [1, 3, 5], "b": [2, 4, 6]}, index=["x", "y", "z"])
        scaler = fit_scaler(X)
        X_scaled = transform_with_scaler(X, scaler)
        assert isinstance(X_scaled, pd.DataFrame)
        assert list(X_scaled.columns) == ["a", "b"]
        assert list(X_scaled.index) == ["x", "y", "z"]


class TestInverseTransform:
    """Tests for inverse_transform."""

    def test_inverse_numpy(self):
        """Inverse transform recovers original."""
        X = np.array([[1, 2], [3, 4], [5, 6]])
        scaler = fit_scaler(X)
        X_scaled = transform_with_scaler(X, scaler)
        X_recovered = inverse_transform(X_scaled, scaler)
        np.testing.assert_array_almost_equal(X, X_recovered)

    def test_inverse_dataframe(self):
        """Inverse transform works with DataFrame."""
        X = pd.DataFrame({"a": [1.0, 3.0, 5.0], "b": [2.0, 4.0, 6.0]})
        scaler = fit_scaler(X)
        X_scaled = transform_with_scaler(X, scaler)
        X_recovered = inverse_transform(X_scaled, scaler)
        pd.testing.assert_frame_equal(X, X_recovered)


class TestFitTransformTrainTest:
    """Tests for fit_transform_train_test."""

    def test_no_data_leakage(self):
        """Scaler is fit only on train data."""
        X_train = np.array([[1, 2], [3, 4], [5, 6]])
        X_test = np.array([[10, 20], [30, 40]])
        X_train_scaled, X_test_scaled, scaler = fit_transform_train_test(X_train, X_test)

        # Train should be standardized
        np.testing.assert_array_almost_equal(X_train_scaled.mean(axis=0), [0, 0])

        # Test should NOT have mean 0 (different distribution)
        test_mean = X_test_scaled.mean(axis=0)
        assert not np.allclose(test_mean, [0, 0])

        # Scaler should have train stats
        np.testing.assert_array_almost_equal(scaler.mean_, [3, 4])


class TestScaleTarget:
    """Tests for scale_target."""

    def test_scales_correctly(self):
        """Scales target to mean 0, std 1."""
        y = np.array([10, 20, 30, 40, 50])
        y_scaled, mean, std = scale_target(y)
        np.testing.assert_almost_equal(y_scaled.mean(), 0)
        np.testing.assert_almost_equal(y_scaled.std(), 1)
        assert mean == 30
        np.testing.assert_almost_equal(std, np.std(y))

    def test_handles_series(self):
        """Works with pandas Series."""
        y = pd.Series([10, 20, 30])
        y_scaled, mean, std = scale_target(y)
        assert isinstance(y_scaled, np.ndarray)
        assert mean == 20

    def test_handles_constant(self):
        """Handles constant values (std=0)."""
        y = np.array([5, 5, 5, 5])
        y_scaled, mean, std = scale_target(y)
        assert std == 1.0  # Should default to 1 to avoid division by zero
        np.testing.assert_array_equal(y_scaled, [0, 0, 0, 0])


class TestUnscaleTarget:
    """Tests for unscale_target."""

    def test_recovers_original(self):
        """Unscale recovers original values."""
        y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        y_scaled, mean, std = scale_target(y)
        y_recovered = unscale_target(y_scaled, mean, std)
        np.testing.assert_array_almost_equal(y, y_recovered)
