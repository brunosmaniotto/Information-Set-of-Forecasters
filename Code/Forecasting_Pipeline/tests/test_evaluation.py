"""Tests for evaluation metrics."""

import numpy as np
import pytest

from Code.Forecasting_Pipeline.evaluation.metrics import (
    rmse,
    mae,
    r2,
    mape,
    evaluate,
    compare_models,
    select_top_k,
    relative_rmse,
)


class TestMetrics:
    """Tests for individual metrics."""

    def test_rmse_perfect(self):
        """RMSE is zero for perfect predictions."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1, 2, 3, 4, 5])

        assert rmse(y_true, y_pred) == 0.0

    def test_rmse_calculation(self):
        """RMSE calculation is correct."""
        y_true = np.array([1, 2, 3])
        y_pred = np.array([2, 2, 2])  # Errors: 1, 0, 1

        # MSE = (1 + 0 + 1) / 3 = 2/3
        # RMSE = sqrt(2/3)
        expected = np.sqrt(2 / 3)
        assert rmse(y_true, y_pred) == pytest.approx(expected)

    def test_mae_perfect(self):
        """MAE is zero for perfect predictions."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1, 2, 3, 4, 5])

        assert mae(y_true, y_pred) == 0.0

    def test_mae_calculation(self):
        """MAE calculation is correct."""
        y_true = np.array([1, 2, 3])
        y_pred = np.array([2, 2, 5])  # Errors: 1, 0, 2

        expected = (1 + 0 + 2) / 3
        assert mae(y_true, y_pred) == pytest.approx(expected)

    def test_r2_perfect(self):
        """R² is 1 for perfect predictions."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1, 2, 3, 4, 5])

        assert r2(y_true, y_pred) == pytest.approx(1.0)

    def test_r2_mean_prediction(self):
        """R² is 0 when predicting the mean."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([3, 3, 3, 3, 3])  # Mean

        assert r2(y_true, y_pred) == pytest.approx(0.0)

    def test_r2_can_be_negative(self):
        """R² can be negative for bad predictions."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([5, 4, 3, 2, 1])  # Reversed

        assert r2(y_true, y_pred) < 0

    def test_mape_calculation(self):
        """MAPE calculation is correct."""
        y_true = np.array([100, 200, 300])
        y_pred = np.array([110, 180, 330])  # Errors: 10%, 10%, 10%

        assert mape(y_true, y_pred) == pytest.approx(10.0)


class TestEvaluate:
    """Tests for evaluate function."""

    def test_returns_all_metrics(self):
        """Evaluate returns all metrics."""
        y_true = np.random.randn(100)
        y_pred = np.random.randn(100)

        result = evaluate(y_true, y_pred)

        assert "rmse" in result
        assert "mae" in result
        assert "r2" in result
        assert "mape" in result


class TestCompareModels:
    """Tests for model comparison."""

    def test_compare_ranks_correctly(self):
        """Models are ranked correctly."""
        results = {
            "model_a": {"rmse": 1.0, "mae": 0.8},
            "model_b": {"rmse": 0.5, "mae": 0.4},
            "model_c": {"rmse": 2.0, "mae": 1.5},
        }

        ranked = compare_models(results, metric="rmse", ascending=True)

        assert ranked[0][0] == "model_b"
        assert ranked[1][0] == "model_a"
        assert ranked[2][0] == "model_c"

    def test_compare_descending(self):
        """Can rank in descending order (for R²)."""
        results = {
            "model_a": {"r2": 0.5},
            "model_b": {"r2": 0.9},
            "model_c": {"r2": 0.2},
        }

        ranked = compare_models(results, metric="r2", ascending=False)

        assert ranked[0][0] == "model_b"
        assert ranked[2][0] == "model_c"


class TestSelectTopK:
    """Tests for select_top_k."""

    def test_select_top_5(self):
        """Selects top 5 models."""
        results = {
            f"model_{i}": {"rmse": float(i)} for i in range(10)
        }

        top = select_top_k(results, k=5, metric="rmse")

        assert len(top) == 5
        assert "model_0" in top
        assert "model_9" not in top


class TestRelativeRMSE:
    """Tests for relative RMSE."""

    def test_relative_rmse_better(self):
        """Relative RMSE < 1 when model beats benchmark."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1.1, 2.1, 3.1, 4.1, 5.1])  # Good predictions
        y_bench = np.array([3, 3, 3, 3, 3])  # Mean prediction

        rel = relative_rmse(y_true, y_pred, y_bench)
        assert rel < 1.0

    def test_relative_rmse_worse(self):
        """Relative RMSE > 1 when benchmark beats model."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([5, 4, 3, 2, 1])  # Bad predictions
        y_bench = np.array([3, 3, 3, 3, 3])  # Mean prediction

        rel = relative_rmse(y_true, y_pred, y_bench)
        assert rel > 1.0

    def test_relative_rmse_equal(self):
        """Relative RMSE = 1 when model equals benchmark."""
        y_true = np.array([1, 2, 3, 4, 5])
        y_pred = np.array([1.5, 2.5, 3.5, 4.5, 5.5])
        y_bench = np.array([1.5, 2.5, 3.5, 4.5, 5.5])

        rel = relative_rmse(y_true, y_pred, y_bench)
        assert rel == pytest.approx(1.0)
