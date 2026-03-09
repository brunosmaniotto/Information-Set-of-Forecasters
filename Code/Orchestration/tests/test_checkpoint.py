"""Tests for checkpoint module."""

import numpy as np
import pytest

from Code.Orchestration.checkpoint import (
    ModelResult,
    save_checkpoint,
    load_checkpoint,
    create_new_checkpoint,
    get_or_create_checkpoint,
)


@pytest.fixture
def sample_model_result():
    """Create sample model result."""
    return ModelResult(
        model_name="ridge",
        params={"alpha": 1.0},
        tuning_predictions=np.array([1.0, 2.0, 3.0]),
        eval_predictions=np.array([1.1, 2.1, 3.1]),
        tuning_metrics={"rmse": 0.1},
        eval_metrics={"rmse": 0.12},
        tuning_time=5.0,
        feature_importance={"feature_1": 0.5},
    )


class TestTargetCheckpoint:
    """Tests for TargetCheckpoint."""

    def test_create_checkpoint(self):
        """Can create checkpoint."""
        checkpoint = create_new_checkpoint("michigan_1yr")
        assert checkpoint.target_name == "michigan_1yr"
        assert checkpoint.status == "in_progress"

    def test_add_model_result(self, sample_model_result):
        """Can add model result."""
        checkpoint = create_new_checkpoint("test_target")
        checkpoint.add_model_result(sample_model_result)

        assert "ridge" in checkpoint.completed_models
        assert checkpoint.is_model_done("ridge")

    def test_mark_model_failed(self):
        """Can mark model as failed."""
        checkpoint = create_new_checkpoint("test_target")
        checkpoint.mark_model_failed("lasso", "Test error")

        assert "lasso" in checkpoint.failed_models
        assert checkpoint.is_model_done("lasso")

    def test_get_completed_model_names(self, sample_model_result):
        """Can get list of completed models."""
        checkpoint = create_new_checkpoint("test_target")
        checkpoint.add_model_result(sample_model_result)

        names = checkpoint.get_completed_model_names()
        assert names == ["ridge"]


class TestCheckpointIO:
    """Tests for checkpoint save/load."""

    def test_save_load_roundtrip(self, tmp_path, sample_model_result):
        """Save and load produces same checkpoint."""
        checkpoint = create_new_checkpoint("test_target")
        checkpoint.add_model_result(sample_model_result)

        # Save
        save_checkpoint(checkpoint, tmp_path)

        # Load
        loaded = load_checkpoint("test_target", tmp_path)

        assert loaded is not None
        assert loaded.target_name == "test_target"
        assert "ridge" in loaded.completed_models

    def test_load_nonexistent(self, tmp_path):
        """Loading nonexistent checkpoint returns None."""
        result = load_checkpoint("nonexistent", tmp_path)
        assert result is None

    def test_get_or_create_new(self, tmp_path):
        """get_or_create creates new when none exists."""
        checkpoint = get_or_create_checkpoint("new_target", tmp_path)
        assert checkpoint.target_name == "new_target"

    def test_get_or_create_existing(self, tmp_path, sample_model_result):
        """get_or_create returns existing checkpoint."""
        # Create and save
        original = create_new_checkpoint("test_target")
        original.add_model_result(sample_model_result)
        save_checkpoint(original, tmp_path)

        # Get existing
        retrieved = get_or_create_checkpoint("test_target", tmp_path)
        assert "ridge" in retrieved.completed_models
