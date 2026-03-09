"""Tests for cross-validation."""

import numpy as np

from Code.Forecasting_Pipeline.cv.expanding import ExpandingWindowCV


class TestExpandingWindowCV:
    """Tests for expanding window CV with gap."""

    def test_basic_splits(self):
        """Basic split generation."""
        X = np.random.randn(50, 5)
        cv = ExpandingWindowCV(min_train_size=20, gap=1, step_size=1)

        splits = list(cv.split(X))

        # First split: train [0:20], gap [20], test [21]
        train_idx, test_idx = splits[0]
        assert len(train_idx) == 20
        assert train_idx[0] == 0
        assert train_idx[-1] == 19
        assert test_idx[0] == 21

    def test_gap_respected(self):
        """Gap between train and test is respected."""
        X = np.random.randn(50, 5)
        cv = ExpandingWindowCV(min_train_size=20, gap=3, step_size=1)

        for train_idx, test_idx in cv.split(X):
            train_end = train_idx[-1]
            test_start = test_idx[0]
            assert test_start - train_end == 4  # 3 gap periods + 1

    def test_expanding_train(self):
        """Training window expands with each fold."""
        X = np.random.randn(60, 5)
        cv = ExpandingWindowCV(min_train_size=20, gap=1, step_size=1)

        splits = list(cv.split(X))
        train_sizes = [len(train_idx) for train_idx, _ in splits]

        # Each fold should have one more training sample
        for i in range(1, len(train_sizes)):
            assert train_sizes[i] == train_sizes[i - 1] + 1

    def test_n_splits(self):
        """Correct number of splits."""
        X = np.random.randn(50, 5)
        cv = ExpandingWindowCV(min_train_size=20, gap=1, step_size=1)

        # First test at position 21 (20 + 1 gap)
        # Last test at position 49
        # Expected splits: 49 - 21 + 1 = 29
        assert cv.get_n_splits(X) == 29

    def test_step_size(self):
        """Step size affects number of folds."""
        X = np.random.randn(60, 5)

        cv1 = ExpandingWindowCV(min_train_size=20, gap=1, step_size=1)
        cv2 = ExpandingWindowCV(min_train_size=20, gap=1, step_size=5)

        splits1 = list(cv1.split(X))
        splits2 = list(cv2.split(X))

        assert len(splits1) > len(splits2)

    def test_fold_info(self):
        """Fold info is correctly generated."""
        X = np.random.randn(30, 5)
        cv = ExpandingWindowCV(min_train_size=10, gap=2, step_size=1)

        info = cv.get_fold_info(X)

        assert len(info) > 0
        for fold in info:
            assert "train_start" in fold
            assert "train_end" in fold
            assert "test_start" in fold
            assert fold["test_start"] > fold["train_end"] + 1  # Gap exists

    def test_no_leakage(self):
        """Test set never overlaps with or precedes train set."""
        X = np.random.randn(100, 5)
        cv = ExpandingWindowCV(min_train_size=40, gap=1)

        for train_idx, test_idx in cv.split(X):
            assert max(train_idx) < min(test_idx)

    def test_empty_when_insufficient_data(self):
        """Returns no splits when data is insufficient."""
        X = np.random.randn(10, 5)
        cv = ExpandingWindowCV(min_train_size=40, gap=1)

        splits = list(cv.split(X))
        assert len(splits) == 0

    def test_repr(self):
        """String representation."""
        cv = ExpandingWindowCV(min_train_size=40, gap=2, step_size=3)
        repr_str = repr(cv)

        assert "min_train_size=40" in repr_str
        assert "gap=2" in repr_str
        assert "step_size=3" in repr_str
