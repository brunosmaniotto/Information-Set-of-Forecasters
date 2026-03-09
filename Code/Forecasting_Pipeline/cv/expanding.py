"""Expanding Window Cross-Validation with Gap.

Train on all available history, skip a gap period, then test.
Training window grows with each fold.

Example (min_train=40, gap=1, step=1):
  Fold 1: Train [0:40], Gap [40], Test [41]
  Fold 2: Train [0:41], Gap [41], Test [42]
  ...
"""

from typing import Iterator, Tuple, Optional

import numpy as np


class ExpandingWindowCV:
    """Expanding window cross-validation with optional gap.

    Parameters:
        min_train_size: Minimum training samples before first split.
        gap: Number of periods to skip between train and test.
        step_size: Number of samples to add between folds.
    """

    def __init__(
        self,
        min_train_size: int = 40,
        gap: int = 1,
        step_size: int = 1,
    ):
        """Initialize expanding window CV.

        Args:
            min_train_size: Minimum training samples (in quarters).
            gap: Gap periods between train and test (for autocorrelation).
            step_size: Step between folds.
        """
        self.min_train_size = min_train_size
        self.gap = gap
        self.step_size = step_size

    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """Generate train/test indices.

        Args:
            X: Feature matrix (n_samples, n_features).
            y: Target vector (optional, not used).

        Yields:
            (train_indices, test_indices) tuples.
        """
        n_samples = X.shape[0]

        # First test point = min_train + gap
        first_test = self.min_train_size + self.gap

        for test_idx in range(first_test, n_samples, self.step_size):
            # Train: [0, test_idx - gap)
            train_end = test_idx - self.gap
            train_indices = np.arange(0, train_end)

            # Test: [test_idx, test_idx + step_size)
            test_end = min(test_idx + self.step_size, n_samples)
            test_indices = np.arange(test_idx, test_end)

            if len(train_indices) < self.min_train_size:
                continue
            if len(test_indices) == 0:
                break

            yield train_indices, test_indices

    def get_n_splits(self, X: np.ndarray) -> int:
        """Return number of splits.

        Args:
            X: Feature matrix.

        Returns:
            Number of CV folds.
        """
        n_samples = X.shape[0]
        first_test = self.min_train_size + self.gap
        if first_test >= n_samples:
            return 0
        return (n_samples - first_test) // self.step_size

    def get_fold_info(self, X: np.ndarray) -> list:
        """Get information about each fold.

        Args:
            X: Feature matrix.

        Returns:
            List of dicts with fold information.
        """
        info = []
        for fold_idx, (train_idx, test_idx) in enumerate(self.split(X)):
            info.append({
                "fold": fold_idx,
                "train_start": int(train_idx[0]),
                "train_end": int(train_idx[-1]),
                "train_size": len(train_idx),
                "test_start": int(test_idx[0]),
                "test_end": int(test_idx[-1]),
                "test_size": len(test_idx),
            })
        return info

    def __repr__(self) -> str:
        return (
            f"ExpandingWindowCV(min_train_size={self.min_train_size}, "
            f"gap={self.gap}, step_size={self.step_size})"
        )
