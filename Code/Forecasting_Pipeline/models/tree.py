"""Tree-Based Models.

Random Forest: ensemble of decision trees
XGBoost: gradient boosted trees
LightGBM: light gradient boosting machine

Environment variables:
    TREE_N_JOBS: Default n_jobs for tree models. Set to -1 to use all cores.
                 When using SLURM array jobs, set TREE_N_JOBS=-1.
                 When using Python ProcessPoolExecutor, keep n_jobs=1.
"""

import os
from typing import Dict, List, Optional
import warnings

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .base import BaseForecaster, register_model


def _get_default_n_jobs() -> int:
    """Get default n_jobs from environment or return 1.

    Returns:
        n_jobs value: -1 uses all cores, 1 is safe for parallel Python.
    """
    return int(os.environ.get("TREE_N_JOBS", 1))


@register_model("random_forest")
class RandomForest(BaseForecaster):
    """Random Forest regression."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int = 42,
        n_jobs: Optional[int] = None,
        **kwargs,
    ):
        """Initialize Random Forest.

        Args:
            n_estimators: Number of trees.
            max_depth: Maximum tree depth.
            min_samples_split: Minimum samples to split.
            min_samples_leaf: Minimum samples in leaf.
            random_state: Random seed.
            n_jobs: Parallel jobs. None uses TREE_N_JOBS env var (default 1).
            **kwargs: Additional parameters.
        """
        if n_jobs is None:
            n_jobs = _get_default_n_jobs()
        super().__init__(
            random_state=random_state,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            n_jobs=n_jobs,
            **kwargs,
        )
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.n_jobs = n_jobs
        self.model = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "RandomForest":
        """Fit Random Forest.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        self.feature_names = feature_names

        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.model.fit(X, y)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions.

        Args:
            X: Feature matrix.

        Returns:
            Predictions.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")
        return self.model.predict(X)

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Return feature importances from model."""
        if not self.is_fitted or self.feature_names is None:
            return None
        importance = self.model.feature_importances_
        return dict(zip(self.feature_names, importance))


@register_model("xgboost")
class XGBoost(BaseForecaster):
    """XGBoost regression."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        random_state: int = 42,
        n_jobs: Optional[int] = None,
        **kwargs,
    ):
        """Initialize XGBoost.

        Args:
            n_estimators: Number of boosting rounds.
            max_depth: Maximum tree depth.
            learning_rate: Step size shrinkage.
            subsample: Subsample ratio of training data.
            colsample_bytree: Subsample ratio of features.
            random_state: Random seed.
            n_jobs: Parallel jobs. None uses TREE_N_JOBS env var (default 1).
            **kwargs: Additional parameters.
        """
        if n_jobs is None:
            n_jobs = _get_default_n_jobs()
        super().__init__(
            random_state=random_state,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            n_jobs=n_jobs,
            **kwargs,
        )
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.n_jobs = n_jobs
        self.model = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "XGBoost":
        """Fit XGBoost.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        try:
            from xgboost import XGBRegressor
        except ImportError:
            raise ImportError("Install xgboost: pip install xgboost")

        self.feature_names = feature_names

        self.model = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbosity=0,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(X, y)

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions.

        Args:
            X: Feature matrix.

        Returns:
            Predictions.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")
        return self.model.predict(X)

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Return feature importances from model."""
        if not self.is_fitted or self.feature_names is None:
            return None
        importance = self.model.feature_importances_
        return dict(zip(self.feature_names, importance))


@register_model("lightgbm")
class LightGBM(BaseForecaster):
    """LightGBM regression."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = -1,
        learning_rate: float = 0.1,
        num_leaves: int = 31,
        random_state: int = 42,
        n_jobs: Optional[int] = None,
        **kwargs,
    ):
        """Initialize LightGBM.

        Args:
            n_estimators: Number of boosting rounds.
            max_depth: Maximum tree depth (-1 for no limit).
            learning_rate: Step size shrinkage.
            num_leaves: Maximum number of leaves.
            random_state: Random seed.
            n_jobs: Parallel jobs. None uses TREE_N_JOBS env var (default 1).
            **kwargs: Additional parameters.
        """
        if n_jobs is None:
            n_jobs = _get_default_n_jobs()
        super().__init__(
            random_state=random_state,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            n_jobs=n_jobs,
            **kwargs,
        )
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.n_jobs = n_jobs
        self.model = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "LightGBM":
        """Fit LightGBM.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        try:
            from lightgbm import LGBMRegressor
        except ImportError:
            raise ImportError("Install lightgbm: pip install lightgbm")

        self.feature_names = feature_names

        self.model = LGBMRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbosity=-1,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(X, y)

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions.

        Args:
            X: Feature matrix.

        Returns:
            Predictions.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")
        return self.model.predict(X)

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Return feature importances from model."""
        if not self.is_fitted or self.feature_names is None:
            return None
        importance = self.model.feature_importances_
        return dict(zip(self.feature_names, importance))
