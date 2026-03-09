"""Linear Models with Regularization.

Ridge: L2 regularization
Lasso: L1 regularization
ElasticNet: L1 + L2 regularization
"""

from typing import Dict, List, Optional

import numpy as np
from sklearn.linear_model import Ridge as SkRidge
from sklearn.linear_model import Lasso as SkLasso
from sklearn.linear_model import ElasticNet as SkElasticNet
from sklearn.preprocessing import StandardScaler

from .base import BaseForecaster, register_model


@register_model("ridge")
class Ridge(BaseForecaster):
    """Ridge regression (L2 regularization)."""

    def __init__(
        self,
        alpha: float = 1.0,
        random_state: int = 42,
        **kwargs,
    ):
        """Initialize Ridge regression.

        Args:
            alpha: Regularization strength.
            random_state: Random seed.
            **kwargs: Additional parameters.
        """
        super().__init__(random_state=random_state, alpha=alpha, **kwargs)
        self.alpha = alpha
        self.model = None
        self.scaler = StandardScaler()

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "Ridge":
        """Fit Ridge regression.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        self.feature_names = feature_names

        # Standardize features
        X_scaled = self.scaler.fit_transform(X)

        self.model = SkRidge(alpha=self.alpha, random_state=self.random_state)
        self.model.fit(X_scaled, y)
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
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Return absolute coefficient values as importance."""
        if not self.is_fitted or self.feature_names is None:
            return None
        importance = np.abs(self.model.coef_).flatten()
        return dict(zip(self.feature_names, importance))


@register_model("lasso")
class Lasso(BaseForecaster):
    """Lasso regression (L1 regularization)."""

    def __init__(
        self,
        alpha: float = 1.0,
        random_state: int = 42,
        max_iter: int = 10000,
        **kwargs,
    ):
        """Initialize Lasso regression.

        Args:
            alpha: Regularization strength.
            random_state: Random seed.
            max_iter: Maximum iterations.
            **kwargs: Additional parameters.
        """
        super().__init__(
            random_state=random_state,
            alpha=alpha,
            max_iter=max_iter,
            **kwargs,
        )
        self.alpha = alpha
        self.max_iter = max_iter
        self.model = None
        self.scaler = StandardScaler()

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "Lasso":
        """Fit Lasso regression.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        self.feature_names = feature_names

        X_scaled = self.scaler.fit_transform(X)

        self.model = SkLasso(
            alpha=self.alpha,
            random_state=self.random_state,
            max_iter=self.max_iter,
        )
        self.model.fit(X_scaled, y)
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
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Return absolute coefficient values as importance."""
        if not self.is_fitted or self.feature_names is None:
            return None
        importance = np.abs(self.model.coef_).flatten()
        return dict(zip(self.feature_names, importance))

    def get_selected_features(self) -> List[str]:
        """Return features with non-zero coefficients.

        Returns:
            List of selected feature names.
        """
        if not self.is_fitted or self.feature_names is None:
            return []
        mask = np.abs(self.model.coef_) > 1e-10
        return [f for f, m in zip(self.feature_names, mask) if m]


@register_model("elastic_net")
class ElasticNet(BaseForecaster):
    """ElasticNet regression (L1 + L2 regularization)."""

    def __init__(
        self,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        random_state: int = 42,
        max_iter: int = 10000,
        **kwargs,
    ):
        """Initialize ElasticNet regression.

        Args:
            alpha: Regularization strength.
            l1_ratio: L1/L2 mixing (0=Ridge, 1=Lasso).
            random_state: Random seed.
            max_iter: Maximum iterations.
            **kwargs: Additional parameters.
        """
        super().__init__(
            random_state=random_state,
            alpha=alpha,
            l1_ratio=l1_ratio,
            max_iter=max_iter,
            **kwargs,
        )
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.model = None
        self.scaler = StandardScaler()

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "ElasticNet":
        """Fit ElasticNet regression.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        self.feature_names = feature_names

        X_scaled = self.scaler.fit_transform(X)

        self.model = SkElasticNet(
            alpha=self.alpha,
            l1_ratio=self.l1_ratio,
            random_state=self.random_state,
            max_iter=self.max_iter,
        )
        self.model.fit(X_scaled, y)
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
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Return absolute coefficient values as importance."""
        if not self.is_fitted or self.feature_names is None:
            return None
        importance = np.abs(self.model.coef_).flatten()
        return dict(zip(self.feature_names, importance))

    def get_selected_features(self) -> List[str]:
        """Return features with non-zero coefficients.

        Returns:
            List of selected feature names.
        """
        if not self.is_fitted or self.feature_names is None:
            return []
        mask = np.abs(self.model.coef_) > 1e-10
        return [f for f, m in zip(self.feature_names, mask) if m]
