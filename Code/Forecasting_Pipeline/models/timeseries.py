"""Time Series Models.

GaussianProcessForecaster: Gaussian Process Regression with multiple kernel variants.

Three GPR variants are provided:
- gpr_matern15: Matern(ν=1.5) - Once-differentiable, captures rougher relationships
- gpr_matern25: Matern(ν=2.5) - Twice-differentiable, smoother macro relationships
- gpr_rq: Rational Quadratic - Mixture of RBFs, captures multi-scale patterns

Note: ARIMAX and DFM were removed from the main forecasting pipeline.
- ARIMAX: Embeds target autoregression (AR component), which conflicts with the
  research goal of identifying which observables predict expectations.
- DFM: Tests a different hypothesis about latent factors, better addressed in
  the dedicated Factor Pipeline with proper sufficiency/augmentation tests.
"""

from typing import Dict, List, Optional
import warnings

import numpy as np
from sklearn.preprocessing import StandardScaler

from .base import BaseForecaster, register_model


class GaussianProcessForecaster(BaseForecaster):
    """Gaussian Process Regression with configurable kernel.

    Non-parametric Bayesian approach using sklearn's GaussianProcessRegressor.
    Primary role: functional form discovery (smooth nonlinearity detection).

    Kernel Options:
    - Matern(ν=1.5): Once-differentiable, appropriate for rougher relationships.
    - Matern(ν=2.5): Twice-differentiable, appropriate for smoother macro relationships.
    - Rational Quadratic: Equivalent to mixture of RBFs with different length scales,
      captures multi-scale patterns in data.

    All kernels use: ConstantKernel * BaseKernel + WhiteKernel
    - WhiteKernel: Captures observation noise.
    - ConstantKernel: Signal variance scaling.
    - Isotropic: Single length scale for all features.

    Feature Selection: Top-k by absolute correlation with target.
    - Addresses curse of dimensionality (distance uninformative in high-D).
    - k tuned via CV: {10, 20, 30, 50}.
    - Selection inside fit() using only training data (no leakage).

    Hyperparameters tuned via Optuna:
    - n_features: {10, 20, 30, 50} (categorical)
    - length_scale: [0.1, 10.0] initial value (log scale)
    - noise_level: [1e-3, 1.0] initial value (log scale)
    - alpha (RQ only): [0.1, 10.0] mixture parameter (log scale)
    """

    def __init__(
        self,
        n_features: int = 50,
        kernel_type: str = "matern",
        nu: float = 2.5,
        length_scale: float = 1.0,
        noise_level: float = 0.1,
        alpha: float = 1.0,
        n_restarts_optimizer: int = 10,
        normalize_y: bool = True,
        random_state: int = 42,
        **kwargs,
    ):
        """Initialize Gaussian Process Forecaster.

        Args:
            n_features: Number of top correlated features to use. Default 50.
            kernel_type: Kernel type - "matern" or "rq" (Rational Quadratic).
            nu: Matern smoothness parameter (1.5 or 2.5). Ignored for RQ kernel.
            length_scale: Initial length scale. Controls neighborhood size.
            noise_level: Initial noise level for WhiteKernel.
            alpha: Mixture parameter for RQ kernel. Ignored for Matern.
            n_restarts_optimizer: Number of optimizer restarts for kernel
                hyperparameters (escapes local optima in marginal likelihood).
            normalize_y: Standardize target internally (improves stability).
            random_state: Random seed.
            **kwargs: Additional parameters.
        """
        super().__init__(
            random_state=random_state,
            n_features=n_features,
            kernel_type=kernel_type,
            nu=nu,
            length_scale=length_scale,
            noise_level=noise_level,
            alpha=alpha,
            n_restarts_optimizer=n_restarts_optimizer,
            normalize_y=normalize_y,
            **kwargs,
        )
        self.n_features = n_features
        self.kernel_type = kernel_type
        self.nu = nu
        self.length_scale = length_scale
        self.noise_level = noise_level
        self.alpha = alpha
        self.n_restarts_optimizer = n_restarts_optimizer
        self.normalize_y = normalize_y
        self.model = None
        self.scaler = StandardScaler()
        self.feature_indices = None
        self._selected_feature_names = None

    def _build_kernel(self):
        """Build the kernel based on kernel_type parameter.

        Returns:
            sklearn kernel object.
        """
        from sklearn.gaussian_process.kernels import (
            Matern, WhiteKernel, ConstantKernel, RationalQuadratic
        )

        # Base kernel depends on kernel_type
        if self.kernel_type == "matern":
            base_kernel = Matern(
                nu=self.nu,
                length_scale=self.length_scale,
                length_scale_bounds=(0.1, 10.0),
            )
        elif self.kernel_type == "rq":
            base_kernel = RationalQuadratic(
                length_scale=self.length_scale,
                alpha=self.alpha,
                length_scale_bounds=(0.1, 10.0),
                alpha_bounds=(0.1, 10.0),
            )
        else:
            raise ValueError(f"Unknown kernel_type: {self.kernel_type}")

        # Composite kernel: ConstantKernel * BaseKernel + WhiteKernel
        kernel = (
            ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3)) *
            base_kernel +
            WhiteKernel(
                noise_level=self.noise_level,
                noise_level_bounds=(1e-3, 1.0),
            )
        )
        return kernel

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "GaussianProcessForecaster":
        """Fit Gaussian Process model.

        Feature selection (top-k by correlation) happens here using only
        training data to avoid leakage. Kernel hyperparameters are then
        optimized via log marginal likelihood.

        Args:
            X: Feature matrix (n_samples, n_features_total).
            y: Target vector (n_samples,).
            feature_names: Optional feature names for interpretability.

        Returns:
            self
        """
        from sklearn.gaussian_process import GaussianProcessRegressor

        self.feature_names = feature_names

        # Select top-k correlated features (training data only)
        # Suppress warnings from corrcoef when features have near-zero variance
        n_feat = min(self.n_features, X.shape[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            correlations = np.array([
                abs(np.corrcoef(X[:, i], y)[0, 1]) if np.std(X[:, i]) > 1e-10 else 0
                for i in range(X.shape[1])
            ])
        correlations = np.nan_to_num(correlations, 0)
        self.feature_indices = np.argsort(correlations)[-n_feat:]

        # Store selected feature names for interpretability
        if feature_names is not None:
            self._selected_feature_names = [feature_names[i] for i in self.feature_indices]

        X_sel = X[:, self.feature_indices]
        X_scaled = self.scaler.fit_transform(X_sel)

        # Build kernel based on configuration
        kernel = self._build_kernel()

        # Fit GP with marginal likelihood optimization
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = GaussianProcessRegressor(
                kernel=kernel,
                n_restarts_optimizer=self.n_restarts_optimizer,
                normalize_y=self.normalize_y,
                random_state=self.random_state,
            )
            self.model.fit(X_scaled, y)

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions.

        Args:
            X: Feature matrix (n_samples, n_features_total).

        Returns:
            Predictions (n_samples,).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        X_sel = X[:, self.feature_indices]
        X_scaled = self.scaler.transform(X_sel)
        return self.model.predict(X_scaled)

    def predict_with_std(self, X: np.ndarray) -> tuple:
        """Generate predictions with uncertainty estimates.

        Args:
            X: Feature matrix (n_samples, n_features_total).

        Returns:
            Tuple of (predictions, standard_deviations).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        X_sel = X[:, self.feature_indices]
        X_scaled = self.scaler.transform(X_sel)
        return self.model.predict(X_scaled, return_std=True)

    def get_kernel_params(self) -> Dict[str, float]:
        """Return optimized kernel parameters.

        Returns:
            Dictionary with learned kernel hyperparameters:
            - signal_variance: Overall signal variance (σ²_f)
            - length_scale: Learned length scale
            - noise_level: Learned observation noise (σ²_n)
            - alpha (RQ only): Learned mixture parameter
        """
        if not self.is_fitted:
            return {}

        params = {"kernel_type": self.kernel_type}
        try:
            kernel = self.model.kernel_
            # Extract parameters from composite kernel
            # Structure: ConstantKernel * BaseKernel + WhiteKernel
            params["log_marginal_likelihood"] = self.model.log_marginal_likelihood_value_
            kernel_params = kernel.get_params()
            for key, val in kernel_params.items():
                if "constant_value" in key and "bounds" not in key:
                    params["signal_variance"] = float(val)
                elif "length_scale" in key and "bounds" not in key:
                    params["length_scale"] = float(val)
                elif "noise_level" in key and "bounds" not in key:
                    params["noise_level"] = float(val)
                elif "alpha" in key and "bounds" not in key:
                    # RQ kernel mixture parameter
                    params["alpha"] = float(val)
        except Exception:
            pass
        return params

    def get_selected_features(self) -> Optional[List[str]]:
        """Return names of selected features.

        Returns:
            List of feature names that were selected, or None if not fitted
            or feature names were not provided.
        """
        return self._selected_feature_names


# Register three GPR variants with different kernels
# All use k=50 features (tuned via Optuna)

@register_model("gpr_matern15")
class GPRMatern15(GaussianProcessForecaster):
    """GPR with Matern(ν=1.5) kernel - once-differentiable, rougher patterns."""

    def __init__(self, **kwargs):
        kwargs.setdefault("kernel_type", "matern")
        kwargs.setdefault("nu", 1.5)
        kwargs.setdefault("n_features", 50)
        super().__init__(**kwargs)


@register_model("gpr_matern25")
class GPRMatern25(GaussianProcessForecaster):
    """GPR with Matern(ν=2.5) kernel - twice-differentiable, smoother patterns."""

    def __init__(self, **kwargs):
        kwargs.setdefault("kernel_type", "matern")
        kwargs.setdefault("nu", 2.5)
        kwargs.setdefault("n_features", 50)
        super().__init__(**kwargs)


@register_model("gpr_rq")
class GPRRQ(GaussianProcessForecaster):
    """GPR with Rational Quadratic kernel - multi-scale patterns."""

    def __init__(self, **kwargs):
        kwargs.setdefault("kernel_type", "rq")
        kwargs.setdefault("n_features", 50)
        super().__init__(**kwargs)
