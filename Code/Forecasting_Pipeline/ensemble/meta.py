"""Meta-Learning Ensemble Methods.

BMA (Bayesian Model Averaging) and Stacking.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm as sp_norm



class BayesianModelAveraging:
    """Bayesian Model Averaging via EM (Raftery et al. 2005).

    Fits a Gaussian mixture model to combine forecasts:
        p(y) = sum_m w_m * N(y | y_hat_m, sigma_m^2)
    where y_hat_m are model predictions, w_m are mixture weights, and
    sigma_m^2 are per-model error variances. Parameters are estimated
    via the EM algorithm with multiple restarts.

    Reference:
        Raftery, A.E., Gneiting, T., Balabdaoui, F. and Polakowski, M.
        (2005). "Using Bayesian Model Averaging to Calibrate Forecast
        Ensembles." Monthly Weather Review, 133, 1155-1174.
    """

    def __init__(
        self,
        max_iter: int = 1000,
        tol: float = 1e-4,
        n_restarts: int = 5,
    ):
        """Initialize BMA.

        Args:
            max_iter: Maximum EM iterations per restart.
            tol: Convergence tolerance on log-likelihood change.
            n_restarts: Number of random restarts to avoid local optima.
        """
        self.max_iter = max_iter
        self.tol = tol
        self.n_restarts = n_restarts
        self.model_names: List[str] = []
        self.weights: Dict[str, float] = {}
        self.sigmas: Dict[str, float] = {}
        self.n_iter: int = 0

    def _em_single(
        self,
        y: np.ndarray,
        F: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float, int]:
        """Run one EM pass.

        Args:
            y: Target values, shape (T,).
            F: Prediction matrix, shape (T, K).

        Returns:
            Tuple of (weights, sigmas, log_likelihood, n_iterations).
        """
        T, K = F.shape

        # Initialize: uniform weights, common sigma from pooled residual variance
        w = np.ones(K) / K
        residuals = y[:, None] - F
        pooled_var = np.mean(residuals ** 2)
        sigma = np.full(K, np.sqrt(pooled_var))

        log_lik = -np.inf

        for it in range(self.max_iter):
            old_log_lik = log_lik

            # E-step: compute membership weights
            # z[t,k] = w_k * N(y_t | f_tk, sigma_k) / sum_j(...)
            pdf_vals = np.zeros((T, K))
            for k in range(K):
                pdf_vals[:, k] = w[k] * sp_norm.pdf(
                    y, loc=F[:, k], scale=sigma[k] + 1e-15
                )

            row_sums = np.maximum(pdf_vals.sum(axis=1, keepdims=True), 1e-300)
            z = pdf_vals / row_sums

            # M-step: update weights and per-model sigmas
            z_col_sums = z.sum(axis=0)
            w = z_col_sums / T

            for k in range(K):
                if z_col_sums[k] > 1e-10:
                    sigma[k] = np.sqrt(
                        np.sum(z[:, k] * (y - F[:, k]) ** 2) / z_col_sums[k]
                    )
                else:
                    sigma[k] = np.sqrt(pooled_var)

            # Clamp sigma to prevent collapse
            sigma = np.maximum(sigma, 1e-6)

            # Log-likelihood of the mixture
            mixture_pdf = np.zeros(T)
            for k in range(K):
                mixture_pdf += w[k] * sp_norm.pdf(y, loc=F[:, k], scale=sigma[k])
            log_lik = np.sum(np.log(mixture_pdf + 1e-300))

            if abs(log_lik - old_log_lik) < self.tol:
                return w, sigma, log_lik, it + 1

        return w, sigma, log_lik, self.max_iter

    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y_true: np.ndarray,
        oof_predictions: Optional[Dict[str, np.ndarray]] = None,
        cv_rmse_scores: Optional[Dict[str, float]] = None,
    ) -> "BayesianModelAveraging":
        """Fit BMA via EM on prediction errors.

        Uses OOF predictions when available, falling back to the provided
        predictions. The cv_rmse_scores argument is accepted for interface
        compatibility but not used by the EM algorithm.

        Args:
            predictions: Dictionary mapping model names to predictions.
            y_true: True target values.
            oof_predictions: Optional dict of out-of-fold predictions.
                If provided, uses these for EM fitting instead of predictions.
            cv_rmse_scores: Accepted for interface compatibility; not used.

        Returns:
            self
        """
        self.model_names = list(predictions.keys())

        # Build prediction matrix: prefer OOF predictions when available
        pred_arrays = []
        for name in self.model_names:
            if (
                oof_predictions is not None
                and name in oof_predictions
                and oof_predictions[name] is not None
            ):
                pred_arrays.append(oof_predictions[name])
            else:
                pred_arrays.append(predictions[name])

        F = np.column_stack(pred_arrays)

        # Handle NaN rows (from OOF predictions that don't cover all obs)
        valid_rows = ~np.any(np.isnan(F), axis=1) & ~np.isnan(y_true)
        F_clean = F[valid_rows]
        y_clean = y_true[valid_rows]

        if len(y_clean) < 5:
            # Too few valid observations — fall back to uniform weights
            K = len(self.model_names)
            self.weights = {name: 1.0 / K for name in self.model_names}
            self.sigmas = {name: float("nan") for name in self.model_names}
            self.n_iter = 0
            return self

        # Multiple restarts to avoid local optima
        best_log_lik = -np.inf
        best_w, best_sigma = None, None

        for _ in range(self.n_restarts):
            w, sigma, log_lik, n_iter = self._em_single(y_clean, F_clean)
            if log_lik > best_log_lik:
                best_log_lik = log_lik
                best_w = w
                best_sigma = sigma
                self.n_iter = n_iter

        self.weights = dict(zip(self.model_names, best_w))
        self.sigmas = dict(zip(self.model_names, best_sigma))
        return self

    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine predictions using BMA weights.

        Args:
            predictions: Dictionary mapping model names to predictions.

        Returns:
            Weighted combination of predictions.
        """
        result = np.zeros_like(predictions[self.model_names[0]])

        for name in self.model_names:
            result += self.weights[name] * predictions[name]

        return result

    def get_weights(self) -> Dict[str, float]:
        """Return mixture weights.

        Returns:
            Dictionary mapping model names to weights.
        """
        return self.weights.copy()

    def get_sigmas(self) -> Dict[str, float]:
        """Return per-model error standard deviations.

        Returns:
            Dictionary mapping model names to sigma values.
        """
        return self.sigmas.copy()


class StackingEnsemble:
    """Stacking ensemble using Ridge meta-learner.

    Learns optimal weights for combining base model predictions.
    Uses out-of-fold predictions for training to avoid overfitting.
    """

    def __init__(
        self,
        meta_model: str = "ridge",
        cv: int = 5,
        positive: bool = True,
        alpha: float = 100.0,
    ):
        """Initialize stacking ensemble.

        Args:
            meta_model: Meta-learner type ('elastic_net' or 'ridge').
            cv: Number of CV folds for meta-learner.
            positive: If True, constrain weights to be positive.
            alpha: Ridge regularization strength (default 100 for strong regularization).
        """
        self.meta_model_type = meta_model
        self.cv = cv
        self.positive = positive
        self.alpha = alpha
        self.model_names: List[str] = []
        self.meta_model = None
        self.intercept: float = 0.0
        self.weights: Dict[str, float] = {}

    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y_true: np.ndarray,
        oof_predictions: Optional[Dict[str, np.ndarray]] = None,
    ) -> "StackingEnsemble":
        """Fit stacking ensemble.

        Args:
            predictions: Dictionary mapping model names to tuning predictions.
            y_true: True target values.
            oof_predictions: Optional dict of out-of-fold predictions.
                If provided, uses these for training instead of tuning predictions.

        Returns:
            self
        """
        self.model_names = list(predictions.keys())

        # Use OOF predictions if provided, otherwise fallback to tuning predictions
        if oof_predictions is not None:
            # Build meta-feature matrix from OOF predictions
            # Handle potential NaN values in OOF predictions
            oof_arrays = []
            valid_models = []
            for name in self.model_names:
                if name in oof_predictions and oof_predictions[name] is not None:
                    oof_arrays.append(oof_predictions[name])
                    valid_models.append(name)
                else:
                    # Fallback to tuning predictions for models without OOF
                    oof_arrays.append(predictions[name])
                    valid_models.append(name)

            X_meta = np.column_stack(oof_arrays)

            # Find rows where all OOF predictions are valid (non-NaN)
            valid_rows = ~np.any(np.isnan(X_meta), axis=1)
            X_meta = X_meta[valid_rows]
            y_train = y_true[valid_rows]
        else:
            # Fallback: use tuning predictions
            X_meta = np.column_stack([predictions[name] for name in self.model_names])
            y_train = y_true

        # Fit meta-learner with strong regularization
        from sklearn.linear_model import Ridge, ElasticNet

        if self.positive:
            # Use ElasticNet with positive constraint and high alpha
            self.meta_model = ElasticNet(
                alpha=self.alpha,
                l1_ratio=0.5,
                positive=True,
                max_iter=10000,
            )
        else:
            # Use Ridge with high alpha
            self.meta_model = Ridge(alpha=self.alpha)

        self.meta_model.fit(X_meta, y_train)

        # Extract weights
        self.intercept = float(self.meta_model.intercept_)
        coefs = self.meta_model.coef_

        # Normalize weights to sum to 1 (if positive)
        if self.positive and coefs.sum() > 0:
            coefs = coefs / coefs.sum()

        self.weights = dict(zip(self.model_names, coefs))

        return self

    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine predictions using learned weights.

        Args:
            predictions: Dictionary mapping model names to predictions.

        Returns:
            Stacked predictions.
        """
        X_meta = np.column_stack([predictions[name] for name in self.model_names])
        return self.meta_model.predict(X_meta)

    def get_weights(self) -> Dict[str, float]:
        """Return meta-learner coefficients.

        Returns:
            Dictionary mapping model names to coefficients.
        """
        return self.weights.copy()

    def get_intercept(self) -> float:
        """Return meta-learner intercept.

        Returns:
            Intercept value.
        """
        return self.intercept


class ConstrainedCombination:
    """Forecast combination with constraints.

    OLS combination with optional constraints (weights sum to 1, positive weights).
    """

    def __init__(
        self,
        constrain_sum: bool = True,
        constrain_positive: bool = True,
    ):
        """Initialize constrained combination.

        Args:
            constrain_sum: If True, weights must sum to 1.
            constrain_positive: If True, weights must be non-negative.
        """
        self.constrain_sum = constrain_sum
        self.constrain_positive = constrain_positive
        self.model_names: List[str] = []
        self.weights: Dict[str, float] = {}

    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y_true: np.ndarray,
    ) -> "ConstrainedCombination":
        """Fit constrained combination.

        Args:
            predictions: Dictionary mapping model names to predictions.
            y_true: True target values.

        Returns:
            self
        """
        self.model_names = list(predictions.keys())

        # Create design matrix
        X = np.column_stack([predictions[name] for name in self.model_names])
        n_models = X.shape[1]

        if self.constrain_sum and self.constrain_positive:
            # Use non-negative least squares with sum constraint
            # Solve min ||Xw - y||^2 s.t. w >= 0, sum(w) = 1
            from scipy.optimize import minimize

            def objective(w):
                return np.sum((X @ w - y_true) ** 2)

            constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
            bounds = [(0, None) for _ in range(n_models)]

            w0 = np.ones(n_models) / n_models
            result = minimize(
                objective,
                w0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
            )
            weights = result.x

        elif self.constrain_sum:
            # Constrained least squares with sum = 1
            from scipy.optimize import minimize

            def objective(w):
                return np.sum((X @ w - y_true) ** 2)

            constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]

            w0 = np.ones(n_models) / n_models
            result = minimize(objective, w0, method="SLSQP", constraints=constraints)
            weights = result.x

        else:
            # Unconstrained OLS
            weights = np.linalg.lstsq(X, y_true, rcond=None)[0]

        self.weights = dict(zip(self.model_names, weights))
        return self

    def predict(self, predictions: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine predictions using learned weights.

        Args:
            predictions: Dictionary mapping model names to predictions.

        Returns:
            Combined predictions.
        """
        result = np.zeros_like(predictions[self.model_names[0]])

        for name in self.model_names:
            result += self.weights[name] * predictions[name]

        return result

    def get_weights(self) -> Dict[str, float]:
        """Return combination weights.

        Returns:
            Dictionary mapping model names to weights.
        """
        return self.weights.copy()
