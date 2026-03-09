"""Meta-Learning Ensemble Methods.

BMA (Bayesian Model Averaging) and Stacking.
"""

from typing import Dict, List, Optional

import numpy as np



class BayesianModelAveraging:
    """Bayesian Model Averaging (BMA).

    Weights models using approximate posterior probabilities based on
    out-of-sample performance (BIC-like weighting).
    Uses out-of-fold predictions for BIC computation to avoid overfitting.
    """

    def __init__(self, use_aic: bool = False):
        """Initialize BMA.

        Args:
            use_aic: If True, use AIC-like weighting; else use BIC-like.
        """
        self.use_aic = use_aic
        self.model_names: List[str] = []
        self.weights: Dict[str, float] = {}
        self.log_likelihoods: Dict[str, float] = {}

    def fit(
        self,
        predictions: Dict[str, np.ndarray],
        y_true: np.ndarray,
        oof_predictions: Optional[Dict[str, np.ndarray]] = None,
        cv_rmse_scores: Optional[Dict[str, float]] = None,
    ) -> "BayesianModelAveraging":
        """Fit BMA by computing posterior weights.

        Args:
            predictions: Dictionary mapping model names to tuning predictions.
            y_true: True target values.
            oof_predictions: Optional dict of out-of-fold predictions.
                If provided, uses these for BIC computation instead of tuning predictions.
            cv_rmse_scores: Optional dict of cross-validated RMSE scores.
                Used as fallback when OOF predictions are unavailable.

        Returns:
            self
        """
        self.model_names = list(predictions.keys())
        n = len(y_true)

        # Compute log-likelihood (assuming Gaussian errors)
        # Priority: OOF predictions > cv_rmse scores > in-sample tuning predictions
        log_liks = {}
        for name in self.model_names:
            # 1. OOF predictions (best: cross-validated prediction errors)
            if oof_predictions is not None and name in oof_predictions and oof_predictions[name] is not None:
                preds = oof_predictions[name]
                valid_mask = ~np.isnan(preds)
                if valid_mask.sum() >= 10:
                    y_subset = y_true[valid_mask]
                    preds_subset = preds[valid_mask]
                    mse = np.mean((y_subset - preds_subset) ** 2)
                    log_liks[name] = -len(y_subset) / 2 * np.log(mse + 1e-10)
                    continue

            # 2. CV RMSE scores (good: cross-validated, avoids in-sample overfit)
            if cv_rmse_scores is not None and name in cv_rmse_scores and cv_rmse_scores[name] is not None:
                mse = cv_rmse_scores[name] ** 2
                log_liks[name] = -n / 2 * np.log(mse + 1e-10)
                continue

            # 3. In-sample tuning predictions (last resort)
            preds_subset = predictions[name]
            mse = np.mean((y_true - preds_subset) ** 2)
            log_liks[name] = -n / 2 * np.log(mse + 1e-10)

        self.log_likelihoods = log_liks

        # Compute weights using softmax
        # Subtract max for numerical stability
        max_ll = max(log_liks.values())
        exp_ll = {name: np.exp(ll - max_ll) for name, ll in log_liks.items()}
        total = sum(exp_ll.values())
        self.weights = {name: w / total for name, w in exp_ll.items()}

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
        """Return posterior weights.

        Returns:
            Dictionary mapping model names to weights.
        """
        return self.weights.copy()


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
