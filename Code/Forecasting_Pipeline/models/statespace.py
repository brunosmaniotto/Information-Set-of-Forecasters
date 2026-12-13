"""State Space Models.

UCM: Unobserved Components Model
LLT: Local Linear Trend Model
BSTS: Bayesian Structural Time Series (simplified)
MarkovSwitching: Markov-Switching Dynamic Regression
"""

from typing import Dict, List, Optional
import warnings

import numpy as np
from sklearn.preprocessing import StandardScaler

from .base import BaseForecaster, register_model


def _steps_ahead_predictions(fit_result, n_train: int, y_new: np.ndarray,
                             steps: int, exog_new: Optional[np.ndarray] = None) -> np.ndarray:
    """Forecasts made `steps` quarters ahead with parameters held fixed.

    The forecast for row i of the new block uses realized values only through
    row i - steps (rows before the block come from the training sample). With
    steps=1 this is ordinary one-step-ahead filtering. The realized values of
    the block are appended so the filter can be run, but each forecast is a
    dynamic prediction started `steps` quarters earlier, so later values never
    enter it.
    """
    y_new = np.asarray(y_new, dtype=float)
    kwargs = {"refit": False}
    if exog_new is not None:
        kwargs["exog"] = exog_new
    extended = fit_result.append(y_new, **kwargs)
    out = np.empty(len(y_new))
    for i in range(len(y_new)):
        t = n_train + i
        start = t - steps + 1
        if start < 1:
            raise ValueError("not enough history for a forecast this far ahead")
        pred = extended.predict(start=start, end=t, dynamic=0)
        out[i] = np.asarray(pred)[-1]
    return out


@register_model("ucm")
class UCM(BaseForecaster):
    """Unobserved Components Model.

    Decomposes time series into trend, stochastic cycle, and irregular components.
    Uses statsmodels UnobservedComponents.

    Key difference from LLT: UCM includes flexible level/trend/cycle components
    to test different structural specifications for expectations dynamics.

    Feature selection happens inside fit() using only training data.

    Supports one-step-ahead prediction with filtering when y_eval is provided.
    """

    def __init__(
        self,
        stochastic_level: bool = True,
        trend: bool = True,
        stochastic_trend: bool = False,
        damped_trend: bool = False,
        cycle: bool = True,
        stochastic_cycle: bool = True,
        cycle_period: int = 32,
        n_exog: int = 5,
        random_state: int = 42,
        **kwargs,
    ):
        """Initialize UCM.

        Args:
            stochastic_level: Whether level is stochastic (local level) or fixed.
            trend: Whether to include a trend component.
            stochastic_trend: Whether trend is stochastic (only if trend=True).
            damped_trend: Whether trend is damped (only if trend=True).
            cycle: Whether to include a cycle component.
            stochastic_cycle: Whether cycle is stochastic (only if cycle=True).
            cycle_period: Period of the cycle in quarters (default 32 = 8 years).
            n_exog: Number of exogenous variables.
            random_state: Random seed.
            **kwargs: Additional parameters.
        """
        super().__init__(
            random_state=random_state,
            stochastic_level=stochastic_level,
            trend=trend,
            stochastic_trend=stochastic_trend,
            damped_trend=damped_trend,
            cycle=cycle,
            stochastic_cycle=stochastic_cycle,
            cycle_period=cycle_period,
            n_exog=n_exog,
            **kwargs,
        )
        self.stochastic_level = stochastic_level
        self.trend = trend
        self.stochastic_trend = stochastic_trend if trend else False
        self.damped_trend = damped_trend if trend else False
        self.cycle = cycle
        self.stochastic_cycle = stochastic_cycle if cycle else False
        self.cycle_period = cycle_period
        self.n_exog = n_exog
        self.model = None
        self.model_fit = None
        self.scaler = StandardScaler()
        self.exog_indices = None
        self._fallback_used = False
        self.y_train_ = None
        self.params_ = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "UCM":
        """Fit UCM model.

        Two-stage feature selection (matching BSTS approach):
        1. Fit preliminary trend model to extract trend component
        2. Select features based on correlation with RESIDUALS (not y)
        This captures what features explain deviations from trend.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        self.feature_names = feature_names

        # Store training data for one-step-ahead prediction
        self.y_train_ = np.array(y)

        # Stage 1: Fit preliminary local linear trend to extract trend
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                prelim_model = UnobservedComponents(y, level='local linear trend')
                prelim_fit = prelim_model.fit(disp=False, maxiter=100)
                trend = prelim_fit.fittedvalues
            except Exception:
                # Fallback: use simple rolling mean as trend proxy
                from scipy.ndimage import uniform_filter1d
                trend = uniform_filter1d(y.astype(float), size=4, mode='nearest')

        residuals = y - trend

        # Stage 2: Select features based on correlation with RESIDUALS
        # This captures what features explain deviations from trend
        n_exog = min(self.n_exog, X.shape[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            correlations = np.array([
                abs(np.corrcoef(X[:, i], residuals)[0, 1]) if np.std(X[:, i]) > 1e-10 else 0
                for i in range(X.shape[1])
            ])
        correlations = np.nan_to_num(correlations, 0)
        self.exog_indices = np.argsort(correlations)[-n_exog:]

        exog = X[:, self.exog_indices]
        exog_scaled = self.scaler.fit_transform(exog)

        # Determine level specification based on parameters
        # statsmodels level options: 'local level', 'fixed intercept', 'deterministic constant',
        # 'local linear trend', 'smooth trend', 'random trend'
        if self.trend:
            if self.stochastic_level and self.stochastic_trend:
                level_spec = 'local linear trend'
            elif self.stochastic_level and not self.stochastic_trend:
                level_spec = 'smooth trend'  # stochastic level, deterministic trend
            elif not self.stochastic_level and self.stochastic_trend:
                level_spec = 'random trend'  # deterministic level, stochastic trend
            else:
                level_spec = 'deterministic trend'  # both deterministic
        else:
            level_spec = 'local level' if self.stochastic_level else 'fixed intercept'

        # Fit UCM with specified components
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model_kwargs = {
                    'endog': y,
                    'level': level_spec,
                    'exog': exog_scaled,
                }
                # Add cycle if requested
                if self.cycle:
                    model_kwargs['cycle'] = True
                    model_kwargs['stochastic_cycle'] = self.stochastic_cycle
                    # Note: damped_cycle not directly supported, cycle_period is
                    # model_kwargs['cycle_period_bounds'] can control cycle length

                # Add damped trend if requested (and trend is enabled)
                if self.trend and self.damped_trend:
                    model_kwargs['damped_trend'] = True

                self.model = UnobservedComponents(**model_kwargs)
                self.model_fit = self.model.fit(disp=False, maxiter=200)
                self._fallback_used = False
            except Exception:
                # Fallback to simpler local linear trend model
                self._fallback_used = True
                self.model = UnobservedComponents(
                    y,
                    level='local linear trend',
                    exog=exog_scaled,
                )
                self.model_fit = self.model.fit(disp=False, maxiter=100)

        # Store fitted parameters for filtering
        self.params_ = self.model_fit.params

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, y_eval: Optional[np.ndarray] = None,
                steps: int = 1) -> np.ndarray:
        """Generate predictions.

        Args:
            X: Feature matrix.
            y_eval: Actual target values for one-step-ahead filtering.
                   If provided, uses proper filtering. If None, uses forecast().

        Returns:
            Predictions.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        exog = X[:, self.exog_indices]
        exog_scaled = self.scaler.transform(exog)

        if y_eval is None:
            # Fallback: blind forecast (old behavior)
            return self._predict_forecast(exog_scaled)
        else:
            # Proper: one-step-ahead with filtering
            if steps > 1:
                return _steps_ahead_predictions(
                    self.model_fit, len(self.y_train_), y_eval, steps, exog_scaled)
            return self._predict_one_step_ahead(exog_scaled, y_eval)

    def _predict_forecast(self, exog_scaled: np.ndarray) -> np.ndarray:
        """Blind forecast - old behavior, kept for in-sample evaluation."""
        n_periods = len(exog_scaled)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast = self.model_fit.forecast(steps=n_periods, exog=exog_scaled)
        return np.array(forecast)

    def _predict_one_step_ahead(
        self, exog_scaled: np.ndarray, y_eval: np.ndarray
    ) -> np.ndarray:
        """One-step-ahead prediction with filtering.

        Uses append() to extend the model with new observations,
        keeping parameters fixed. This properly updates the state
        without re-estimating parameters.
        """
        try:
            # Try using append() method
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                extended = self.model_fit.append(
                    y_eval,
                    exog=exog_scaled,
                    refit=False,  # Critical: don't re-estimate parameters
                )

                # Get one-step-ahead predictions: E[y_t | y_1, ..., y_{t-1}]
                start = len(self.y_train_)
                end = start + len(y_eval) - 1
                predictions = extended.predict(start=start, end=end)

            return np.array(predictions)

        except Exception:
            # Fallback to forecast if append fails
            return self._predict_forecast(exog_scaled)


@register_model("llt")
class LocalLinearTrend(BaseForecaster):
    """Local Linear Trend Model.

    Simpler alternative to UCM: models level and slope without cycle component.
    Tests whether a random walk with drift captures expectation dynamics.

    Key difference from UCM:
    - LLT: level + slope only (no cycle)
    - UCM: level + slope + optional stochastic cycle

    This allows testing whether expectations have cyclical dynamics beyond trend.

    Feature selection happens inside fit() using only training data.

    Supports one-step-ahead prediction with filtering when y_eval is provided.
    """

    def __init__(
        self,
        damped: bool = False,
        initialization: str = 'approximate_diffuse',
        loglikelihood_burn: int = 0,
        n_exog: int = 5,
        random_state: int = 42,
        **kwargs,
    ):
        """Initialize Local Linear Trend.

        Args:
            damped: Whether trend is damped (mean-reverting).
            initialization: State initialization method
                ('approximate_diffuse' or 'stationary').
            loglikelihood_burn: Number of initial periods to skip in likelihood.
            n_exog: Number of exogenous variables.
            random_state: Random seed.
            **kwargs: Additional parameters.
        """
        super().__init__(
            random_state=random_state,
            damped=damped,
            initialization=initialization,
            loglikelihood_burn=loglikelihood_burn,
            n_exog=n_exog,
            **kwargs,
        )
        self.damped = damped
        self.initialization = initialization
        self.loglikelihood_burn = loglikelihood_burn
        self.n_exog = n_exog
        self.model = None
        self.model_fit = None
        self.scaler = StandardScaler()
        self.exog_indices = None
        self._fallback_used = False
        self.y_train_ = None
        self.params_ = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "LocalLinearTrend":
        """Fit Local Linear Trend model.

        Two-stage feature selection (matching BSTS approach):
        1. Fit preliminary trend model to extract trend component
        2. Select features based on correlation with RESIDUALS (not y)
        This captures what features explain deviations from trend.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        from statsmodels.tsa.statespace.structural import UnobservedComponents

        self.feature_names = feature_names

        # Store training data for one-step-ahead prediction
        self.y_train_ = np.array(y)

        # Stage 1: Fit preliminary local linear trend to extract trend
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                prelim_model = UnobservedComponents(y, level='local linear trend')
                prelim_fit = prelim_model.fit(disp=False, maxiter=100)
                trend = prelim_fit.fittedvalues
            except Exception:
                # Fallback: use simple rolling mean as trend proxy
                from scipy.ndimage import uniform_filter1d
                trend = uniform_filter1d(y.astype(float), size=4, mode='nearest')

        residuals = y - trend

        # Stage 2: Select features based on correlation with RESIDUALS
        # This captures what features explain deviations from trend
        n_exog = min(self.n_exog, X.shape[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            correlations = np.array([
                abs(np.corrcoef(X[:, i], residuals)[0, 1]) if np.std(X[:, i]) > 1e-10 else 0
                for i in range(X.shape[1])
            ])
        correlations = np.nan_to_num(correlations, 0)
        self.exog_indices = np.argsort(correlations)[-n_exog:]

        exog = X[:, self.exog_indices]
        exog_scaled = self.scaler.fit_transform(exog)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                # LLT: level + slope, NO cycle (unlike UCM)
                # Use smooth trend if damped, else local linear trend
                level_spec = 'smooth trend' if self.damped else 'local linear trend'

                self.model = UnobservedComponents(
                    y,
                    level=level_spec,
                    exog=exog_scaled,
                    initialization_method=self.initialization,
                    loglikelihood_burn=self.loglikelihood_burn,
                )
                self.model_fit = self.model.fit(disp=False, maxiter=200)
                self._fallback_used = False
            except Exception:
                # Fallback to local level (no slope)
                self._fallback_used = True
                self.model = UnobservedComponents(
                    y,
                    level='local level',
                    exog=exog_scaled,
                )
                self.model_fit = self.model.fit(disp=False, maxiter=100)

        # Store fitted parameters for filtering
        self.params_ = self.model_fit.params

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, y_eval: Optional[np.ndarray] = None,
                steps: int = 1) -> np.ndarray:
        """Generate predictions.

        Args:
            X: Feature matrix.
            y_eval: Actual target values for one-step-ahead filtering.
                   If provided, uses proper filtering. If None, uses forecast().

        Returns:
            Predictions.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        exog = X[:, self.exog_indices]
        exog_scaled = self.scaler.transform(exog)

        if y_eval is None:
            # Fallback: blind forecast (old behavior)
            return self._predict_forecast(exog_scaled)
        else:
            # Proper: one-step-ahead with filtering
            if steps > 1:
                return _steps_ahead_predictions(
                    self.model_fit, len(self.y_train_), y_eval, steps, exog_scaled)
            return self._predict_one_step_ahead(exog_scaled, y_eval)

    def _predict_forecast(self, exog_scaled: np.ndarray) -> np.ndarray:
        """Blind forecast - old behavior, kept for in-sample evaluation."""
        n_periods = len(exog_scaled)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            forecast = self.model_fit.forecast(steps=n_periods, exog=exog_scaled)
        return np.array(forecast)

    def _predict_one_step_ahead(
        self, exog_scaled: np.ndarray, y_eval: np.ndarray
    ) -> np.ndarray:
        """One-step-ahead prediction with filtering.

        Uses append() to extend the model with new observations,
        keeping parameters fixed. This properly updates the state
        without re-estimating parameters.
        """
        try:
            # Try using append() method
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                extended = self.model_fit.append(
                    y_eval,
                    exog=exog_scaled,
                    refit=False,  # Critical: don't re-estimate parameters
                )

                # Get one-step-ahead predictions: E[y_t | y_1, ..., y_{t-1}]
                start = len(self.y_train_)
                end = start + len(y_eval) - 1
                predictions = extended.predict(start=start, end=end)

            return np.array(predictions)

        except Exception:
            # Fallback to forecast if append fails
            return self._predict_forecast(exog_scaled)


@register_model("bsts")
class BSTS(BaseForecaster):
    """Bayesian Structural Time Series (Two-Stage Approximation).

    NOTE: This is a two-stage approximation, not true BSTS (Scott & Varian 2014).

    Two-stage approach:
    1. Fit Local Linear Trend model to extract trend component
    2. Fit BayesianRidge on residuals for regression component

    Limitation: Does not propagate uncertainty from trend estimation into
    regression coefficients. For true BSTS with joint estimation, consider
    PyMC, Stan, or the orbit-ml package.

    Feature selection happens inside fit() using only training data (on residuals).

    Supports one-step-ahead prediction with filtering when y_eval is provided.
    """

    def __init__(
        self,
        n_features: int = 5,
        random_state: int = 42,
        **kwargs,
    ):
        """Initialize BSTS (two-stage approximation).

        Args:
            n_features: Maximum number of features for regression component.
            random_state: Random seed.
            **kwargs: Additional parameters.
        """
        super().__init__(
            random_state=random_state,
            n_features=n_features,
            **kwargs,
        )
        self.n_features = n_features
        self.trend_model = None
        self.trend_fit = None
        self.reg_model = None
        self.scaler = StandardScaler()
        self.feature_indices = None
        self._fallback_used = False
        self.y_train_ = None
        self.params_ = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "BSTS":
        """Fit two-stage BSTS model.

        Stage 1: Local Linear Trend on y → extract trend, compute residuals
        Stage 2: BayesianRidge on residuals using top-k correlated features

        Feature selection uses correlation with residuals (not y) to capture
        what features explain deviations from trend.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        from statsmodels.tsa.statespace.structural import UnobservedComponents
        from sklearn.linear_model import BayesianRidge

        self.feature_names = feature_names

        # Store training data for one-step-ahead prediction
        self.y_train_ = np.array(y)

        # Stage 1: Fit Local Linear Trend to extract trend
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                self.trend_model = UnobservedComponents(y, level='local linear trend')
                self.trend_fit = self.trend_model.fit(disp=False, maxiter=200)
                self._fallback_used = False
            except Exception:
                # Fallback to simpler local level model
                self.trend_model = UnobservedComponents(y, level='local level')
                self.trend_fit = self.trend_model.fit(disp=False, maxiter=100)
                self._fallback_used = True

        # Store fitted parameters for filtering
        self.params_ = self.trend_fit.params

        trend = self.trend_fit.fittedvalues
        residuals = y - trend

        # Stage 2: Select features using correlation with RESIDUALS
        # This captures what features explain deviations from trend
        # Suppress warnings from corrcoef when features have near-zero variance
        n_feat = min(self.n_features, X.shape[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            correlations = np.array([
                abs(np.corrcoef(X[:, i], residuals)[0, 1]) if np.std(X[:, i]) > 1e-10 else 0
                for i in range(X.shape[1])
            ])
        correlations = np.nan_to_num(correlations, 0)
        self.feature_indices = np.argsort(correlations)[-n_feat:]

        X_sel = X[:, self.feature_indices]
        X_scaled = self.scaler.fit_transform(X_sel)

        # BayesianRidge provides regularization similar to spike-and-slab
        # Note: sklearn >= 1.3 uses max_iter instead of n_iter
        self.reg_model = BayesianRidge(
            compute_score=True,
            max_iter=300,
        )
        self.reg_model.fit(X_scaled, residuals)

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray, y_eval: Optional[np.ndarray] = None,
                steps: int = 1) -> np.ndarray:
        """Generate predictions.

        Args:
            X: Feature matrix.
            y_eval: Actual target values for one-step-ahead filtering of trend.
                   If provided, uses proper filtering. If None, uses forecast().

        Returns:
            Predictions.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        # Get regression component (doesn't need filtering)
        X_sel = X[:, self.feature_indices]
        X_scaled = self.scaler.transform(X_sel)
        reg_forecast = self.reg_model.predict(X_scaled)

        if y_eval is None:
            # Fallback: blind trend forecast (old behavior)
            trend_forecast = self._predict_trend_forecast(len(X))
        else:
            # Proper: one-step-ahead trend with filtering
            if steps > 1:
                trend_forecast = _steps_ahead_predictions(
                    self.trend_fit, len(self.y_train_), y_eval - reg_forecast, steps)
            else:
                trend_forecast = self._predict_trend_one_step_ahead(y_eval, reg_forecast)

        return trend_forecast + reg_forecast

    def _predict_trend_forecast(self, n_periods: int) -> np.ndarray:
        """Blind trend forecast - old behavior."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            trend_forecast = self.trend_fit.forecast(steps=n_periods)
        return np.array(trend_forecast)

    def _predict_trend_one_step_ahead(
        self, y_eval: np.ndarray, reg_forecast: np.ndarray
    ) -> np.ndarray:
        """One-step-ahead trend prediction with filtering.

        For BSTS, we filter on residuals (y - regression) to update trend state.
        """
        try:
            # Compute residuals for filtering: y - regression
            # Note: We use predicted regression component since we don't
            # have access to the "true" regression values
            y_for_trend = y_eval - reg_forecast

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                extended = self.trend_fit.append(
                    y_for_trend,
                    refit=False,  # Critical: don't re-estimate parameters
                )

                # Get one-step-ahead predictions
                start = len(self.y_train_)
                end = start + len(y_eval) - 1
                trend_predictions = extended.predict(start=start, end=end)

            return np.array(trend_predictions)

        except Exception:
            # Fallback to forecast if append fails
            return self._predict_trend_forecast(len(y_eval))

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Return feature importances based on coefficients."""
        if not self.is_fitted or self.feature_names is None:
            return None

        importance = np.abs(self.reg_model.coef_)
        selected_names = [self.feature_names[i] for i in self.feature_indices]
        return dict(zip(selected_names, importance))


@register_model("markov_switching")
class MarkovSwitching(BaseForecaster):
    """Markov-Switching Dynamic Regression.

    Allows coefficients to switch between regimes based on latent Markov chain.
    Uses statsmodels MarkovRegression.

    Fallback strategy when MarkovRegression fails to converge:
    - Regime detection based on rolling volatility of the target
    - High volatility regime (regime=1) vs low volatility regime (regime=0)
    - Separate Ridge regression fitted for each regime
    - Current regime assigned based on most recent volatility

    Feature selection happens inside fit() using only training data.
    """

    def __init__(
        self,
        n_regimes: int = 2,
        n_exog: int = 5,
        switching_variance: bool = True,
        volatility_window: int = 4,
        clip_predictions: bool = True,
        clip_range: tuple = (-10.0, 25.0),
        random_state: int = 42,
        **kwargs,
    ):
        """Initialize Markov-Switching model.

        Args:
            n_regimes: Number of regimes.
            n_exog: Number of exogenous variables.
            switching_variance: Whether variance switches across regimes.
            volatility_window: Window size for rolling volatility in fallback.
            clip_predictions: Whether to clip predictions to prevent outliers.
            clip_range: (min, max) bounds for clipping predictions.
            random_state: Random seed.
            **kwargs: Additional parameters.
        """
        super().__init__(
            random_state=random_state,
            n_regimes=n_regimes,
            n_exog=n_exog,
            switching_variance=switching_variance,
            volatility_window=volatility_window,
            clip_predictions=clip_predictions,
            clip_range=clip_range,
            **kwargs,
        )
        self.n_regimes = n_regimes
        self.n_exog = n_exog
        self.switching_variance = switching_variance
        self.volatility_window = volatility_window
        self.clip_predictions = clip_predictions
        self.clip_range = clip_range
        self.model = None
        self.model_fit = None
        self.scaler = StandardScaler()
        self.exog_indices = None
        self._current_regime = None
        self._fallback_used = False
        self._fallback_threshold = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "MarkovSwitching":
        """Fit Markov-Switching model.

        Feature selection happens here using only training data to avoid leakage.

        Args:
            X: Feature matrix.
            y: Target vector.
            feature_names: Optional feature names.

        Returns:
            self
        """
        from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

        self.feature_names = feature_names

        # Select top correlated features (using only training data)
        # Suppress warnings from corrcoef when features have near-zero variance
        n_exog = min(self.n_exog, X.shape[1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            correlations = np.array([
                abs(np.corrcoef(X[:, i], y)[0, 1]) if np.std(X[:, i]) > 1e-10 else 0
                for i in range(X.shape[1])
            ])
        correlations = np.nan_to_num(correlations, 0)
        self.exog_indices = np.argsort(correlations)[-n_exog:]

        exog = X[:, self.exog_indices]
        exog_scaled = self.scaler.fit_transform(exog)
        self._y_train = np.asarray(y, dtype=float)
        self._exog_train = exog_scaled

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                self.model = MarkovRegression(
                    y,
                    k_regimes=self.n_regimes,
                    exog=exog_scaled,
                    switching_variance=self.switching_variance,
                )
                self.model_fit = self.model.fit(disp=False, maxiter=200)

                # Get current regime from smoothed probabilities
                smoothed_probs = self.model_fit.smoothed_marginal_probabilities
                self._current_regime = np.argmax(smoothed_probs[-1, :])
                self._fallback_used = False

            except Exception:
                # Fallback to volatility-based regime detection
                self._fallback_fit(y, exog_scaled)

        self.is_fitted = True
        return self

    def _fallback_fit(self, y: np.ndarray, exog_scaled: np.ndarray):
        """Fallback fitting using volatility-based regime detection.

        Regime detection:
        - Compute rolling absolute changes in y (volatility proxy)
        - Regime 1 = high volatility (above median), Regime 0 = low volatility
        - Fit separate Ridge regression for each regime

        The threshold and final regime are stored for prediction.
        """
        from sklearn.linear_model import Ridge

        self._fallback_used = True
        self.model_fit = None

        # Compute rolling volatility (absolute changes)
        vol = np.abs(np.diff(y))
        # Rolling mean with specified window
        kernel = np.ones(self.volatility_window) / self.volatility_window
        vol_ma = np.convolve(vol, kernel, mode='same')

        # Threshold: median volatility
        self._fallback_threshold = np.median(vol_ma)

        # Assign regimes: 1 = high volatility, 0 = low volatility
        regimes = (vol_ma > self._fallback_threshold).astype(int)
        regimes = np.concatenate([[regimes[0]], regimes])  # Align length with y

        # Fit separate Ridge models for each regime
        self._regime_models = []
        for r in range(2):
            mask = regimes == r
            model = Ridge(alpha=1.0, random_state=self.random_state)
            if mask.sum() >= 5:
                model.fit(exog_scaled[mask], y[mask])
            else:
                # Not enough samples in regime, fit on all data
                model.fit(exog_scaled, y)
            self._regime_models.append(model)

        # Current regime based on most recent volatility
        self._current_regime = regimes[-1]
        self._regime_history = regimes

    def _regime_parameters(self):
        """Regime intercepts and slopes read by name from the fitted model.

        statsmodels orders MarkovRegression parameters as transition
        probabilities, then regime constants, then slopes, then variances, so
        positions cannot be used. Returns (const[r], beta[r, j]).
        """
        names = list(self.model_fit.model.param_names)
        values = np.asarray(self.model_fit.params, dtype=float)
        lookup = dict(zip(names, values))
        k = self.n_regimes
        n_exog = len(self.exog_indices)
        const = np.array([
            lookup[f"const[{r}]"] if f"const[{r}]" in lookup else lookup["const"]
            for r in range(k)
        ])
        beta = np.zeros((k, n_exog))
        for j in range(n_exog):
            for r in range(k):
                key = f"x{j + 1}[{r}]"
                beta[r, j] = lookup[key] if key in lookup else lookup[f"x{j + 1}"]
        return const, beta

    def _transition_matrix(self) -> np.ndarray:
        """P[i, j] = Pr(regime i at t | regime j at t-1)."""
        return np.asarray(self.model_fit.regime_transition)[:, :, 0]

    def predict(self, X: np.ndarray, y_eval: Optional[np.ndarray] = None,
                steps: int = 1) -> np.ndarray:
        """Generate predictions.

        The forecast is the probability-weighted average of the regime
        regressions. Without y_eval the regime probabilities are projected
        forward from the end of the training sample with the transition
        matrix (row k is a k-step-ahead forecast). With y_eval the Hamilton
        filter is run over the new rows with parameters held fixed, and the
        forecast for each row uses realized values only through `steps`
        quarters earlier.

        Args:
            X: Feature matrix for consecutive quarters after the training sample.
            y_eval: Realized target over those quarters (optional).
            steps: Forecast horizon in quarters when y_eval is given.

        Returns:
            Predictions (clipped to a reasonable range if clip_predictions).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting")

        exog = X[:, self.exog_indices]
        exog_scaled = self.scaler.transform(exog)
        n_periods = len(X)

        if self.model_fit is not None:
            const, beta = self._regime_parameters()
            P = self._transition_matrix()
            regime_means = const[None, :] + exog_scaled @ beta.T  # (n, k)
            filtered_train = np.asarray(self.model_fit.filtered_marginal_probabilities)
            probs = np.zeros((n_periods, self.n_regimes))
            if y_eval is None:
                p = filtered_train[-1]
                for i in range(n_periods):
                    p = P @ p
                    probs[i] = p
            else:
                from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
                y_all = np.concatenate([self._y_train, np.asarray(y_eval, dtype=float)])
                exog_all = np.vstack([self._exog_train, exog_scaled])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    extended = MarkovRegression(
                        y_all,
                        k_regimes=self.n_regimes,
                        exog=exog_all,
                        switching_variance=self.switching_variance,
                    ).filter(np.asarray(self.model_fit.params))
                filtered = np.asarray(extended.filtered_marginal_probabilities)
                Pk = np.linalg.matrix_power(P, steps)
                n_train = len(self._y_train)
                for i in range(n_periods):
                    probs[i] = Pk @ filtered[n_train + i - steps]
            predictions = np.sum(probs * regime_means, axis=1)
        else:
            # Use fallback Ridge model for current regime
            predictions = self._regime_models[self._current_regime].predict(exog_scaled)

        # Clip predictions to prevent numerical instability from producing outliers
        if self.clip_predictions:
            predictions = np.clip(predictions, self.clip_range[0], self.clip_range[1])

        return predictions

    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Return feature importance based on coefficients."""
        if not self.is_fitted or self.feature_names is None:
            return None

        try:
            if self.model_fit is not None:
                _, beta = self._regime_parameters()
                importance = np.abs(beta).mean(axis=0)
            else:
                # Use current regime's coefficients
                importance = np.abs(self._regime_models[self._current_regime].coef_)

            selected_names = [self.feature_names[i] for i in self.exog_indices]
            return dict(zip(selected_names, importance))
        except Exception:
            return None
