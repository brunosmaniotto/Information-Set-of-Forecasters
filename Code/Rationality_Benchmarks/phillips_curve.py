"""Phillips Curve BMA Benchmark.

Bayesian Model Average over 6 Phillips Curve specifications to represent
"structural macro rationality" - what a macroeconomist using the PC
framework would forecast.

Specifications:
| ID  | Slack Measure          | Inflation      |
|-----|------------------------|----------------|
| PC1 | Unemployment gap       | Headline CPI   |
| PC2 | Unemployment gap       | Core CPI       |
| PC3 | Output gap (CBO)       | Headline CPI   |
| PC4 | Output gap (CBO)       | Core PCE       |
| PC5 | Labor tightness (V/U)  | Headline CPI   |
| PC6 | Capacity utilization   | Core CPI       |

Usage:
    pc_bma = PhillipsCurveBMA(horizon_quarters=4)
    pc_bma.fit(df, slack_df, inflation_df)
    forecast = pc_bma.predict(df, slack_df, inflation_df)
    weights = pc_bma.get_weights()
"""

import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .config import PC_MIN_OBS, PC_SPECIFICATIONS, RANDOM_SEED

logger = logging.getLogger(__name__)


def construct_slack_measures(df: pd.DataFrame) -> pd.DataFrame:
    """Construct slack/gap measures for Phillips Curve.

    Parameters
    ----------
    df : pd.DataFrame
        Main data with macro variables

    Returns
    -------
    pd.DataFrame
        DataFrame with slack measures
    """
    slack_df = pd.DataFrame(index=df.index)

    # 1. Unemployment gap: check if pre-computed, else compute from unrate/nairu
    if 'unemployment_gap' in df.columns:
        # Use pre-computed unemployment gap directly
        slack_df['unemployment_gap'] = df['unemployment_gap']
    else:
        # Try to compute from unemployment rate and natural rate
        # Support both 'unemployment_rate' and 'unrate' column names
        urate_col = None
        if 'unemployment_rate' in df.columns:
            urate_col = 'unemployment_rate'
        elif 'unrate' in df.columns:
            urate_col = 'unrate'

        if urate_col is not None:
            if 'natural_rate' in df.columns:
                slack_df['unemployment_gap'] = df[urate_col] - df['natural_rate']
            elif 'nairu' in df.columns:
                slack_df['unemployment_gap'] = df[urate_col] - df['nairu']
            elif 'cbo_nru' in df.columns:
                slack_df['unemployment_gap'] = df[urate_col] - df['cbo_nru']
            else:
                # Fallback: demean
                slack_df['unemployment_gap'] = df[urate_col] - df[urate_col].mean()

    # 2. Output gap - check for pre-computed columns
    if 'output_gap' in df.columns:
        slack_df['output_gap'] = df['output_gap']
    elif 'output_gap_growth' in df.columns:
        # Use output gap growth as proxy
        slack_df['output_gap'] = df['output_gap_growth']
    else:
        # Look for any output_gap-like column
        output_gap_cols = [c for c in df.columns if 'output_gap' in c.lower()]
        if output_gap_cols:
            slack_df['output_gap'] = df[output_gap_cols[0]]
        elif 'gdp_growth' in df.columns:
            # Proxy: deviation from rolling mean
            slack_df['output_gap'] = df['gdp_growth'] - df['gdp_growth'].rolling(20, min_periods=4).mean()
        elif 'unemployment_gap' in slack_df.columns:
            # Okun's law proxy
            slack_df['output_gap'] = -2.0 * slack_df['unemployment_gap']

    # 3. Labor tightness
    # JOLTS V/U ratio only available from 2000. Use Help Wanted Index for pre-2000.
    # Conference Board Help Wanted Index (FRED: LMJVTTUVUSM647S) available from 1951.
    labor_tightness = pd.Series(index=df.index, dtype=float)

    # Check for pre-computed labor tightness
    if 'labor_tightness' in df.columns:
        labor_tightness = df['labor_tightness']
    else:
        # Get unemployment rate column
        urate_col = None
        if 'unemployment_rate' in df.columns:
            urate_col = 'unemployment_rate'
        elif 'unrate' in df.columns:
            urate_col = 'unrate'

        # Try JOLTS V/U first (post-2000)
        if 'jolts_openings' in df.columns and urate_col is not None:
            vu_ratio = df['jolts_openings'] / df[urate_col].clip(lower=0.1)
            jolts_tightness = np.log(vu_ratio) - np.log(vu_ratio).mean()
            labor_tightness = labor_tightness.fillna(jolts_tightness)

        # Use Help Wanted Index for pre-2000 (or as fallback)
        hwi_cols = [c for c in df.columns if 'help_wanted' in c.lower() or 'hwi' in c.lower()]
        if hwi_cols:
            hwi = df[hwi_cols[0]]
            hwi_tightness = np.log(hwi.clip(lower=1)) - np.log(hwi.clip(lower=1)).mean()
            # Fill gaps (pre-2000) with HWI
            labor_tightness = labor_tightness.fillna(hwi_tightness)

        # Final fallback: inverted unemployment gap
        if labor_tightness.isna().all() and 'unemployment_gap' in slack_df.columns:
            labor_tightness = -slack_df['unemployment_gap']

    if not labor_tightness.isna().all():
        slack_df['labor_tightness'] = labor_tightness

    # 4. Capacity utilization gap
    if 'capacity_gap' in df.columns:
        slack_df['capacity_gap'] = df['capacity_gap']
    elif 'capacity_utilization' in df.columns:
        slack_df['capacity_gap'] = df['capacity_utilization'] - df['capacity_utilization'].mean()
    elif 'output_gap' in slack_df.columns:
        slack_df['capacity_gap'] = slack_df['output_gap'] * 0.5

    return slack_df


def get_inflation_measures(df: pd.DataFrame) -> pd.DataFrame:
    """Extract inflation measures for Phillips Curve.

    Parameters
    ----------
    df : pd.DataFrame
        Main data

    Returns
    -------
    pd.DataFrame
        DataFrame with inflation measures
    """
    inflation_df = pd.DataFrame(index=df.index)

    # Look for standard inflation columns
    inflation_cols = [
        'cpi_headline_yoy', 'cpi_core_yoy',
        'pce_headline_yoy', 'pce_core_yoy',
        'cpi_yoy', 'pce_yoy'
    ]

    for col in inflation_cols:
        if col in df.columns:
            inflation_df[col] = df[col]

    # Also check for alternative naming
    for col in df.columns:
        if 'inflation' in col.lower() and col not in inflation_df.columns:
            inflation_df[col] = df[col]

    return inflation_df


class PhillipsCurveBMA:
    """Phillips Curve with Bayesian Model Averaging.

    Combines 6 backward-looking PC specifications using BIC-based weights.
    Represents structural macro rationality.

    Parameters
    ----------
    specifications : list, optional
        List of PC specification keys (default: all 6 specs)
    horizon_quarters : int
        Forecast horizon in quarters (default: 4)
    min_obs : int
        Minimum observations required (default: 20)
    """

    def __init__(
        self,
        specifications: List[str] = None,
        horizon_quarters: int = 4,
        min_obs: int = PC_MIN_OBS
    ):
        if specifications is None:
            specifications = list(PC_SPECIFICATIONS.keys())

        self.specifications = [s for s in specifications if s in PC_SPECIFICATIONS]
        self.horizon_quarters = horizon_quarters
        self.min_obs = min_obs

        # Fitted state
        self.models_: Dict[str, Dict] = {}
        self.bma_weights_: Optional[Dict[str, float]] = None
        self.is_fitted_: bool = False

    def fit(
        self,
        df: pd.DataFrame,
        slack_df: pd.DataFrame = None,
        inflation_df: pd.DataFrame = None
    ) -> 'PhillipsCurveBMA':
        """Fit Phillips Curve models for all specifications.

        Parameters
        ----------
        df : pd.DataFrame
            Main data with all variables
        slack_df : pd.DataFrame, optional
            Pre-computed slack measures
        inflation_df : pd.DataFrame, optional
            Pre-computed inflation measures

        Returns
        -------
        self
        """
        # Compute auxiliary dataframes if not provided
        if slack_df is None:
            slack_df = construct_slack_measures(df)
        if inflation_df is None:
            inflation_df = get_inflation_measures(df)

        logger.info(f"Fitting {len(self.specifications)} PC specifications")

        # Estimate each specification
        for spec_id in self.specifications:
            spec = PC_SPECIFICATIONS[spec_id]

            try:
                result = self._fit_single_spec(spec_id, spec, slack_df, inflation_df)
                if result is not None:
                    self.models_[spec_id] = result
                    logger.debug(f"  {spec_id}: R²={result['rsquared']:.4f}, BIC={result['bic']:.1f}")

            except Exception as e:
                logger.warning(f"  {spec_id} failed: {e}")
                continue

        # Compute BMA weights
        if self.models_:
            self._compute_bma_weights()
            self.is_fitted_ = True
            logger.info(f"Fitted {len(self.models_)} specifications successfully")
        else:
            logger.error("No specifications could be fitted")

        return self

    def _fit_single_spec(
        self,
        spec_id: str,
        spec: Dict,
        slack_df: pd.DataFrame,
        inflation_df: pd.DataFrame
    ) -> Optional[Dict]:
        """Fit a single PC specification."""

        # Check data availability
        if spec['slack'] not in slack_df.columns:
            return None
        if spec['inflation'] not in inflation_df.columns:
            return None

        slack = slack_df[spec['slack']]
        inflation = inflation_df[spec['inflation']]

        # Build design matrix: lagged inflation (2 lags) + slack
        X = pd.concat([
            inflation.shift(1).rename('pi_lag1'),
            inflation.shift(2).rename('pi_lag2'),
            slack.shift(1).rename('slack')
        ], axis=1).dropna()

        # Target: inflation h periods ahead
        y = inflation.shift(-self.horizon_quarters).loc[X.index]
        mask = ~y.isna()
        X = X.loc[mask]
        y = y.loc[mask]

        if len(y) < self.min_obs:
            return None

        # Fit OLS
        X_const = sm.add_constant(X)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sm.OLS(y, X_const).fit()

        return {
            'model': model,
            'bic': model.bic,
            'rsquared': model.rsquared,
            'nobs': int(model.nobs),
            'params': dict(model.params),
            'spec': spec,
            'valid_index': X.index,
        }

    def _compute_bma_weights(self) -> None:
        """Compute BIC-based BMA weights."""
        bics = np.array([m['bic'] for m in self.models_.values()])
        min_bic = bics.min()

        # Log weights: w_i ∝ exp(-0.5 * (BIC_i - min_BIC))
        log_weights = -0.5 * (bics - min_bic)
        weights = np.exp(log_weights - log_weights.max())
        weights = weights / weights.sum()

        self.bma_weights_ = dict(zip(self.models_.keys(), weights))

    def predict(
        self,
        df: pd.DataFrame,
        slack_df: pd.DataFrame = None,
        inflation_df: pd.DataFrame = None
    ) -> pd.Series:
        """Generate BMA ensemble predictions.

        Parameters
        ----------
        df : pd.DataFrame
            Data for prediction

        Returns
        -------
        pd.Series
            BMA-weighted predictions
        """
        if not self.is_fitted_:
            raise ValueError("Model not fitted. Call fit() first.")

        # Compute auxiliary dataframes if not provided
        if slack_df is None:
            slack_df = construct_slack_measures(df)
        if inflation_df is None:
            inflation_df = get_inflation_measures(df)

        predictions = []
        weights = []
        indices = []

        for spec_id, model_info in self.models_.items():
            spec = model_info['spec']
            model = model_info['model']

            try:
                pred, idx = self._predict_single_spec(spec, model, slack_df, inflation_df)
                if pred is not None:
                    predictions.append(pred)
                    weights.append(self.bma_weights_[spec_id])
                    indices.append(idx)

            except Exception:
                continue

        if not predictions:
            raise ValueError("No predictions could be generated")

        # Align predictions to common index
        common_idx = indices[0]
        for idx in indices[1:]:
            common_idx = common_idx.intersection(idx)

        aligned = np.array([
            predictions[i][indices[i].isin(common_idx)].values
            for i in range(len(predictions))
        ])

        weights = np.array(weights)
        weights = weights / weights.sum()

        ensemble = np.average(aligned, axis=0, weights=weights)

        return pd.Series(ensemble, index=common_idx, name='pc_bma_forecast')

    def _predict_single_spec(
        self,
        spec: Dict,
        model: Any,
        slack_df: pd.DataFrame,
        inflation_df: pd.DataFrame
    ) -> Tuple[Optional[pd.Series], Optional[pd.Index]]:
        """Generate prediction for a single specification."""

        if spec['slack'] not in slack_df.columns:
            return None, None
        if spec['inflation'] not in inflation_df.columns:
            return None, None

        slack = slack_df[spec['slack']]
        inflation = inflation_df[spec['inflation']]

        # Build design matrix (same structure as fit)
        X = pd.concat([
            inflation.shift(1).rename('pi_lag1'),
            inflation.shift(2).rename('pi_lag2'),
            slack.shift(1).rename('slack')
        ], axis=1).dropna()

        X_const = sm.add_constant(X)
        pred = model.predict(X_const)

        return pd.Series(pred, index=X.index), X.index

    def get_weights(self) -> Dict[str, float]:
        """Return BMA weights."""
        if self.bma_weights_ is None:
            return {}
        return self.bma_weights_.copy()

    def get_spec_results(self) -> Dict[str, Dict]:
        """Return detailed results for each specification."""
        results = {}
        for spec_id, model_info in self.models_.items():
            results[spec_id] = {
                'description': model_info['spec']['description'],
                'bic': model_info['bic'],
                'rsquared': model_info['rsquared'],
                'nobs': model_info['nobs'],
                'weight': self.bma_weights_.get(spec_id, 0),
                'params': model_info['params'],
            }
        return results

    def summary(self) -> str:
        """Return summary of fitted model."""
        if not self.is_fitted_:
            return "Model not fitted"

        lines = [
            "Phillips Curve BMA Summary",
            "=" * 50,
            f"Horizon: {self.horizon_quarters} quarters",
            f"Specifications fitted: {len(self.models_)}",
            "",
            "Specification Weights:",
        ]

        for spec_id, weight in sorted(
            self.bma_weights_.items(), key=lambda x: -x[1]
        ):
            desc = PC_SPECIFICATIONS[spec_id]['description'][:40]
            lines.append(f"  {spec_id}: {weight:.3f} ({desc})")

        return "\n".join(lines)


if __name__ == '__main__':
    # Example usage
    logging.basicConfig(level=logging.INFO)

    # Create sample data
    np.random.seed(RANDOM_SEED)
    dates = pd.date_range('2000-01-01', periods=100, freq='QS')

    df = pd.DataFrame({
        'unemployment_rate': 5 + np.cumsum(np.random.randn(100) * 0.2),
        'natural_rate': np.full(100, 4.5),
        'gdp_growth': 2 + np.random.randn(100) * 1,
        'cpi_headline_yoy': 2 + np.cumsum(np.random.randn(100) * 0.3),
        'cpi_core_yoy': 2 + np.cumsum(np.random.randn(100) * 0.2),
        'pce_core_yoy': 2 + np.cumsum(np.random.randn(100) * 0.2),
        'capacity_utilization': 80 + np.random.randn(100) * 2,
    }, index=dates)

    # Fit model
    pc_bma = PhillipsCurveBMA(horizon_quarters=4)
    pc_bma.fit(df)

    print(pc_bma.summary())

    # Predict
    forecast = pc_bma.predict(df)
    print(f"\nForecast range: {forecast.min():.2f} to {forecast.max():.2f}")
