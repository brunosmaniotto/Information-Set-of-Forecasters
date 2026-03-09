"""GLP BVAR (Giannone-Lenza-Primiceri) Benchmark.

Bayesian VAR with hierarchical Minnesota prior following:
Giannone, D., Lenza, M., & Primiceri, G. E. (2015).
"Prior Selection for Vector Autoregressions."
Review of Economics and Statistics, 97(2), 436-451.

Uses R's BVAR package via rpy2 for estimation.

Key features:
- Hierarchical Minnesota prior: hyperparameters learned from data
- Sum-of-coefficients prior for unit root handling
- Automatic shrinkage calibration

Usage:
    # Option 1: Load pre-computed forecasts (preferred)
    forecasts = load_bvar_forecasts()

    # Option 2: Estimate fresh (requires R + rpy2)
    bvar = GLPBVAR()
    bvar.fit(vintage_data)
    forecasts = bvar.forecast(horizons=[4, 20, 40])
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .config import (
    BVAR_FORECASTS_PATH,
    BVAR_LAGS,
    BVAR_LAMBDA1,
    BVAR_N_BURN,
    BVAR_N_DRAW,
    RANDOM_SEED,
    SURVEY_HORIZONS,
)

logger = logging.getLogger(__name__)

# Check for rpy2
try:
    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.conversion import localconverter
    from rpy2.robjects.packages import importr

    HAS_RPY2 = True
except ImportError:
    HAS_RPY2 = False
    logger.info("rpy2 not installed. Will use pre-computed BVAR forecasts.")


# =============================================================================
# Pre-computed Forecasts Loader
# =============================================================================


def load_bvar_forecasts(path: Path = None) -> pd.DataFrame:
    """Load pre-computed BVAR forecasts.

    The BVAR was estimated via R on cloud infrastructure. Results are stored
    in Input/Data/benchmarks/bvar_forecasts.csv.

    Note: Forecasts outside [-10%, 20%] were set to missing during R-side
    estimation (within the parallel_bvar_runner loop that calls R's BVAR
    package via rpy2). This affects ~1-2% of MCMC draws during
    high-volatility episodes. The CSV loaded here contains the
    post-clipping posterior means.

    Parameters
    ----------
    path : Path, optional
        Path to forecasts CSV (default: config.BVAR_FORECASTS_PATH)

    Returns
    -------
    pd.DataFrame
        Columns: forecast_origin, horizon, model, variable,
                 forecast_mean, forecast_std, forecast_p10, forecast_p50, forecast_p90
    """
    if path is None:
        path = BVAR_FORECASTS_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"Pre-computed BVAR forecasts not found at {path}. "
            "Run: python -m Code.Rationality_Benchmarks.parallel_bvar_runner"
        )

    df = pd.read_csv(path, parse_dates=["forecast_origin"])
    logger.info(f"Loaded {len(df)} BVAR forecasts from {path}")
    return df


def get_bvar_forecast_for_date(
    forecast_origin: str, horizon: int, forecasts_df: pd.DataFrame = None
) -> Optional[Dict[str, float]]:
    """Get BVAR forecast for a specific date and horizon.

    Parameters
    ----------
    forecast_origin : str
        Forecast origin date (YYYY-MM-DD)
    horizon : int
        Forecast horizon in quarters
    forecasts_df : pd.DataFrame, optional
        Pre-loaded forecasts (will load if not provided)

    Returns
    -------
    dict or None
        {'mean': float, 'std': float, 'p10': float, 'p50': float, 'p90': float}
    """
    if forecasts_df is None:
        forecasts_df = load_bvar_forecasts()

    # Normalize date
    origin_dt = pd.to_datetime(forecast_origin)

    mask = (forecasts_df["forecast_origin"] == origin_dt) & (
        forecasts_df["horizon"] == horizon
    )

    matches = forecasts_df[mask]

    if len(matches) == 0:
        return None

    row = matches.iloc[0]
    return {
        "mean": row["forecast_mean"],
        "std": row["forecast_std"],
        "p10": row["forecast_p10"],
        "p50": row["forecast_p50"],
        "p90": row["forecast_p90"],
    }


def get_bvar_forecast_series(
    horizon: int, forecasts_df: pd.DataFrame = None
) -> pd.Series:
    """Get BVAR forecast series for a specific horizon.

    Parameters
    ----------
    horizon : int
        Forecast horizon in quarters
    forecasts_df : pd.DataFrame, optional
        Pre-loaded forecasts

    Returns
    -------
    pd.Series
        Forecast means indexed by date
    """
    if forecasts_df is None:
        forecasts_df = load_bvar_forecasts()

    subset = forecasts_df[forecasts_df["horizon"] == horizon].copy()
    subset = subset.set_index("forecast_origin")["forecast_mean"]
    subset.name = f"bvar_h{horizon}"
    return subset.sort_index()


# =============================================================================
# R Setup (for fresh estimation)
# =============================================================================


def setup_r_environment():
    """Initialize R environment and load packages."""
    if not HAS_RPY2:
        raise ImportError(
            "rpy2 not installed. Run: pip install rpy2\n"
            "Also need R with BVAR package: install.packages('BVAR')"
        )

    # Check if BVAR is installed
    try:
        bvar_pkg = importr("BVAR")
        return bvar_pkg
    except Exception as e:
        raise ImportError(
            f"R package 'BVAR' not found: {e}\n" "In R, run: install.packages('BVAR')"
        )


def py2rpy_dataframe(df):
    """Convert pandas DataFrame to R using localconverter context."""
    with localconverter(ro.default_converter + pandas2ri.converter):
        return ro.conversion.py2rpy(df)


# =============================================================================
# GLP BVAR Class
# =============================================================================


class GLPBVAR:
    """GLP BVAR with hierarchical Minnesota prior.

    Parameters
    ----------
    lags : int
        Number of lags in VAR (default: 4)
    n_draw : int
        Total MCMC draws (default: 20000)
    n_burn : int
        Burn-in draws (default: 10000)
    n_thin : int
        Thinning (default: 1)
    include_sur : bool
        Include sum-of-coefficients prior (default: True)
    include_soc : bool
        Include single-unit-root prior (default: True)
    """

    def __init__(
        self,
        lags: int = BVAR_LAGS,
        n_draw: int = BVAR_N_DRAW,
        n_burn: int = BVAR_N_BURN,
        n_thin: int = 1,
        include_sur: bool = True,
        include_soc: bool = True,
    ):
        self.lags = lags
        self.n_draw = n_draw
        self.n_burn = n_burn
        self.n_thin = n_thin
        self.include_sur = include_sur
        self.include_soc = include_soc

        # Fitted state
        self.r_model_ = None
        self.variable_names_ = None
        self.is_fitted_ = False
        self.vintage_date_ = None
        self.hyperparameters_ = None

    def fit(self, data: pd.DataFrame, verbose: bool = True) -> "GLPBVAR":
        """Fit GLP BVAR model.

        Parameters
        ----------
        data : pd.DataFrame
            T x K matrix of variables (already transformed)
        verbose : bool
            Print progress

        Returns
        -------
        self
        """
        bvar_pkg = setup_r_environment()

        self.variable_names_ = list(data.columns)

        if verbose:
            logger.info(
                f"Fitting GLP BVAR with {len(data)} obs, {len(self.variable_names_)} vars"
            )
            logger.info(
                f"  Lags: {self.lags}, Draws: {self.n_draw}, Burn-in: {self.n_burn}"
            )

        # Convert to R matrix
        r_data = py2rpy_dataframe(data)

        # Build R code for estimation
        r_code = f"""
        library(BVAR)

        estimate_glp_bvar <- function(data) {{
            priors <- bv_priors(
                hyper = "auto",
                mn = bv_mn(
                    lambda = bv_lambda(mode = {BVAR_LAMBDA1}, sd = 0.4, min = 0.0001, max = 5),
                    alpha = bv_alpha(mode = 2, sd = 0.25, min = 1, max = 3),
                    psi = bv_psi(scale = 0.004, shape = 0.004, mode = "auto")
                )"""

        if self.include_sur:
            r_code += """,
                sur = bv_sur()"""

        if self.include_soc:
            r_code += """,
                soc = bv_soc()"""

        r_code += f"""
            )

            # Estimate model
            model <- bvar(
                data = as.matrix(data),
                lags = {self.lags},
                n_draw = {self.n_draw},
                n_burn = {self.n_burn},
                n_thin = {self.n_thin},
                priors = priors,
                mh = bv_mh(scale_hess = 0.01, adjust_acc = TRUE),
                verbose = {'TRUE' if verbose else 'FALSE'}
            )

            return(model)
        }}
        """

        ro.r(r_code)
        estimate_fn = ro.r["estimate_glp_bvar"]

        # Run estimation
        self.r_model_ = estimate_fn(r_data)
        self.is_fitted_ = True

        # Extract hyperparameters
        try:
            hyper = np.array(self.r_model_.rx2("hyper"))
            self.hyperparameters_ = {
                "lambda": float(np.mean(hyper[:, 0])) if hyper.shape[1] > 0 else None,
                "alpha": float(np.mean(hyper[:, 1])) if hyper.shape[1] > 1 else None,
            }
        except Exception:
            self.hyperparameters_ = {}

        if verbose:
            logger.info("  BVAR estimation complete")
            if self.hyperparameters_.get("lambda"):
                logger.info(
                    f"  Posterior mean lambda: {self.hyperparameters_['lambda']:.4f}"
                )

        return self

    def forecast(
        self, horizons: List[int] = [4, 20, 40], conf_bands: List[float] = [0.10, 0.50, 0.90]
    ) -> Dict[int, Dict[str, np.ndarray]]:
        """Generate forecasts at specified horizons.

        Parameters
        ----------
        horizons : list
            Forecast horizons in periods (quarters)
        conf_bands : list
            Quantiles for confidence bands

        Returns
        -------
        dict
            {horizon: {'mean': array, 'std': array, 'quantiles': dict}}
        """
        if not self.is_fitted_:
            raise ValueError("Model not fitted. Call fit() first.")

        max_horizon = max(horizons)

        # Generate forecasts in R
        r_code = """
        generate_forecasts <- function(model, horizon) {
            fcasts <- predict(model, horizon = horizon)
            return(fcasts)
        }
        """
        ro.r(r_code)
        forecast_fn = ro.r["generate_forecasts"]

        r_forecasts = forecast_fn(self.r_model_, max_horizon)

        # Extract forecast array: (n_draws, horizon, n_vars)
        try:
            fcast_array = np.array(r_forecasts.rx2("fcast"))
        except Exception:
            # Alternative extraction
            fcast_array = np.array(r_forecasts)

        results = {}

        for h in horizons:
            if h > fcast_array.shape[1]:
                logger.warning(f"Horizon {h} exceeds max forecast horizon")
                continue

            h_forecasts = fcast_array[:, h - 1, :]  # (n_draws, n_vars)

            results[h] = {
                "mean": np.mean(h_forecasts, axis=0),
                "std": np.std(h_forecasts, axis=0),
                "quantiles": {
                    q: np.percentile(h_forecasts, q * 100, axis=0) for q in conf_bands
                },
                "variable_names": self.variable_names_,
            }

        return results

    def get_inflation_forecast(
        self, horizon: int, inflation_var: str = "inflation"
    ) -> Dict[str, float]:
        """Get inflation forecast at a specific horizon.

        Parameters
        ----------
        horizon : int
            Forecast horizon in quarters
        inflation_var : str
            Name of inflation variable in data

        Returns
        -------
        dict
            Forecast statistics
        """
        forecasts = self.forecast(horizons=[horizon])

        if horizon not in forecasts:
            raise ValueError(f"Could not generate forecast for horizon {horizon}")

        if inflation_var not in self.variable_names_:
            raise ValueError(f"Variable '{inflation_var}' not in model")

        var_idx = self.variable_names_.index(inflation_var)
        h_fcast = forecasts[horizon]

        return {
            "mean": float(h_fcast["mean"][var_idx]),
            "std": float(h_fcast["std"][var_idx]),
            "p10": float(h_fcast["quantiles"][0.10][var_idx]),
            "p50": float(h_fcast["quantiles"][0.50][var_idx]),
            "p90": float(h_fcast["quantiles"][0.90][var_idx]),
        }

    def summary(self) -> str:
        """Return model summary."""
        if not self.is_fitted_:
            return "Model not fitted"

        lines = [
            "GLP BVAR Summary",
            "=" * 50,
            f"Variables: {', '.join(self.variable_names_)}",
            f"Lags: {self.lags}",
            f"MCMC: {self.n_draw} draws, {self.n_burn} burn-in",
        ]

        if self.hyperparameters_:
            lines.append("\nPosterior mean hyperparameters:")
            for k, v in self.hyperparameters_.items():
                if v is not None:
                    lines.append(f"  {k}: {v:.4f}")

        return "\n".join(lines)


# =============================================================================
# Convenience Functions
# =============================================================================


def check_bvar_available() -> bool:
    """Check if BVAR forecasts are available (pre-computed or can estimate)."""
    if BVAR_FORECASTS_PATH.exists():
        return True
    if HAS_RPY2:
        try:
            setup_r_environment()
            return True
        except ImportError:
            pass
    return False


def get_bvar_for_survey(
    survey_name: str, forecasts_df: pd.DataFrame = None
) -> pd.Series:
    """Get BVAR forecast series matching a survey's horizon.

    Parameters
    ----------
    survey_name : str
        Survey name (e.g., 'michigan_1yr', 'spf_10yr')
    forecasts_df : pd.DataFrame, optional
        Pre-loaded forecasts

    Returns
    -------
    pd.Series
        BVAR forecast series at the matching horizon
    """
    if survey_name not in SURVEY_HORIZONS:
        raise ValueError(
            f"Unknown survey: {survey_name}. "
            f"Available: {list(SURVEY_HORIZONS.keys())}"
        )

    horizon = SURVEY_HORIZONS[survey_name]
    return get_bvar_forecast_series(horizon, forecasts_df)


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("=" * 60)
    print("GLP BVAR BENCHMARK")
    print("=" * 60)

    # Try to load pre-computed forecasts
    try:
        df = load_bvar_forecasts()
        print(f"\nLoaded pre-computed forecasts: {len(df)} rows")
        print(f"Date range: {df['forecast_origin'].min()} to {df['forecast_origin'].max()}")
        print(f"Horizons: {sorted(df['horizon'].unique())}")

        # Example: get forecast for michigan_1yr horizon
        series = get_bvar_for_survey("michigan_1yr")
        print(f"\nBVAR h=4Q forecasts: {len(series)} observations")
        print(f"  Mean: {series.mean():.3f}")
        print(f"  Std: {series.std():.3f}")

    except FileNotFoundError as e:
        print(f"\n{e}")
        print("\nAttempting fresh estimation (requires R + rpy2)...")

        if HAS_RPY2:
            # Test with sample data
            np.random.seed(RANDOM_SEED)
            n = 100
            dates = pd.date_range("2000-01-01", periods=n, freq="QS")

            sample_data = pd.DataFrame(
                {
                    "gdp": np.cumsum(np.random.randn(n) * 0.5),
                    "consumption": np.cumsum(np.random.randn(n) * 0.4),
                    "investment": np.cumsum(np.random.randn(n) * 1.0),
                    "hours": np.random.randn(n) * 0.1,
                    "wages": np.cumsum(np.random.randn(n) * 0.3),
                    "inflation": 2 + np.cumsum(np.random.randn(n) * 0.2),
                    "ffr": 3 + np.cumsum(np.random.randn(n) * 0.5),
                },
                index=dates,
            )

            try:
                bvar = GLPBVAR(n_draw=5000, n_burn=2500)  # Reduced for testing
                bvar.fit(sample_data)
                print(bvar.summary())

                print("\nGenerating forecasts...")
                for h in [4, 20]:
                    fcast = bvar.get_inflation_forecast(h)
                    print(f"  h={h}Q: mean={fcast['mean']:.3f}, std={fcast['std']:.3f}")

            except ImportError as e:
                print(f"\nCannot run BVAR: {e}")
                print("Install R and the BVAR package first.")
        else:
            print("rpy2 not installed. Cannot estimate BVAR.")
