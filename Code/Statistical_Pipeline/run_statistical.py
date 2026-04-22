"""Run statistical tests on forecasting results.

Runs pairwise model comparison tests (Diebold-Mariano, Giacomini-White)
and model set selection tests (MCS, SPA).

Usage:
    python -m Code.Statistical_Pipeline.run_statistical --target michigan_1yr
    python -m Code.Statistical_Pipeline.run_statistical --all
    python -m Code.Statistical_Pipeline.run_statistical --section 2
"""

import argparse
import logging
from pathlib import Path
from typing import List, Optional, Dict

import numpy as np
import pandas as pd

from ..Utils.results import (
    get_completed_targets,
    get_targets_by_section,
    load_target_results,
)
from ..Utils.io import save_json, load_json
from ..Utils.logging import setup_logger

from .tests_stat.diebold_mariano import (
    dm_test,
    holm_adjust_pvalue_matrix,
    bh_adjust_pvalue_matrix,
)
from .tests_stat.giacomini_white import gw_test, gw_test_from_d
from .tests_stat.mcs import mcs_test
from .tests_stat.spa import spa_test

logger = logging.getLogger(__name__)


# ----- GW conditioning-variable assembly -----------------------------------

# Quarterly NBER recession indicator from FRED USREC, cached across calls.
_USREC_CACHE: Optional[pd.Series] = None
# Features DataFrame indexed by quarter, cached.
_FEATURES_CACHE: Optional[pd.DataFrame] = None
# Path to a pre-fetched USREC series. Falls back to in-pipeline construction
# from FRED if missing (Local/Sandbox script downloads it once).
USREC_CACHE_PATHS = (
    Path("Local/Sandbox/usrec_monthly.csv"),
    Path("Input/Data/processed/usrec_monthly.csv"),
)


def _load_usrec_quarterly() -> pd.Series:
    global _USREC_CACHE
    if _USREC_CACHE is not None:
        return _USREC_CACHE
    for p in USREC_CACHE_PATHS:
        if p.exists():
            df = pd.read_csv(p, parse_dates=["date"])
            df["quarter"] = df["date"].dt.to_period("Q")
            _USREC_CACHE = df.groupby("quarter")["usrec"].max().astype(float)
            return _USREC_CACHE
    raise FileNotFoundError(
        f"USREC cache not found at {USREC_CACHE_PATHS}; download via "
        "Local/Sandbox/gw_conditional_sandbox.py or Input/Data download script."
    )


def _load_features() -> pd.DataFrame:
    global _FEATURES_CACHE
    if _FEATURES_CACHE is None:
        df = pd.read_csv(Path("Input/Data/processed/features_imputed.csv"),
                         parse_dates=["date"])
        df["quarter"] = df["date"].dt.to_period("Q")
        _FEATURES_CACHE = df.set_index("quarter")
    return _FEATURES_CACHE


def _standardize(Z: np.ndarray) -> np.ndarray:
    mu = np.nanmean(Z, axis=0)
    sd = np.nanstd(Z, axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return (Z - mu) / sd


def build_gw_state(eval_dates) -> dict:
    """Assemble all conditioning series needed by the four GW variants.

    Returns:
        dict with keys 'cpi' (n,), 'macro' (n, 4), 'rec' (n,), aligned to
        eval_dates as PeriodIndex('Q'). Macro columns: cpi_headline_yoy,
        output_gap_growth, yield_curve_10y_2y, oil_wti_yoy.
    """
    ei = pd.PeriodIndex(pd.to_datetime(list(eval_dates)), freq="Q")
    feats = _load_features()
    cpi = feats["cpi_headline_yoy"].reindex(ei).values
    macro = feats[["cpi_headline_yoy", "output_gap_growth",
                   "yield_curve_10y_2y", "oil_wti_yoy"]].reindex(ei).values
    rec = _load_usrec_quarterly().reindex(ei).fillna(0).values
    return {"cpi": cpi, "macro": macro, "rec": rec}


def compute_gw_variants_matrix(
    predictions: Dict[str, np.ndarray],
    y_true: np.ndarray,
    model_names: List[str],
    state: dict,
    hac_lags: int = 1,
) -> Dict[str, pd.DataFrame]:
    """Compute pairwise GW p-value matrices for all four conditioning variants.

    Variants:
      v1_lag      : const + d_{t-1}
      v2_lag_nber : const + d_{t-1} + NBER recession dummy
      v3_lag_cpi  : const + d_{t-1} + standardized CPI YoY (HEADLINE)
      v4_lag_macro: const + d_{t-1} + std(CPI YoY, output gap growth,
                                           10y-2y term spread, oil WTI YoY)

    Returns:
        Dict mapping variant name -> symmetric n_models x n_models DataFrame
        of GW chi-squared p-values (1.0 on the diagonal).
    """
    n_models = len(model_names)
    variants = ["v1_lag", "v2_lag_nber", "v3_lag_cpi", "v4_lag_macro"]
    out = {v: np.ones((n_models, n_models)) for v in variants}

    cpi = state["cpi"]
    macro = state["macro"]
    rec = state["rec"]

    for i, mi in enumerate(model_names):
        pred_i = predictions.get(mi)
        if pred_i is None:
            continue
        for j, mj in enumerate(model_names):
            if j <= i:
                continue
            pred_j = predictions.get(mj)
            if pred_j is None:
                continue
            d = (y_true - pred_i) ** 2 - (y_true - pred_j) ** 2
            if len(d) < 3:
                continue
            d_lag1 = d[:-1]
            d_next = d[1:]
            cpi_a, mac_a, rec_a = cpi[1:], macro[1:], rec[1:]

            # gw_test_from_d prepends the constant, so passing Z directly
            # gives h = (1, Z).
            Z1 = d_lag1[:, None]
            Z2 = np.column_stack([d_lag1, rec_a])
            Z3 = np.column_stack([d_lag1, _standardize(cpi_a.reshape(-1, 1)).ravel()])
            Z4 = np.column_stack([d_lag1, _standardize(mac_a)])

            for vname, Z in [("v1_lag", Z1), ("v2_lag_nber", Z2),
                             ("v3_lag_cpi", Z3), ("v4_lag_macro", Z4)]:
                mask = np.all(np.isfinite(Z), axis=1)
                if mask.sum() < 10:
                    continue
                try:
                    r = gw_test_from_d(d_next[mask], Z[mask], hac_lags=hac_lags)
                    out[vname][i, j] = r.p_value
                    out[vname][j, i] = r.p_value
                except Exception as e:
                    logger.warning(f"GW {vname} failed for {mi} vs {mj}: {e}")

    return {v: pd.DataFrame(out[v], index=model_names, columns=model_names)
            for v in variants}


def compute_dm_matrix(
    predictions: Dict[str, np.ndarray],
    y_true: np.ndarray,
    model_names: List[str],
    horizon: int = 1,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """Compute pairwise Diebold-Mariano test matrix.

    Args:
        predictions: Dictionary of model_name -> predictions.
        y_true: True target values.
        model_names: List of model names to compare.
        horizon: Forecast horizon for HAC correction.
        alternative: "two-sided", "less", or "greater".

    Returns:
        DataFrame with DM test p-values (row model vs column model).
    """
    n_models = len(model_names)
    pvalues = np.ones((n_models, n_models))

    for i, model_i in enumerate(model_names):
        for j, model_j in enumerate(model_names):
            if i == j:
                continue

            pred_i = predictions.get(model_i)
            pred_j = predictions.get(model_j)

            if pred_i is None or pred_j is None:
                continue

            try:
                result = dm_test(
                    y_true=y_true,
                    pred1=pred_i,
                    pred2=pred_j,
                    h=horizon,
                    alternative=alternative,
                )
                pvalues[i, j] = result.p_value
            except Exception as e:
                logger.warning(f"DM test failed for {model_i} vs {model_j}: {e}")

    return pd.DataFrame(
        pvalues,
        index=model_names,
        columns=model_names,
    )


def run_target_statistical(
    target_name: str,
    results_dir: Path,
    output_dir: Path,
    models: Optional[List[str]] = None,
    skip_dm: bool = False,
    skip_gw: bool = False,
    skip_mcs: bool = False,
    skip_spa: bool = False,
) -> dict:
    """Run statistical tests for one target.

    Args:
        target_name: Name of target.
        results_dir: Path to Output/Forecasting.
        output_dir: Path to Output/Statistical.
        models: Specific models to test. If None, uses all.
        skip_dm: Skip Diebold-Mariano tests.
        skip_gw: Skip Giacomini-White tests.
        skip_mcs: Skip Model Confidence Set.
        skip_spa: Skip Superior Predictive Ability.

    Returns:
        Summary dictionary of test results.
    """
    logger.info(f"Running statistical tests for {target_name}")

    # Load results
    try:
        results = load_target_results(target_name, results_dir)
    except Exception as e:
        logger.error(f"Failed to load results for {target_name}: {e}")
        return {"status": "failed", "error": str(e)}

    # Get predictions and true values
    predictions = results.predictions

    # Filter to specified models if provided
    if models is not None:
        predictions = {m: p for m, p in predictions.items() if m in models}

    # Exclude ensemble models for pairwise tests (they're derived)
    base_models = [m for m in predictions.keys() if not m.startswith("ensemble_")]

    if len(base_models) < 2:
        logger.warning(f"Not enough models for comparison in {target_name}")
        return {"status": "insufficient_models", "n_models": len(base_models)}

    # Get true values from checkpoint (eval period)
    # Note: We need to reconstruct y_eval from the checkpoint
    checkpoint = results.checkpoint
    first_model = list(checkpoint.completed_models.values())[0]
    n_eval = len(first_model.eval_predictions)

    # We don't have y_eval directly, so compute errors
    # For DM test, we need forecast errors: e_i = y - pred_i
    # But we can work with predictions directly if we have y

    summary = {
        "target": target_name,
        "n_models": len(base_models),
        "models": base_models,
    }

    target_output = output_dir / target_name
    target_output.mkdir(parents=True, exist_ok=True)

    # Load y_eval (needed by DM, GW, MCS, SPA tests)
    y_eval = None
    try:
        from ..Utils.results import load_target_data
        from ..Orchestration.run_all import TUNING_END_RATIO

        X, y, _ = load_target_data(target_name, Path("Input/Data/processed"))
        n_tune = int(len(y) * TUNING_END_RATIO)
        y_eval = y[n_tune:]
    except Exception as e:
        logger.error(f"  Failed to load y_eval for {target_name}: {e}")
        return {"status": "failed", "error": f"y_eval load failed: {e}"}

    # Diebold-Mariano pairwise tests
    if not skip_dm and len(base_models) >= 2:
        logger.info(f"  Computing DM test matrix ({len(base_models)} models)...")

        try:
            dm_matrix = compute_dm_matrix(
                predictions=predictions,
                y_true=y_eval,
                model_names=base_models,
            )
            dm_matrix_holm = holm_adjust_pvalue_matrix(dm_matrix)
            dm_matrix_bh = bh_adjust_pvalue_matrix(dm_matrix)

            dm_matrix.to_csv(target_output / "dm_matrix.csv")
            dm_matrix_holm.to_csv(target_output / "dm_matrix_holm.csv")
            dm_matrix_bh.to_csv(target_output / "dm_matrix_bh.csv")
            summary["dm_test"] = {
                "status": "success",
                "n_significant_5pct_raw": int((dm_matrix < 0.05).sum().sum() / 2),
                "n_significant_5pct_holm": int((dm_matrix_holm < 0.05).sum().sum() / 2),
                "n_significant_5pct_bh": int((dm_matrix_bh < 0.05).sum().sum() / 2),
            }
            logger.info(f"    Saved DM matrix (raw + Holm + BH)")

        except Exception as e:
            logger.error(f"  DM test failed: {e}")
            summary["dm_test"] = {"status": "failed", "error": str(e)}

    # Giacomini-White conditional predictive ability tests (4 variants).
    # v3 (lag + CPI) is the headline; v1/v2/v4 reported alongside as
    # robustness. HAC bandwidth = 1 (matches DM's q=h=1 convention).
    if not skip_gw and len(base_models) >= 2:
        logger.info(f"  Computing GW 4-variant matrices ({len(base_models)} models)...")
        try:
            from ..Orchestration.run_all import (
                load_data, prepare_data_for_target, TUNING_END_RATIO
            )
            features_df, targets_df = load_data(Path("Input/Data/processed"))
            _, _, eval_dates_full, _ = prepare_data_for_target(
                features_df, targets_df, target_name
            )
            n_tune = int(len(eval_dates_full) * TUNING_END_RATIO)
            eval_dates = eval_dates_full[n_tune:]

            state = build_gw_state(eval_dates)
            gw_mats = compute_gw_variants_matrix(
                predictions=predictions,
                y_true=y_eval,
                model_names=base_models,
                state=state,
                hac_lags=1,
            )

            counts_raw, counts_holm, counts_bh = {}, {}, {}
            for vname, M in gw_mats.items():
                M_holm = holm_adjust_pvalue_matrix(M)
                M_bh = bh_adjust_pvalue_matrix(M)
                M.to_csv(target_output / f"gw_matrix_{vname}.csv")
                M_holm.to_csv(target_output / f"gw_matrix_{vname}_holm.csv")
                M_bh.to_csv(target_output / f"gw_matrix_{vname}_bh.csv")
                counts_raw[vname] = int((M < 0.05).sum().sum() / 2)
                counts_holm[vname] = int((M_holm < 0.05).sum().sum() / 2)
                counts_bh[vname] = int((M_bh < 0.05).sum().sum() / 2)

            summary["gw_test"] = {
                "status": "success",
                "headline_variant": "v3_lag_cpi",
                "n_significant_5pct_raw":  counts_raw,
                "n_significant_5pct_holm": counts_holm,
                "n_significant_5pct_bh":   counts_bh,
            }
            logger.info(f"    Saved 12 GW matrices (4 variants x raw/Holm/BH)")

        except Exception as e:
            logger.error(f"  GW test failed: {e}")
            summary["gw_test"] = {"status": "failed", "error": str(e)}

    # Model Confidence Set
    if not skip_mcs and len(base_models) >= 3:
        logger.info(f"  Computing Model Confidence Set...")
        try:
            # Get predictions for base models only
            base_preds = {m: predictions[m] for m in base_models if m in predictions}

            if len(base_preds) >= 3:
                mcs_result = mcs_test(
                    y_true=y_eval,
                    predictions=base_preds,
                    alpha=0.1,
                )

                summary["mcs"] = {
                    "status": "success",
                    "superior_set": mcs_result.mcs_models,
                    "n_in_set": len(mcs_result.mcs_models),
                }

                # Convert to dict for JSON serialization
                mcs_dict = {
                    "superior_set": mcs_result.mcs_models,
                    "elimination_order": mcs_result.elimination_order,
                    "p_values": mcs_result.p_values,
                }
                save_json(mcs_dict, target_output / "mcs_result.json")
                logger.info(f"    MCS contains {summary['mcs']['n_in_set']} models")

        except Exception as e:
            logger.error(f"  MCS test failed: {e}")
            summary["mcs"] = {"status": "failed", "error": str(e)}

    # Superior Predictive Ability (SPA) test
    if not skip_spa and len(base_models) >= 2:
        logger.info(f"  Computing SPA test...")
        try:
            # Use the best model (by eval RMSE) as benchmark
            best_model = results.best_model
            if best_model and best_model in predictions:
                benchmark_pred = predictions[best_model]
                other_preds = {m: predictions[m] for m in base_models
                               if m != best_model and m in predictions}

                if len(other_preds) >= 1:
                    spa_result = spa_test(
                        y_true=y_eval,
                        benchmark_pred=benchmark_pred,
                        other_predictions=other_preds,
                        benchmark_name=best_model,
                        alpha=0.05,
                    )

                    summary["spa"] = {
                        "status": "success",
                        "benchmark": best_model,
                        "p_value": spa_result.p_value,
                        "reject_null": spa_result.significant,
                        "better_models": spa_result.superior_models,
                    }

                    spa_dict = {
                        "benchmark": best_model,
                        "p_value": spa_result.p_value,
                        "reject_null": spa_result.significant,
                        "better_models": spa_result.superior_models,
                        "model_stats": spa_result.all_t_stats,
                    }
                    save_json(spa_dict, target_output / "spa_result.json")
                    logger.info(f"    SPA: benchmark={best_model}, reject={spa_result.significant}")

        except Exception as e:
            logger.error(f"  SPA test failed: {e}")
            summary["spa"] = {"status": "failed", "error": str(e)}

    # Save summary
    save_json(summary, target_output / "summary.json")
    logger.info(f"  Completed {target_name}")

    return summary


def aggregate_results(output_dir: Path) -> pd.DataFrame:
    """Aggregate statistical test results across targets.

    Args:
        output_dir: Path to Output/Statistical.

    Returns:
        DataFrame summarizing test results.
    """
    rows = []

    for target_dir in output_dir.iterdir():
        if not target_dir.is_dir():
            continue

        summary_path = target_dir / "summary.json"
        if not summary_path.exists():
            continue

        try:
            summary = load_json(summary_path)

            row = {
                "target": summary.get("target"),
                "n_models": summary.get("n_models"),
            }

            if "dm_test" in summary:
                row["dm_n_significant_raw"] = summary["dm_test"].get("n_significant_5pct_raw")
                row["dm_n_significant_holm"] = summary["dm_test"].get("n_significant_5pct_holm")
                row["dm_n_significant_bh"] = summary["dm_test"].get("n_significant_5pct_bh")

            if "gw_test" in summary and summary["gw_test"].get("status") == "success":
                # v3 (lag + CPI) is the headline; raw + Holm + BH for all 4.
                gw_t = summary["gw_test"]
                for v in ("v1_lag", "v2_lag_nber", "v3_lag_cpi", "v4_lag_macro"):
                    for adj in ("raw", "holm", "bh"):
                        col = f"gw_n_significant_{v}_{adj}"
                        row[col] = gw_t.get(f"n_significant_5pct_{adj}", {}).get(v)

            if "mcs" in summary:
                row["mcs_size"] = summary["mcs"].get("n_in_set")
                row["mcs_models"] = ", ".join(summary["mcs"].get("superior_set", [])[:3])

            if "spa" in summary:
                row["spa_benchmark"] = summary["spa"].get("benchmark")
                row["spa_reject"] = summary["spa"].get("reject_null")
                row["spa_better_models"] = len(summary["spa"].get("better_models", []))

            rows.append(row)

        except Exception as e:
            logger.warning(f"Failed to load summary for {target_dir.name}: {e}")

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Run statistical tests on forecasting results"
    )
    parser.add_argument("--target", type=str, help="Single target to analyze")
    parser.add_argument("--all", action="store_true", help="Analyze all completed targets")
    parser.add_argument("--section", type=int, choices=[2, 3, 4, 5],
                        help="Analyze all targets in a section")
    parser.add_argument("--models", type=str, nargs="+",
                        help="Specific models to test")
    parser.add_argument("--skip-dm", action="store_true", help="Skip DM tests")
    parser.add_argument("--skip-gw", action="store_true", help="Skip GW tests")
    parser.add_argument("--skip-mcs", action="store_true", help="Skip MCS")
    parser.add_argument("--skip-spa", action="store_true", help="Skip SPA")
    parser.add_argument("--aggregate", action="store_true",
                        help="Only run aggregation (no new tests)")
    parser.add_argument("--results-dir", type=str, default="Output/Forecasting",
                        help="Path to forecasting results")
    parser.add_argument("--output-dir", type=str, default="Output/Statistical",
                        help="Path to save statistical results")
    args = parser.parse_args()

    # Setup logging
    setup_logger("statistical")

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Aggregation only mode
    if args.aggregate:
        logger.info("Running aggregation only...")
        agg = aggregate_results(output_dir)
        if not agg.empty:
            agg.to_csv(output_dir / "summary.csv", index=False)
            logger.info(f"Saved aggregation to {output_dir / 'summary.csv'}")
        return

    # Determine targets
    if args.all:
        targets = get_completed_targets(results_dir)
    elif args.section:
        targets = get_targets_by_section(results_dir, args.section)
    elif args.target:
        targets = [args.target]
    else:
        parser.print_help()
        return

    if not targets:
        logger.error("No targets to analyze")
        return

    logger.info(f"Running statistical tests on {len(targets)} targets")

    # Run tests
    for target in targets:
        run_target_statistical(
            target_name=target,
            results_dir=results_dir,
            output_dir=output_dir,
            models=args.models,
            skip_dm=args.skip_dm,
            skip_gw=args.skip_gw,
            skip_mcs=args.skip_mcs,
            skip_spa=args.skip_spa,
        )

    # Aggregate
    logger.info("Aggregating results...")
    agg = aggregate_results(output_dir)
    if not agg.empty:
        agg.to_csv(output_dir / "summary.csv", index=False)

    logger.info("Statistical tests complete")


if __name__ == "__main__":
    main()
