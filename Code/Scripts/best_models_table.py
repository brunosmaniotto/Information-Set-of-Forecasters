"""
Reads all summary.json files from Output/Forecasting/{target}/ and produces:
1. A table of best model per target with eval RMSE and category
2. A summary of model family win rates by target category
"""

import json
import os
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[2] / "Output" / "Forecasting"

# --- Model family mapping ---
MODEL_FAMILY = {
    "random_walk": "Naive",
    "historical_mean": "Naive",
    "ar1": "Naive",
    "ridge": "Penalized Linear",
    "lasso": "Penalized Linear",
    "elastic_net": "Penalized Linear",
    "random_forest": "Trees",
    "xgboost": "Trees",
    "lightgbm": "Trees",
    "gpr_matern15": "GPR",
    "gpr_matern25": "GPR",
    "gpr_rq": "GPR",
    "rolling_enet": "Time-Varying",
    "tvp": "Time-Varying",
    "bsts": "Time-Varying",
    "ucm": "State-Space",
    "llt": "State-Space",
    "markov_switching": "State-Space",
    "ensemble_mean": "Ensemble",
    "ensemble_median": "Ensemble",
    "ensemble_inverse_rmse": "Ensemble",
    "ensemble_top_5": "Ensemble",
    "ensemble_bma": "Ensemble",
    "ensemble_stacking": "Ensemble",
    "ensemble_stacking_unconstrained": "Ensemble",
}


def categorize_target(name):
    """Categorize a target name into one of 6 categories."""
    # Order matters: more specific patterns first

    # Disagreement term structure: spf_cpi with _iqr/_std, or spf_disag_slope, or slope_ prefix
    if name.startswith("spf_cpi") and ("_iqr" in name or "_std" in name):
        return "Disagreement TS"
    if name.startswith("spf_disag_slope"):
        return "Disagreement TS"

    # Term structure: spf_cpi (without _iqr/_std) or spf_slope
    if name.startswith("spf_cpi"):
        return "Term Structure"
    if name.startswith("spf_slope"):
        return "Term Structure"

    # Disagreement: _iqr, _std, or starts with intersurvey/household_vs/error_diff/gap_diff
    if "_iqr" in name or "_std" in name:
        return "Disagreement"
    if name.startswith("intersurvey") or name.startswith("household_vs") or name.startswith("error_diff") or name.startswith("gap_diff"):
        return "Disagreement"
    if name == "michigan_slope_1yr_5yr":
        return "Disagreement"

    # Gaps: contains _gap_
    if "_gap_" in name:
        return "Gaps"

    # Errors: contains _error, _revision, _expected_change
    if "_error" in name or "_revision" in name or "_expected_change" in name:
        return "Errors"

    # Levels: pure survey names
    return "Levels"


def main():
    targets = sorted(os.listdir(BASE))
    results = []

    for target in targets:
        summary_path = BASE / target / "summary.json"
        if not summary_path.exists():
            print(f"WARNING: No summary.json for {target}")
            continue

        with open(summary_path) as f:
            data = json.load(f)

        # Find best model by lowest eval_rmse across ALL models (including ensembles)
        models = data.get("models", {})
        if not models:
            print(f"WARNING: No models in summary for {target}")
            continue

        best_model = min(models, key=lambda m: models[m]["eval_rmse"])
        best_rmse = models[best_model]["eval_rmse"]
        category = categorize_target(target)
        family = MODEL_FAMILY.get(best_model, "Unknown")

        results.append({
            "target": target,
            "best_model": best_model,
            "eval_rmse": best_rmse,
            "category": category,
            "family": family,
        })

    # --- Print full table ---
    print("=" * 110)
    print(f"{'Target':<55} {'Best Model':<30} {'Eval RMSE':>10} {'Category':<18}")
    print("=" * 110)

    # Group by category for organized display
    category_order = ["Levels", "Errors", "Gaps", "Disagreement", "Term Structure", "Disagreement TS"]
    results_by_cat = defaultdict(list)
    for r in results:
        results_by_cat[r["category"]].append(r)

    for cat in category_order:
        cat_results = sorted(results_by_cat[cat], key=lambda x: x["target"])
        if not cat_results:
            continue
        print(f"\n--- {cat} ({len(cat_results)} targets) ---")
        for r in cat_results:
            print(f"  {r['target']:<53} {r['best_model']:<30} {r['eval_rmse']:>10.4f} {r['category']:<18}")

    # Handle any uncategorized
    for cat in results_by_cat:
        if cat not in category_order:
            print(f"\n--- {cat} ({len(results_by_cat[cat])} targets) ---")
            for r in sorted(results_by_cat[cat], key=lambda x: x["target"]):
                print(f"  {r['target']:<53} {r['best_model']:<30} {r['eval_rmse']:>10.4f} {r['category']:<18}")

    # --- Summary: model family win rates by category ---
    print("\n\n" + "=" * 110)
    print("MODEL FAMILY WIN RATES BY TARGET CATEGORY")
    print("=" * 110)

    family_order = ["Naive", "Penalized Linear", "Trees", "GPR", "Time-Varying", "State-Space", "Ensemble"]

    # Overall counts
    overall_counts = defaultdict(int)
    for r in results:
        overall_counts[r["family"]] += 1

    for cat in category_order:
        cat_results = results_by_cat[cat]
        if not cat_results:
            continue
        n = len(cat_results)
        counts = defaultdict(int)
        for r in cat_results:
            counts[r["family"]] += 1

        print(f"\n{cat} ({n} targets):")
        for fam in family_order:
            c = counts.get(fam, 0)
            if c > 0:
                pct = 100.0 * c / n
                # List which models
                models_in_fam = [r["best_model"] for r in cat_results if r["family"] == fam]
                model_counts = defaultdict(int)
                for m in models_in_fam:
                    model_counts[m] += 1
                detail = ", ".join(f"{m}({cnt})" for m, cnt in sorted(model_counts.items(), key=lambda x: -x[1]))
                print(f"  {fam:<20} {c:>3}/{n:<3} = {pct:5.1f}%   [{detail}]")

    # Overall
    print(f"\nOVERALL ({len(results)} targets):")
    for fam in family_order:
        c = overall_counts.get(fam, 0)
        if c > 0:
            pct = 100.0 * c / len(results)
            models_in_fam = [r["best_model"] for r in results if r["family"] == fam]
            model_counts = defaultdict(int)
            for m in models_in_fam:
                model_counts[m] += 1
            detail = ", ".join(f"{m}({cnt})" for m, cnt in sorted(model_counts.items(), key=lambda x: -x[1]))
            print(f"  {fam:<20} {c:>3}/{len(results):<3} = {pct:5.1f}%   [{detail}]")

    # --- Best model frequency table ---
    print("\n\n" + "=" * 110)
    print("INDIVIDUAL MODEL WIN COUNTS (across all 125 targets)")
    print("=" * 110)
    model_counts_all = defaultdict(int)
    for r in results:
        model_counts_all[r["best_model"]] += 1
    for model, cnt in sorted(model_counts_all.items(), key=lambda x: -x[1]):
        fam = MODEL_FAMILY.get(model, "Unknown")
        print(f"  {model:<35} {cnt:>3} wins   ({fam})")


if __name__ == "__main__":
    main()
