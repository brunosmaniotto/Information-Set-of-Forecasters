"""Tests of the crowd of models."""
import numpy as np
import pandas as pd

from Code.Recursive_Evaluation import inflation_race as ir
from Code.Recursive_Evaluation import run_model_crowd as mc


def test_glide_returns_to_the_anchor_and_matches_the_benchmark_rule():
    assert mc.glide(3.0, 3.0, 0.5) == 3.0
    assert mc.glide(6.0, 2.0, 0.0) == 2.0
    assert np.isclose(mc.glide(6.0, 2.0, ir.GLIDE_RHO), ir.glide_path(6.0, 2.0))
    assert mc.glide(6.0, 2.0, 0.3) < mc.glide(6.0, 2.0, 0.7) < 6.0


def test_smoothed_limits():
    x = pd.Series(np.r_[np.full(24, 2.0), 5.0, 7.0])
    assert mc.smoothed(x, 1.0) == 7.0 and mc.smoothed(x, 0.0) == 2.0
    assert 2.0 < mc.smoothed(x, 0.2) < 7.0


def test_column_sets_keep_consumer_prices_and_add_one_category():
    cols = ["cpi_yoy", "core_yoy", "food_yoy", "gas_chg", "unrate_level", "ip_yoy", "y10_level", "mich_1yr_latest", "epu_level"]
    sets = mc.column_sets(cols)
    assert sets["prices"] == ["cpi_yoy", "core_yoy", "food_yoy"] and sets["all"] is None
    assert sets["prices, energy"] == ["cpi_yoy", "core_yoy", "food_yoy", "gas_chg"]
    assert set(sets["prices, other survey and news"]) - set(sets["prices"]) == {"mich_1yr_latest", "epu_level"}
    assert len(sets) == 7


def test_mean_pairwise_correlation():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    same = pd.DataFrame({"x": a, "y": a, "z": a})
    apart = pd.DataFrame(rng.normal(size=(200, 3)))
    assert np.isclose(mc.mean_pairwise_correlation(same), 1.0) and abs(mc.mean_pairwise_correlation(apart)) < 0.2


def test_summarize_scores_the_median_of_the_models_and_both_crowds():
    rng = np.random.default_rng(1)
    idx = pd.period_range("2002Q1", "2024Q4", freq="Q")
    truth = pd.Series(2 + rng.normal(size=len(idx)), index=idx)
    names = [f"direct: m{i}, prices" for i in range(6)] + [f"glide: 0.30, cpi, v{i}" for i in range(6)]
    F = pd.DataFrame(truth.to_numpy()[:, None] + rng.normal(size=(len(idx), 12)), index=idx, columns=names)
    panel = pd.DataFrame(truth.to_numpy()[:, None] + rng.normal(size=(len(idx), 30)), index=idx, columns=range(30))
    survey = panel.median(axis=1)
    members, summary, curves = mc.summarize(F, survey, truth, panel)
    row = summary.set_index("period").loc["2002-2019"]
    assert row["models"] == 12 and row["quarters"] == 72
    assert row["rmse median of the models"] < row["median rmse of a model"]            # pooling helps independent errors
    assert row["rmse survey"] < row["rmse median of the models"]                       # thirty answers beat twelve
    assert 0.8 < row["median rmse of a forecaster"] < 1.2
    c = curves[curves.period == "2002-2019"].set_index("k")
    assert c.loc[1, "rmse models"] > c.loc[5, "rmse models"] > c.loc["all", "rmse models"]
    assert len(members) == 36 and set(members["class"]) == {"direct", "glide"}
