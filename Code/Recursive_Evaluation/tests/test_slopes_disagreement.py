"""Tests for the dispersion measures and the SPF individual file."""

import numpy as np
import pandas as pd

from Code.Recursive_Evaluation import run_slopes_disagreement as rs


def test_weighted_iqr_of_evenly_spread_answers():
    x = np.repeat(np.arange(0, 8), 10).astype(float)       # answers 0..7, each an interval one wide
    w = np.ones(len(x))
    assert abs(rs.weighted_iqr(x, w) - 4.0) < 1e-9          # the middle half of a range of eight


def test_weighted_sd_leaves_extreme_answers_out():
    x = np.array([2.0, 4.0, 2.0, 4.0, 50.0])
    assert abs(rs.weighted_sd(x, np.ones(5)) - 1.0) < 1e-12


def test_spf_individual_medians_and_spread(tmp_path, monkeypatch):
    rows = [{"YEAR": 2005, "QUARTER": q, "ID": i, "CPI2": 2.0 + i, "CPI3": 2.0, "CPI4": 2.0, "CPI5": 2.0, "CPI6": 2.0 + i}
            for q in (1, 2) for i in range(5)]
    ten = [{"YEAR": 2005, "QUARTER": q, "ID": i, "CPI10": 2.0 + 0.1 * i} for q in (1, 2) for i in range(5)]
    files = {"Individual_CPI.xlsx": pd.DataFrame(rows), "Individual_CPI10.xlsx": pd.DataFrame(ten)}
    monkeypatch.setattr(pd, "read_excel", lambda path, engine=None: files[str(path).split("/")[-1]].copy())
    med, spread = rs.spf_individual("unused")
    q = pd.Period("2005Q1", freq="Q")
    assert med.loc[q, "CPI2"] == 4.0 and med.loc[q, "CPI6"] == 4.0
    assert abs(spread["10yr"][q] - 0.2) < 1e-12
    assert spread["1yr"][q] > 0
