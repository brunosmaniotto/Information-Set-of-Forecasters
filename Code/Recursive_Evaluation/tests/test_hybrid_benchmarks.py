"""Tests of the benchmarks that hand a model part of what forecasters know."""
import numpy as np
import pandas as pd

from Code.Recursive_Evaluation import run_hybrid_benchmarks as hb


def _data(n=120, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1985Q1", periods=n, freq="Q")
    X = pd.DataFrame(rng.normal(size=(n, 3)), index=idx, columns=["a", "b", "c"])
    y = pd.Series(2 + X.a + 0.2 * rng.normal(size=n), index=idx)
    return y, X


def test_elastic_net_uses_only_outcomes_that_are_known():
    y, X = _data()
    f = hb.elastic_net_forecasts(y, X, 40, 0.01, 0.5)
    assert f.iloc[:hb.MIN_TRAIN + hb.DELAY - 1].isna().all() and f.iloc[hb.MIN_TRAIN + hb.DELAY - 1:].notna().all()
    y2 = y.copy()
    y2.iloc[-hb.DELAY:] += 100.0                          # outcomes of the last five survey quarters are not known at the last date
    assert np.isclose(hb.elastic_net_forecasts(y2, X, 40, 0.01, 0.5).iloc[-1], f.iloc[-1])
    y2.iloc[-hb.DELAY - 1] += 100.0                       # the one before is
    assert not np.isclose(hb.elastic_net_forecasts(y2, X, 40, 0.01, 0.5).iloc[-1], f.iloc[-1])
    assert np.sqrt(((f - y) ** 2).mean()) < 0.5


def test_selection_follows_the_candidate_that_was_better_on_known_outcomes():
    y, X = _data()
    good, bad = y + 0.1, y + 3.0
    cands = pd.DataFrame({"bad": bad, "good": good, "worse": y - 5.0})
    picked = hb.select_in_real_time(cands, y)
    assert np.isclose(picked.iloc[0], cands["good"].iloc[0])            # the default is the middle candidate
    assert np.allclose(picked.iloc[20:], good.iloc[20:])
    flipped = cands.copy()
    flipped.iloc[-1] = [0.0, 50.0, 0.0]                                 # the current forecasts do not enter the choice
    assert hb.select_in_real_time(flipped, y).iloc[-1] == 50.0


def test_machine_around_a_base_adds_the_base_back():
    y, X = _data()
    base = pd.Series(1.5, index=y.index)
    f = hb.machine(y, X, base).dropna()
    assert np.sqrt(((f - y[f.index]) ** 2).mean()) < 0.6


def test_rolling_line_removes_a_constant_bias():
    y, _ = _data()
    s = y + 1.0
    f = hb.rolling_line(y, s).dropna()
    assert np.abs(f - y[f.index]).max() < 1e-6


def test_staff_forecast_takes_the_last_one_before_the_date_and_shifts_the_horizon(tmp_path):
    folder = tmp_path / "surveys" / "greenbook"
    folder.mkdir(parents=True)
    cols = {f"gPCPIF{h}": [float(h), 10.0 + h, 20.0 + h] for h in range(10)}
    g = pd.DataFrame({"DATE": [1999.4, 2000.1, 2000.1], **cols, "GBdate": [19991215, 20000126, 20000315]})
    with pd.ExcelWriter(folder / "GBweb_Row_Format.xlsx") as w:
        g.to_excel(w, sheet_name="gPCPI", index=False)
    q = pd.Period("2000Q1", freq="Q")
    mean = lambda v: 100 * (np.prod(1 + np.array(v) / 100) ** 0.25 - 1)
    got = hb.staff_forecast(str(tmp_path), pd.Series({q: pd.Timestamp("2000-02-15")}))
    assert np.isclose(got[q], mean([11.0, 12.0, 13.0, 14.0]))            # made in the survey quarter: F1 to F4
    early = hb.staff_forecast(str(tmp_path), pd.Series({q: pd.Timestamp("2000-01-10")}))
    assert np.isclose(early[q], mean([2.0, 3.0, 4.0, 5.0]))              # made the quarter before: F2 to F5
    assert hb.staff_forecast(str(tmp_path), pd.Series({q: pd.Timestamp("1999-01-10")})).isna().all()
