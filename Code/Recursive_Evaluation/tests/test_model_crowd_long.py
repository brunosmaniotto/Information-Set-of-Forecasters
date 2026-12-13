"""Tests of the long-sample crowd of models."""
import numpy as np
import pandas as pd

from Code.Recursive_Evaluation import run_model_crowd_long as lc


def _series(n=420, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1960-01", periods=n, freq="M")
    infl = pd.Series(3 + np.cumsum(rng.normal(scale=0.2, size=n)), index=idx)
    d = pd.DataFrame({"infl": infl, "u": 6 + rng.normal(size=n).cumsum() * 0.05, "ip": rng.normal(size=n), "emp": rng.normal(size=n)}, index=idx)
    extra = pd.DataFrame({"y10": infl + 2, "y3m": infl + 1, "oil": np.exp(rng.normal(scale=0.05, size=n).cumsum()), "mich": infl + 0.5}, index=idx)
    extra.loc[:"1977-12", "mich"] = np.nan
    return d, extra


def test_survey_date_uses_the_deadline_when_known_and_the_middle_month_before():
    deadlines = pd.Series({pd.Period("1990Q2", freq="Q"): pd.Timestamp("1990-08-23"), pd.Period("1995Q1", freq="Q"): pd.Timestamp("1995-02-21")})
    assert lc.survey_date(pd.Period("1995Q1", freq="Q"), deadlines, 10) == pd.Timestamp("1995-02-21")
    assert lc.survey_date(pd.Period("1990Q2", freq="Q"), deadlines, 10) == pd.Timestamp("1990-05-10")      # listed, but before the first reliable one
    assert lc.survey_date(pd.Period("1981Q3", freq="Q"), deadlines, 20) == pd.Timestamp("1981-08-20")


def test_predictors_use_no_month_after_the_one_stated():
    d, extra = _series()
    core = np.log(pd.Series(np.exp(np.cumsum(d.infl / 1200)), index=d.index))
    cut = pd.Period("1990-06", freq="M")
    full = lc.predictors(d, core, extra, ahead=1)
    short = lc.predictors(d[:cut], core[:cut], extra[:cut + 1], ahead=1)
    pd.testing.assert_frame_equal(full.loc[:cut], short)
    assert full.loc[cut, "y10"] == extra.y10[cut + 1] and full.loc[cut, "mich"] == extra.mich[cut + 1]
    assert lc.predictors(d, core, extra, ahead=0).loc[cut, "y10"] == extra.y10[cut]


def test_direct_models_wait_for_the_household_survey_and_use_known_outcomes():
    d, extra = _series()
    core = np.log(pd.Series(np.exp(np.cumsum(d.infl / 1200)), index=d.index))
    early = pd.Period("1981-06", freq="M")
    x = lc.predictors(d[:early], core[:early], extra[:early], 0)
    a = lc.direct_models(x, d[:early], None)
    assert len(a) == len(lc.CURVES) + len(lc.SETS) * len(lc.LEARNERS) and all(np.isfinite(v) for v in a.values())
    # the household survey has under ten years of outcomes in 1981: past inflation stands in, so the curve equals an autoregression
    X = np.column_stack([np.ones(len(x)), x.p12])
    z = d[:early].infl.rolling(lc.HORIZON).mean().shift(-lc.HORIZON).reindex(x.index)
    keep = z.notna().to_numpy()
    b = np.linalg.lstsq(X[keep], z[keep].to_numpy(), rcond=None)[0]
    assert np.isclose(a["direct: curve, inflation, household survey"], b[0] + b[1] * x.p12.iloc[-1])
    # the regression has one row per month whose fifteen-month outcome is complete, and no later month
    assert keep.sum() == len(x) - lc.HORIZON and not keep[-lc.HORIZON:].any()


def test_names_mark_the_models_that_use_the_household_survey_and_more_than_four_series():
    assert lc.uses_household_survey("glide: 0.46, household survey") and not lc.uses_household_survey("glide: 0.46, slow average")
    assert lc.four_series_only("direct: curve, inflation, unemployment, since 1960")
    assert lc.four_series_only("var: four variables, 12 lags, last twenty years") and lc.four_series_only("past: headline")
    for name in ("direct: ridge, wide, since 1960", "direct: curve, inflation, ten-year yield, since 1960", "past: core",
                 "direct: curve, inflation, unemployment, oil, last twenty years", "survey: household survey"):
        assert not lc.four_series_only(name)
