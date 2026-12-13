"""Targets, information sets and data assembly for the recursive evaluation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TargetSpec:
    """A forecast target and when its values become known.

    Attributes:
        name: Target name used in outputs.
        file: CSV under Input/Data/processed that holds the column.
        column: Column name in that file.
        delay: Quarters between the quarter a value refers to and the first
            quarter in which it can be used. Survey series are known one
            quarter later (delay 1). A forecast error for an h-quarter-ahead
            forecast made in quarter s is known once inflation through s + h
            has been published, which the features place in quarter s + h + 1
            (delay h + 1).
        kind: "level", "disagreement", "gap", "error" or "realized"
            (realized inflation over the survey horizon, for comparing the
            surveys with model forecasts of the same object).
        survey_column: For errors, the survey forecast whose error this is.
    """

    name: str
    file: str
    column: str
    delay: int
    kind: str
    survey_column: Optional[str] = None


HEADLINE_TARGETS: List[TargetSpec] = [
    TargetSpec("michigan_1yr", "survey_levels.csv", "michigan_1yr", 1, "level"),
    TargetSpec("michigan_5yr", "survey_levels.csv", "michigan_5yr", 1, "level"),
    TargetSpec("spf_1yr", "survey_levels.csv", "spf_1yr", 1, "level"),
    TargetSpec("spf_10yr", "survey_levels.csv", "spf_10yr", 1, "level"),
    TargetSpec("michigan_1yr_std", "michigan_disagreement.csv", "michigan_1yr_std", 1, "disagreement"),
    TargetSpec("michigan_5yr_std", "michigan_disagreement.csv", "michigan_5yr_std", 1, "disagreement"),
    TargetSpec("spf_1yr_std", "spf_disagreement.csv", "spf_1yr_std", 1, "disagreement"),
    TargetSpec("spf_10yr_std", "spf_10yr_disagreement.csv", "spf_10yr_std", 1, "disagreement"),
    TargetSpec("household_vs_professional_1yr", "intersurvey_heterogeneity.csv",
               "household_vs_professional_1yr", 1, "gap"),
    TargetSpec("michigan_1yr_error", "survey_errors.csv", "michigan_1yr_error", 5, "error", "michigan_1yr"),
    TargetSpec("spf_1yr_error", "survey_errors.csv", "spf_1yr_error", 5, "error", "spf_1yr"),
    TargetSpec("michigan_5yr_error", "survey_errors.csv", "michigan_5yr_error", 21, "error", "michigan_5yr"),
    TargetSpec("spf_10yr_error", "survey_errors.csv", "spf_10yr_error", 41, "error", "spf_10yr"),
]

# Realized inflation over each survey horizon, dated at the forecast origin.
# A model forecast of these, made with the data of quarter t, is the real-time
# counterpart of the survey forecast made in t.
REALIZED_TARGETS: List[TargetSpec] = [
    TargetSpec("realized_1yr", "survey_errors.csv", "realized_1yr", 5, "realized"),
    TargetSpec("realized_5yr", "survey_errors.csv", "realized_5yr", 21, "realized"),
    TargetSpec("realized_10yr", "survey_errors.csv", "realized_10yr", 41, "realized"),
]

TARGETS: Dict[str, TargetSpec] = {t.name: t for t in HEADLINE_TARGETS + REALIZED_TARGETS}

SAMPLE_START = pd.Period("1992Q1", freq="Q")
# Errors realized more than this many quarters after the forecast are too
# stale to serve as a regressor; requiring them would also discard the first
# `delay` quarters of a short sample. They remain available as a benchmark.
LONG_DELAY = 8
EVAL_SHARE = 0.30


def _read_quarterly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "quarter" in df.columns:
        idx = pd.PeriodIndex(df["quarter"].astype(str), freq="Q")
    else:
        idx = pd.PeriodIndex(pd.to_datetime(df["date"]), freq="Q")
    df = df.drop(columns=[c for c in ("date", "quarter") if c in df.columns])
    df.index = idx
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_features(data_dir: Path) -> pd.DataFrame:
    """Load the un-imputed feature panel and carry the last value forward.

    Carrying forward uses only the past. Values that are missing because a
    series has not started yet stay missing here; they are handled at each
    estimation date from the data available on that date (see impute_block).
    """
    features = _read_quarterly(Path(data_dir) / "processed" / "features.csv")
    return features.ffill()


@dataclass
class TargetData:
    """Arrays for one target, aligned on quarters."""

    spec: TargetSpec
    quarters: pd.PeriodIndex
    y: np.ndarray
    X: np.ndarray               # macro features (may contain NaN before a series starts)
    feature_names: List[str]
    own: np.ndarray             # own-history regressors known at the forecast date
    own_names: List[str]
    base: np.ndarray            # known value the change target is measured from
    last_known: np.ndarray      # y[t - delay]; NaN where it does not exist yet
    eval_start: int             # first row of the evaluation sample


MIN_FIRST_TRAIN = 30


def build_target_data(spec: TargetSpec, data_dir: Path,
                      features: Optional[pd.DataFrame] = None,
                      eval_start: Optional[str] = None,
                      feature_lead: int = 0) -> TargetData:
    """Assemble the data for one target.

    Own-history regressors, all known in the forecast quarter t:
      * survey series, disagreement and gaps: the value one quarter ago and
        its latest change;
      * realized inflation: current year-over-year inflation and its change;
      * forecast errors: the survey forecast being made in t, its revision
        from t - 1 and, at horizons up to two years, the latest realized
        error (delay quarters ago).
    """
    data_dir = Path(data_dir)
    if features is None:
        features = load_features(data_dir)
    if feature_lead:
        # DIAGNOSTIC ONLY: gives quarter t the features of quarter t + lead,
        # which were not available in t. Used to bound how much a timing
        # mismatch between a survey and the feature vintage can matter.
        features = features.shift(-feature_lead)
    raw = _read_quarterly(data_dir / "processed" / spec.file)
    y_full = raw[spec.column]

    frame = pd.DataFrame({"y": y_full})
    d = spec.delay
    if spec.kind == "error":
        levels = _read_quarterly(data_dir / "processed" / "survey_levels.csv")
        survey = levels[spec.survey_column].reindex(frame.index)
        if d <= LONG_DELAY:
            frame["own_last_error"] = y_full.shift(d)
        frame["own_survey_forecast"] = survey
        frame["own_survey_revision"] = survey - survey.shift(1)
        frame["base"] = 0.0
    elif spec.kind == "realized":
        # Year-over-year inflation as known in quarter t. The no-change
        # forecast built from it is the Atkeson-Ohanian benchmark.
        errors = _read_quarterly(data_dir / "processed" / "survey_errors.csv")
        current = errors["realized_1yr"].shift(5).reindex(frame.index)
        frame["own_current_inflation"] = current
        frame["own_current_inflation_change"] = current - current.shift(1)
        frame["base"] = current
    else:
        frame["own_lag"] = y_full.shift(d)
        frame["own_lag_change"] = y_full.shift(d) - y_full.shift(d + 1)
        frame["base"] = frame["own_lag"]

    frame["last_known"] = frame["base"] if spec.kind == "realized" else y_full.shift(d)
    frame = frame.join(features, how="inner")
    frame = frame[frame.index >= SAMPLE_START]
    frame = frame.dropna(subset=["y"])
    n_all = len(frame)
    # Evaluation sample: the last 30 percent of the quarters with a realized
    # target, fixed before rows without own history are dropped.
    eval_start_quarter = frame.index[int(round(n_all * (1 - EVAL_SHARE)))]
    if eval_start is not None:
        # A fixed start, moved later if needed so that the first estimation
        # has at least MIN_FIRST_TRAIN rows with a known target.
        earliest = frame.index[min(d + MIN_FIRST_TRAIN + 2, n_all - 8)]
        eval_start_quarter = max(pd.Period(eval_start, freq="Q"), earliest)
    own_names = [c for c in frame.columns if c.startswith("own_")]
    frame = frame.dropna(subset=own_names)
    steps = np.diff(frame.index.asi8) if len(frame) > 1 else np.array([1])
    if not np.all(steps == 1):
        raise ValueError(f"{spec.name}: quarters are not consecutive")

    feature_names = list(features.columns)
    return TargetData(
        spec=spec,
        quarters=frame.index,
        y=frame["y"].to_numpy(float),
        X=frame[feature_names].to_numpy(float),
        feature_names=feature_names,
        own=frame[own_names].to_numpy(float),
        own_names=own_names,
        base=frame["base"].to_numpy(float),
        last_known=frame["last_known"].to_numpy(float),
        eval_start=int(np.searchsorted(frame.index, eval_start_quarter)),
    )


def impute_block(X_train: np.ndarray, X_test: np.ndarray, min_share: float = 0.8):
    """Fill missing feature values using the training rows only.

    A feature is kept if it is observed in at least `min_share` of the
    training rows and varies there. Remaining gaps are filled with the
    training mean. Returns (X_train, X_test, kept_column_indices).
    """
    observed = np.mean(~np.isnan(X_train), axis=0)
    with np.errstate(invalid="ignore"):
        spread = np.nanstd(np.where(np.isnan(X_train), np.nan, X_train), axis=0)
    keep = np.where((observed >= min_share) & (np.nan_to_num(spread) > 1e-12))[0]
    Xtr = X_train[:, keep].copy()
    Xte = X_test[:, keep].copy()
    means = np.nanmean(Xtr, axis=0)
    for j in range(Xtr.shape[1]):
        Xtr[np.isnan(Xtr[:, j]), j] = means[j]
        Xte[np.isnan(Xte[:, j]), j] = means[j]
    return Xtr, Xte, keep
