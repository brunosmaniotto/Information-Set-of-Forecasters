"""Is the accuracy of the SPF median the forecasters' or the crowd's?

    python -m Code.Recursive_Evaluation.run_spf_individuals

Uses the individual one-year CPI forecasts and the output of
run_inflation_race (the model forecasts by quarter). Three questions:

    individuals   For each forecaster with enough answers, the root mean
                  squared error over the quarters answered, against the
                  median and against each model over the same quarters.
    crowd         The error of the median of k forecasters drawn at random
                  each quarter, for k from one to all.
    persistence   Whether the forecasters who were more accurate than the
                  median over the previous years stay more accurate: the
                  median of the past top third against the median of all.
    departures    The weight that one forecaster's answer earns next to
                  the median of the others and next to each model, pooled
                  over forecasters: the slope of realized inflation less
                  the other forecast on the answer less the other forecast.

Writes individuals_<period>.csv, individuals_summary.csv, crowd.csv,
persistence.csv and departures.csv to Output/InflationRace.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats
from . import survey_date as sd
from .run_inflation_race import PERIODS

MODELS = ["glide path", "small VAR", "Phillips curves", "machine learning, no survey", "average of the models"]


def individual_panel(raw_dir: str) -> pd.DataFrame:
    """One-year CPI forecasts, quarters in rows and forecasters in columns."""
    x = pd.read_excel(f"{raw_dir}/surveys/spf/Individual_CPI.xlsx", engine="calamine")
    for c in x.columns:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x["q"] = pd.PeriodIndex.from_fields(year=x.YEAR.astype(int), quarter=x.QUARTER.astype(int), freq="Q")
    x["one"] = 100 * (((1 + x.CPI3 / 100) * (1 + x.CPI4 / 100) * (1 + x.CPI5 / 100) * (1 + x.CPI6 / 100)) ** 0.25 - 1)
    return x.dropna(subset=["one"]).pivot_table(index="q", columns="ID", values="one")


def individual_scores(panel: pd.DataFrame, others: pd.DataFrame, realized: pd.Series, min_answers: int) -> pd.DataFrame:
    """Each forecaster's error and the error of every other forecast over the quarters that forecaster answered."""
    rows = []
    for fid in panel.columns:
        f = panel[fid].dropna()
        m = pd.concat([f.rename("own"), others, realized.rename("realized")], axis=1, join="inner").dropna()
        if len(m) < min_answers:
            continue
        row = {"id": fid, "n": len(m), "rmse": stats.rmse(m.realized.to_numpy(), m.own.to_numpy())}
        for c in others.columns:
            row[f"ratio to {c}"] = row["rmse"] / stats.rmse(m.realized.to_numpy(), m[c].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def crowd_curve(panel: pd.DataFrame, realized: pd.Series, sizes, draws: int = 500, seed: int = 0) -> pd.DataFrame:
    """Root mean squared error of the median of k forecasters drawn at random each quarter."""
    rng = np.random.default_rng(seed)
    quarters = [q for q in panel.index if q in realized.index and np.isfinite(realized[q])]
    values = {q: panel.loc[q].dropna().to_numpy() for q in quarters}
    rows = []
    for k in sizes:
        se = np.zeros(draws)
        for q in quarters:
            v = values[q]
            kk = len(v) if k is None else min(k, len(v))
            picks = np.array([np.median(rng.choice(v, kk, replace=False)) for _ in range(draws)])
            se += (picks - realized[q]) ** 2
        rows.append({"k": "all" if k is None else k, "rmse": float(np.sqrt(se / len(quarters)).mean()), "quarters": len(quarters)})
    return pd.DataFrame(rows)


def past_top_median(panel: pd.DataFrame, realized: pd.Series, delay: int = 5, window: int = 24,
                    min_answers: int = 8, share: float = 1 / 3) -> pd.Series:
    """Median forecast of the forecasters whose squared error, relative to the median's, was lowest over
    the last `window` quarters whose outcome was known `delay` quarters later."""
    consensus = panel.median(axis=1)
    realized = realized.reindex(panel.index)
    rel = panel.sub(realized, axis=0) ** 2 - ((consensus - realized) ** 2).to_numpy()[:, None]
    out = pd.Series(np.nan, index=panel.index)
    for i, q in enumerate(panel.index):
        known = rel.iloc[max(0, i - delay - window + 1):max(0, i - delay + 1)]
        now = panel.loc[q].dropna()
        score = known[now.index].mean()[known[now.index].notna().sum() >= min_answers].sort_values()
        if len(score) < 6:
            continue
        top = score.index[:max(2, int(round(share * len(score))))]
        out[q] = now[top].median()
    return out


def leave_one_out_median(v: np.ndarray) -> np.ndarray:
    """For each answer, the median of the other answers of the quarter."""
    n = len(v)
    order = np.argsort(v, kind="stable")
    w = v[order]
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    if n % 2:                                   # n - 1 even: mean of the two middle values that remain
        h = n // 2
        low = np.where(rank < h, w[h], w[h - 1])
        high = np.where(rank <= h, w[h + 1], w[h])
        return (low + high) / 2
    h = n // 2                                  # n - 1 odd: one middle value remains
    return np.where(rank < h, w[h], w[h - 1])


def _slope(y: np.ndarray, x: np.ndarray) -> float:
    xc = x - x.mean()
    return float(xc @ y / (xc @ xc))


def pooled_weight(panel: pd.DataFrame, other, realized: pd.Series, lags: int = 4, draws: int = 500, seed: int = 0) -> dict:
    """Weight on one forecaster next to another forecast, pooled over forecasters.

    Regression of realized - other on a constant and answer - other, one row per answer. `other` is a
    series by quarter, or None for the median of the other forecasters of the quarter. Standard errors
    sum the scores within each quarter and allow correlation across `lags` quarters.

    Next to the median of the others the weight is positive even when the answers are interchangeable,
    because one more answer improves a median. `null` is the mean weight in artificial panels in which
    they are interchangeable by construction: each quarter's answers are redrawn with replacement, and
    the outcome is that quarter's median before the redraw plus the error of the median of another
    quarter drawn at random. `p_null` is the share of such panels with a weight at least as large as
    the one found."""
    realized = realized.reindex(panel.index)
    ys, xs, qs, es, vs = [], [], [], [], []
    for q in panel.index:
        v = panel.loc[q].dropna().to_numpy()
        if not np.isfinite(realized[q]) or len(v) < 3:
            continue
        if other is None:
            o = leave_one_out_median(v)
        elif q in other.index and np.isfinite(other[q]):
            o = np.full(len(v), other[q])
        else:
            continue
        ys.append(realized[q] - o); xs.append(v - o); qs.append(np.full(len(v), len(es)))
        es.append(realized[q] - np.median(v)); vs.append(v)
    y, x, g = np.concatenate(ys), np.concatenate(xs), np.concatenate(qs)
    X = np.column_stack([np.ones(len(y)), x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = X * (y - X @ b)[:, None]
    s = np.array([u[g == k].sum(axis=0) for k in range(len(es))])
    S = s.T @ s
    for L in range(1, lags + 1):
        G = s[L:].T @ s[:-L]
        S += (1 - L / (lags + 1)) * (G + G.T)
    bread = np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(bread @ S @ bread))
    res = {"weight": float(b[1]), "se": float(se[1]), "answers": len(y), "quarters": len(es)}
    if other is None:
        rng = np.random.default_rng(seed)
        e = np.array(es)
        null = np.empty(draws)
        for d in range(draws):
            shuffled = rng.permutation(e)
            yy, xx = [], []
            for k, v in enumerate(vs):
                w = rng.choice(v, len(v))
                o = leave_one_out_median(w)
                yy.append(np.median(v) + shuffled[k] - o); xx.append(w - o)
            null[d] = _slope(np.concatenate(yy), np.concatenate(xx))
        res["null"], res["p_null"] = float(null.mean()), float((null >= b[1]).mean())
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--out-dir", default="Output/InflationRace")
    ap.add_argument("--min-answers", type=int, default=20)
    args = ap.parse_args()
    raw = str(Path(args.data_dir) / "raw")
    out = Path(args.out_dir)
    F = pd.read_csv(out / "forecasts_SPF.csv", index_col=0)
    F.index = pd.PeriodIndex(F.index, freq="Q")
    panel = individual_panel(raw)
    _, realized = sd.realized_inflation(raw)
    consensus = panel.median(axis=1)
    others = pd.concat([consensus.rename("median of forecasters"), F[MODELS]], axis=1)

    summary, crowd, persistence, departures = [], [], [], []
    top = past_top_median(panel, realized)
    for per, (a, z) in PERIODS.items():
        window = panel[a:z]
        scores = individual_scores(window, others[a:z], realized, args.min_answers if per != "2020-2024" else 12)
        scores.assign(period=per).to_csv(out / f"individuals_{per}.csv", index=False)
        row = {"period": per, "forecasters": len(scores), "median answers": float(scores.n.median()) if len(scores) else np.nan}
        for c in others.columns:
            r = scores[f"ratio to {c}"]
            row[f"share beating {c}"] = float((r < 1).mean())
            row[f"median ratio to {c}"] = float(r.median())
        summary.append(row)
        c = crowd_curve(window, realized, [1, 2, 3, 5, 10, 20, None]).assign(period=per)
        m = F[a:z].dropna(subset=["realized"])
        for name in ["survey"] + MODELS:
            g = m.dropna(subset=[name])
            c[f"rmse {name}"] = stats.rmse(g.realized.to_numpy(), g[name].to_numpy())
        crowd.append(c)
        g = pd.concat([top.rename("top"), consensus.rename("all"), realized.rename("realized")], axis=1).sort_index()[a:z].dropna()
        persistence.append({"period": per, "n": len(g), "rmse past top third": stats.rmse(g.realized.to_numpy(), g.top.to_numpy()),
                            "rmse median of all": stats.rmse(g.realized.to_numpy(), g["all"].to_numpy()),
                            "p top beats all": stats.diebold_mariano(g.realized.to_numpy(), g.top.to_numpy(), g["all"].to_numpy(), 5)["p_value"],
                            "p all beats top": stats.diebold_mariano(g.realized.to_numpy(), g["all"].to_numpy(), g.top.to_numpy(), 5)["p_value"]})
        for name, o in [("median of the other forecasters", None)] + [(c, F[c]) for c in MODELS]:
            departures.append({"period": per, "next to": name, **pooled_weight(window, o, realized)})
    pd.DataFrame(departures).to_csv(out / "departures.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "individuals_summary.csv", index=False)
    pd.concat(crowd).to_csv(out / "crowd.csv", index=False)
    pd.DataFrame(persistence).to_csv(out / "persistence.csv", index=False)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(summary).round(2).T.to_string())
    print(pd.concat(crowd).round(2).to_string(index=False))
    print(pd.DataFrame(persistence).round(3).to_string(index=False))
    print(pd.DataFrame(departures).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
