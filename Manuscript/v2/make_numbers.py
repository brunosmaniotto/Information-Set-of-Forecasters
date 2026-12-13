"""Every number and table of Manuscript/v2/paper.tex, from the result files.

    PYTHONPATH=. python Manuscript/v2/make_numbers.py

Run after run_noise_filter, run_noise_filter_groups, run_preliminary --exact,
run_slopes_disagreement, run_inflation_race, run_spf_individuals, run_model_crowd, run_model_crowd_long (and again with
`--early-day 20 --prefix long20`), run_hybrid_benchmarks,
run_survey_date (to 2026, into Output/SurveyDate_2026; the error targets, into
Output/SurveyDate_errors_v3; and `--targets michigan_1yr michigan_5yr --cutoffs -1
--out-dir Output/SurveyDate_release`, the day before each preliminary release). The text writes \\N{key};
a key that this script did not define stops the LaTeX run.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from Code.Recursive_Evaluation import stats

HERE = Path(__file__).parent
OUT = Path("Output")
N = {}


def signed(v, d=2):
    s = f"{abs(v):.{d}f}"
    return ("$-$" + s) if v < 0 and float(s) != 0 else s


def pval(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# ---- the preliminary release, exact timing ---------------------------------------------
ex = pd.read_csv(OUT / "Preliminary" / "exact" / "results.csv")
FILT = {"fx": "fixed variance, pump", "mv": "moving variance, pump", "fxn": "fixed variance, no pump", "mvn": "moving variance, no pump"}
PER = {"0224": "2002-2024", "0219": "2002-2019", "2024": "2020-2024", "2526": "2025-2026", "0226": "2002-2026", "9401": "1994-2001"}
for h, target in (("1", "michigan_1yr"), ("5", "michigan_5yr")):
    for fk, fl in FILT.items():
        for pk, pl in PER.items():
            r = ex[(ex.target == target) & (ex["filter"] == fl) & (ex.share == "0.6") & (ex.period == pl)]
            if r.empty:
                continue
            r = r.iloc[0]
            k = f"{h}.{fk}.{pk}"
            N["bp." + k] = signed(r.before_gain_on_preliminary); N["bpp." + k] = pval(r.before_p)
            N["bf." + k] = signed(r.before_gain_on_final)
            if fk == "mv" and f"bp.{h}.fx.{pk}" in N:  # the two filters in one phrase: "0.25" if they agree, "0.31 to 0.32" if not
                lo, hi = sorted([N[f"bp.{h}.fx.{pk}"], N["bp." + k]], key=lambda v: float(v.replace("$-$", "-")))
                N[f"bpr.{h}.{pk}"] = lo if lo == hi else f"{lo} to {hi}"
                lo, hi = sorted([N[f"bf.{h}.fx.{pk}"], N["bf." + k]], key=lambda v: float(v.replace("$-$", "-")))
                N[f"bpr.f.{h}.{pk}"] = lo if lo == hi else f"{lo} to {hi}"
            N["ag." + k] = signed(r.gain); N["ap." + k] = pval(r.p)
            N["sl." + k] = signed(r.slope); N["tt." + k] = f"{r.t:.1f}"; N["rr." + k] = f"{100 * r.r2:.0f}"
            N["w." + k] = f"{r.implied_weight:.2f}"; N["tp." + k] = signed(r.gain_toward_previous)
            if fk == "mv":
                p = f"{h}.{pk}"
                N["n." + p] = f"{int(r.n)}"; N["sdrev." + p] = f"{r.sd_revision:.2f}"; N["zero." + p] = f"{100 * r.share_zero:.0f}"
                N["pvn." + p] = f"{100 * r.preliminary_vs_no_change:.0f}"; N["tw." + p] = f"{r.t_within_month_pump:.1f}"
                N["sw." + p] = f"{10 * r.slope_within_month_pump:.2f}"
        for share, sk in (("0.5", "half"), ("0.6, then 0.42 on the web", "web")):
            r = ex[(ex.target == target) & (ex["filter"] == FILT["mv"]) & (ex.share == share) & (ex.period == "2002-2026")].iloc[0]
            N[f"ag.{h}.mv.0226.{sk}"] = signed(r.gain)
            r = ex[(ex.target == target) & (ex["filter"] == FILT["mv"]) & (ex.share == share) & (ex.period == "2002-2024")].iloc[0]
            N[f"ag.{h}.mv.0224.{sk}"] = signed(r.gain)

# ---- sampling error and the benchmarks (information of day 21) ----------------------------
sc = pd.read_csv(OUT / "NoiseFilter" / "scores.csv"); sc = sc[sc.statistic == "median"]
for h, series in (("1", "michigan_1yr"), ("5", "michigan_5yr")):
    g = sc[sc.series == series].set_index("forecast")
    N["noise." + h] = f"{100 * g['noise_share_of_change'].iloc[0]:.0f}"
    N["own." + h] = signed(g.loc["own past", "r2_2002-2024"]); N["pumprule." + h] = signed(g.loc["pump rule", "r2_2002-2024"])
    N["d21." + h] = signed(g.loc["filter, pump", "r2_2002-2024"])
    for per in ("2002-2007", "2008-2014", "2015-2019", "2020-2024", "2025"):
        N[f"d21.{h}.{per[2:4]}"] = signed(g.loc["filter, pump", f"r2_{per}" if per != "2025" else "r2_2025"])
    boot = pd.read_csv(OUT / "NoiseFilter" / f"bootstrap_{series}_median.csv", index_col=0)["2002-01":"2024-12"]
    N["se." + h] = f"{boot['se'].mean():.2f}"; N["nresp." + h] = f"{boot['n'].mean():.0f}"

for name, file in (("fixed", "split_sample.csv"), ("moving", "split_sample_ucsv.csv")):
    sp = pd.read_csv(OUT / "NoiseFilter" / file)
    sp = sp[(sp.variant == "pump") & (sp.period == "2002-2024")]
    for h, series in (("1", "michigan_1yr"), ("5", "michigan_5yr")):
        m = sp[sp.series == series][["mse_raw", "mse_filtered"]].mean()
        N[f"cut.{h}.{name}"] = f"{100 * (1 - (m.mse_filtered - m.mse_raw / 2) / (m.mse_raw / 2)):.0f}"
        by_seed = sp[sp.series == series]
        N[f"cutwins.{h}.{name}"] = f"{int((by_seed.mse_filtered < by_seed.mse_raw).sum())}"
        N["nsplit"] = f"{by_seed.seed.nunique()}"

gf = pd.read_csv(OUT / "NoiseFilterGroups" / "scores.csv"); gm = pd.read_csv(OUT / "NoiseFilter" / "groups_ucsv.csv")
for h, series in (("1", "michigan_1yr"), ("5", "michigan_5yr")):
    a = gf[(gf.series == series) & (gf.group != "all") & (gf.forecast == "filter, pump")]["r2_2002-2024"]
    b = gm[(gm.series == series) & (gm.group != "all") & (gm.forecast == "moving variance, pump")]["2002-2024"]
    N[f"gpos.{h}.fx"] = f"{int((a > 0).sum())}"; N[f"gmed.{h}.fx"] = signed(a.median()); N["ngroups"] = f"{len(a)}"
    N[f"gpos.{h}.mv"] = f"{int((b > 0).sum())}"; N[f"gmed.{h}.mv"] = signed(b.median())
    c = gm[(gm.series == series) & (gm.group != "all") & (gm.forecast == "moving variance, pump")]["2026"]
    N[f"gpos26.{h}.mv"] = f"{int((c > 0).sum())}"

# ---- what moves each survey, and efficiency ---------------------------------------------------
sv = pd.read_csv(OUT / "SurveyDate_2026" / "results.csv")
TARGETS = [("michigan_1yr", "Michigan, one year"), ("michigan_5yr", "Michigan, long run"), ("spf_1yr", "SPF, one year"), ("spf_10yr", "SPF, ten years")]
SETS = [("pump", "Pump price alone"), ("energy", "Energy prices"), ("consumer_prices", "Consumer prices"), ("food", "Food prices"),
        ("labor", "Labor market"), ("activity", "Activity"), ("financial", "Financial markets"), ("other_survey", "The other survey"),
        ("news", "News indexes"), ("all", "All variables")]
# Michigan: information of the day before each month's preliminary release (cutoff -1).
# SPF: information of the survey deadline (cutoff 0).
RUNS = {"michigan": ("SurveyDate_release", -1), "spf": ("SurveyDate_2026", 0)}
fc = pd.concat([pd.read_csv(OUT / d / "forecasts.csv").query("cutoff == @c") for d, c in RUNS.values()])


def bench(t, name):
    d, cut = RUNS[t.split("_")[0]]
    r = json.loads((OUT / d / "tasks" / f"{t}__{cut}__own__{name}.json").read_text())
    return pd.Series(r["forecasts"], index=r["periods"])


def gains(t, key, model, last_year):
    """Gain over no-change and over the survey's own past, with p-values, up to a last year."""
    g = fc[(fc.target == t) & (fc.feature_set == key) & (fc.model == model)].set_index("period")
    g = g[g.index.str[:4].astype(int) <= last_year]
    y, f = g.actual.to_numpy(), g.forecast.to_numpy()
    nc, ar = bench(t, "no_change")[g.index].to_numpy(), bench(t, "ar_direct")[g.index].to_numpy()
    return {"gain": stats.oos_r2(y, f, nc), "p": stats.diebold_mariano(y, f, nc)["p_value"],
            "own": stats.oos_r2(y, ar, nc), "gain_own": stats.oos_r2(y, f, ar),
            "p_own": stats.diebold_mariano(y, f, ar)["p_value"], "n": len(y)}


lines = []
for last, tag in ((2024, ""), (2026, "26")):
    for t, _ in TARGETS:
        r = gains(t, "all", "median_of_models", last)
        N[f"ownsv{tag}.{t}"] = signed(r["own"]); N[f"all{tag}.{t}"] = signed(r["gain"]); N[f"allp{tag}.{t}"] = pval(r["p"])
        N[f"allown{tag}.{t}"] = signed(r["gain_own"]); N[f"allownp{tag}.{t}"] = pval(r["p_own"]); N[f"nsv{tag}.{t}"] = str(r["n"])
        r = gains(t, "pump", "ols", last)
        N[f"pump{tag}.{t}"] = signed(r["gain"]); N[f"pumpp{tag}.{t}"] = pval(r["p"])
lines.append("Own past readings only & " + " & ".join(N[f"ownsv.{t}"] for t, _ in TARGETS) + " \\\\\n\\midrule")
for key, label in SETS:
    cells = []
    for t, _ in TARGETS:
        r = gains(t, key, "ols" if key == "pump" else "median_of_models", 2024)
        cells.append(signed(r["gain"]) + ("*" if r["p"] < 0.05 else ""))
    lines.append(("\\midrule\n" if key == "all" else "") + label + " & " + " & ".join(cells) + " \\\\")
cells = []
for t, _ in TARGETS:
    r = gains(t, "all", "median_of_models", 2026)
    cells.append(signed(r["gain"]) + ("*" if r["p"] < 0.05 else ""))
lines.append("All variables, 2002--2026 & " + " & ".join(cells) + " \\\\")
head = " & " + " & ".join(l for _, l in TARGETS) + " \\\\\n\\midrule\n"
(HERE / "tables" / "information.tex").write_text("\\begin{tabular}{lcccc}\n\\toprule\n" + head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
N["nfeatures"] = f"{int(sv[sv.feature_set == 'all'].n_features.max())}"

er = pd.read_csv(OUT / "SurveyDate_errors_v3" / "results.csv")
for t, k in (("michigan_1yr_error", "m"), ("spf_1yr_error", "s"), ("michigan_1yr_error_first", "mf"), ("spf_1yr_error_first", "sf")):
    g = er[er.target == t]
    a = g[(g.feature_set == "all") & (g.model == "median_of_models")].iloc[0]
    N[f"eff.{k}"] = signed(a.r2_vs_zero); N[f"effbest.{k}"] = signed(g.r2_vs_zero.max()); N[f"effbestp.{k}"] = pval(g.loc[g.r2_vs_zero.idxmax(), "dm_p_vs_zero"])
    N[f"effpos.{k}"] = f"{int((g.r2_vs_zero > 0).sum())}"; N[f"effn.{k}"] = f"{len(g)}"; N[f"effminp.{k}"] = f"{g.dm_p_vs_zero.min():.2f}"

# ---- horizons and people: slopes, disagreement, the gap between the surveys ---------------------
hp = pd.read_csv(OUT / "SlopesDisagreement" / "scores.csv")
INFO = {"own past": "own", "pump": "pump", "energy": "energy", "consumer_prices": "cp", "all": "all", "other_survey": "other"}
HPER = {"2002-2024": "0224", "2002-2019": "0219", "2020-2024": "2024"}
for r in hp.itertuples():
    if r.period in HPER:
        N[f"hp.{r.target}.{INFO[r.information]}.{HPER[r.period]}"] = signed(r.gain)
        N[f"hpp.{r.target}.{INFO[r.information]}.{HPER[r.period]}"] = pval(r.p)
        N[f"hpe.{r.target}.{INFO[r.information]}.{HPER[r.period]}"] = "$<$ 0.001" if r.p < 0.001 else f"$=$ {r.p:.3f}"
        N[f"hpn.{r.target}"] = str(r.n) if r.period == "2002-2024" else N.get(f"hpn.{r.target}", "")
near = hp[hp.target.isin(["spf_slope_nowcast_1q", "spf_slope_nowcast_1yr", "spf_slope_nowcast_10yr"]) & (hp.information == "energy") & (hp.period == "2002-2024")].gain
N["hp.nowcastslopes.lo"], N["hp.nowcastslopes.hi"] = signed(near.min()), signed(near.max())
dn = pd.read_csv(OUT / "SlopesDisagreement" / "disagreement_noise.csv").set_index("series")
for name, r in dn.iterrows():
    k = name.replace("michigan_", "")
    N[f"dn.share.{k}"] = f"{100 * r.noise_share_of_change:.0f}"; N[f"dn.mean.{k}"] = f"{r['mean']:.1f}"
    for f in ("own_past", "filter_fixed", "filter_moving", "filter_moving_pump"):
        N[f"dn.{f}.{k}"] = signed(r[f"gain_{f}"]); N[f"dnp.{f}.{k}"] = pval(r[f"p_{f}"])


def cell(target, info, per="0224", p=True):
    key = f"{target}.{info}.{per}"
    if "hp." + key not in N:
        return "--"
    return N["hp." + key] + (f" ({N['hpp.' + key]})" if p else "")


SLOPES = [("Michigan: one year minus long run", "michigan_slope_1yr_5yr"), ("SPF: current quarter", "spf_nowcast"),
          ("SPF: current quarter minus next quarter", "spf_slope_nowcast_1q"), ("SPF: current quarter minus one year", "spf_slope_nowcast_1yr"),
          ("SPF: current quarter minus ten years", "spf_slope_nowcast_10yr"), ("SPF: next quarter minus ten years", "spf_slope_1q_10yr"),
          ("SPF: four quarters ahead minus ten years", "spf_slope_4q_10yr"), ("SPF: one year minus ten years", "spf_slope_1yr_10yr")]
out = ["\\begin{tabular}{lccccc}", "\\toprule", " & \\multicolumn{3}{c}{2002--2024} & 2002--2019 & 2020--2024 \\\\",
       "\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\\cmidrule(lr){6-6}", " & Own past & Energy prices & All variables & Energy prices & Energy prices \\\\", "\\midrule"]
for label, t in SLOPES:
    out.append(label + " & " + " & ".join([cell(t, "own", p=False), cell(t, "energy"), cell(t, "all"), cell(t, "energy", "0219", False), cell(t, "energy", "2024", False)]) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(HERE / "tables" / "slopes.tex").write_text("\n".join(out) + "\n")

out = ["\\begin{tabular}{lcccc}", "\\toprule", " & Sampling error (\\%) & Own past & All variables & Filter \\\\", "\\midrule",
       "\\multicolumn{5}{l}{\\emph{Households (Michigan), monthly}} \\\\"]
for label, st, h in (("Interquartile range, one year", "iqr", "1yr"), ("Interquartile range, long run", "iqr", "5yr"),
                     ("Standard deviation, one year", "sd", "1yr"), ("Standard deviation, long run", "sd", "5yr")):
    t = f"michigan_{st}_{h}"
    out.append("\\quad " + label + " & " + " & ".join([N[f"dn.share.{st}_{h}"], cell(t, "own", p=False), cell(t, "all"),
                                                      N[f"dn.filter_moving.{st}_{h}"] + f" ({N[f'dnp.filter_moving.{st}_{h}']})"]) + " \\\\")
out.append("\\multicolumn{5}{l}{\\emph{Professionals (SPF), quarterly}} \\\\")
for label, t in (("Interquartile range, one year", "spf_iqr_1yr"), ("Interquartile range, ten years", "spf_iqr_10yr")):
    out.append("\\quad " + label + " & -- & " + cell(t, "own", p=False) + " & " + cell(t, "all") + " & -- \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(HERE / "tables" / "disagreement.tex").write_text("\n".join(out) + "\n")

# ---- the surveys against model benchmarks for year-ahead inflation ------------------------------
race = pd.read_csv(OUT / "InflationRace" / "scores.csv")
RF = {"small VAR": "var", "smoothed inflation": "smooth", "glide path": "glide", "past-year inflation": "past",
      "Phillips curves": "pc", "machine learning, no survey": "ml", "average of the models": "avg",
      "machine learning correcting the survey": "mlc", "survey": "survey",
      "survey less its bias of the last ten years": "debias", "Michigan reading known at the deadline": "mich"}
RS = {"Michigan": "m", "SPF": "s"}
for r in race.itertuples():
    k = f"{RS[r.survey]}.{RF[r.forecast]}.{HPER[r.period]}"
    N["race." + k] = f"{r.rmse:.2f}"; N["raceb." + k] = signed(r.bias); N[f"racen.{RS[r.survey]}.{HPER[r.period]}"] = str(r.n)
    if r.forecast != "survey":
        N["racer." + k] = f"{r.ratio_to_survey:.2f}"
        N["racepm." + k] = "$<$ 0.001" if r.p_model_beats_survey < 0.001 else f"$=$ {r.p_model_beats_survey:.3f}"
        N["raceps." + k] = "$<$ 0.001" if r.p_survey_beats_model < 0.001 else f"$=$ {r.p_survey_beats_model:.3f}"
        N["racew." + k] = signed(r.weight_on_survey); N["racet." + k] = signed(r.t_weight_zero, 1)
        N["racemark." + k] = "*" if r.p_model_beats_survey < 0.05 else ("$\\dagger$" if r.p_survey_beats_model < 0.05 else "")
models = race[race.forecast.isin(["small VAR", "smoothed inflation", "glide path", "past-year inflation", "Phillips curves", "machine learning, no survey"])]
for sv, pk in (("Michigan", "2020-2024"), ("Michigan", "2002-2019"), ("SPF", "2002-2019")):
    g = models[(models.survey == sv) & (models.period == pk)].ratio_to_survey
    N[f"racer.{RS[sv]}.lo.{HPER[pk]}"], N[f"racer.{RS[sv]}.hi.{HPER[pk]}"] = f"{g.min():.2f}", f"{g.max():.2f}"
N["race.years.2024"] = str(int(N["racen.m.2024"]) // 12)


def race_cell(sk, f, pk):
    k = f"{sk}.{f}.{pk}"
    if "race." + k not in N:
        return "--"
    return N["race." + k] if f == "survey" else f"{N['race.' + k]} ({N['racer.' + k]}){N['racemark.' + k]}"


out = ["\\begin{tabular}{lcccc}", "\\toprule", " & \\multicolumn{2}{c}{Michigan, one year} & \\multicolumn{2}{c}{SPF, one year} \\\\",
       "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", " & 2002--2019 & 2020--2024 & 2002--2019 & 2020--2024 \\\\", "\\midrule"]
for label, f in (("Survey", "survey"), ("Glide path to the SPF ten-year forecast", "glide"), ("Small VAR", "var"), ("Phillips curves", "pc"),
                 ("Machine learning, no survey", "ml"), ("Machine learning correcting the survey", "mlc"), ("Smoothed inflation", "smooth"),
                 ("Past-year inflation", "past"), ("Average of the models", "avg"), ("Survey less its bias of the last ten years", "debias"),
                 ("Michigan reading known at the SPF deadline", "mich")):
    if f in ("avg", "debias"):
        out.append("\\midrule")
    out.append(label + " & " + " & ".join(race_cell(sk, f, pk) for sk in ("m", "s") for pk in ("0219", "2024")) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(HERE / "tables" / "race.tex").write_text("\n".join(out) + "\n")

# ---- individual professional forecasters: the forecaster or the crowd ------------------------------
IO = {"median of forecasters": "cons", "glide path": "glide", "small VAR": "var", "Phillips curves": "pc",
      "machine learning, no survey": "ml", "average of the models": "avg"}
for r in pd.read_csv(OUT / "InflationRace" / "individuals_summary.csv").to_dict("records"):
    pk = HPER[r["period"]]
    N[f"ind.n.{pk}"] = str(int(r["forecasters"])); N[f"ind.answers.{pk}"] = f"{r['median answers']:.0f}"
    for name, k in IO.items():
        N[f"ind.share.{k}.{pk}"] = f"{100 * r['share beating ' + name]:.0f}"
        N[f"ind.ratio.{k}.{pk}"] = f"{r['median ratio to ' + name]:.2f}"
for r in pd.read_csv(OUT / "InflationRace" / "crowd.csv").to_dict("records"):
    pk = HPER[r["period"]]
    N[f"crowd.{r['k']}.{pk}"] = f"{r['rmse']:.2f}"
    for name, k in IO.items():
        if name != "median of forecasters":
            N[f"crowdm.{k}.{pk}"] = f"{r['rmse ' + name]:.2f}"
for r in pd.read_csv(OUT / "InflationRace" / "persistence.csv").to_dict("records"):
    pk = HPER[r["period"]]
    N[f"pers.top.{pk}"], N[f"pers.all.{pk}"] = f"{r['rmse past top third']:.2f}", f"{r['rmse median of all']:.2f}"
    N[f"pers.p.{pk}"] = pval(r["p top beats all"])
for r in pd.read_csv(OUT / "InflationRace" / "departures.csv").to_dict("records"):
    pk, k = HPER[r["period"]], {**IO, "median of the other forecasters": "cons"}[r["next to"]]
    N[f"dep.w.{k}.{pk}"], N[f"dep.se.{k}.{pk}"] = signed(r["weight"]), f"{r['se']:.2f}"
    if k == "cons":
        N[f"dep.null.{pk}"], N[f"dep.p.{pk}"] = signed(r["null"]), f"{100 * r['p_null']:.0f}"

# ---- a crowd of models against the crowd of forecasters ------------------------------------------------
MC = {"median of the models": "", "mean of the models": "mean.", "median of the class medians": "class.",
      "median of the models that use no survey": "nosurvey.", "median of the direct models": "direct."}
for r in pd.read_csv(OUT / "InflationRace" / "model_crowd.csv").to_dict("records"):
    pk = HPER[r["period"]]
    N["mc.n"] = str(int(r["models"])); N[f"mc.years.{pk}"] = str(int(r["quarters"]) // 4)
    N[f"mc.survey.{pk}"] = f"{r['rmse survey']:.2f}"
    N[f"mc.typical.{pk}"], N[f"mc.typicalf.{pk}"] = f"{r['median rmse of a model']:.2f}", f"{r['median rmse of a forecaster']:.2f}"
    N[f"mc.best.{pk}"] = f"{r['rmse best model']:.2f}"
    N[f"mc.nbeat.{pk}"] = str(int(round(r["share of models beating the survey"] * r["models"])))
    N[f"mc.sharemed.{pk}"] = f"{100 * r['share of models beating the median of the models']:.0f}"
    N[f"mc.corr.m.{pk}"], N[f"mc.corr.f.{pk}"] = f"{r['error correlation, models']:.2f}", f"{r['error correlation, forecasters']:.2f}"
    for name, k in MC.items():
        N[f"mc.{k}median.{pk}"] = f"{r['rmse ' + name]:.2f}"
        N[f"mc.{k}p.{pk}"] = pval(r[f"p survey beats {name}"])
        N[f"mc.{k}w.{pk}"] = signed(r[f"weight on survey next to {name}"])
        N[f"mc.{k}t0.{pk}"], N[f"mc.{k}t1.{pk}"] = signed(r[f"t weight zero, {name}"], 1), signed(r[f"t weight one, {name}"], 1)
    N[f"mc.gap.{pk}"] = f"{100 * (r['rmse median of the models'] / r['rmse survey'] - 1):.0f}"
    sub = [r["rmse " + n] for n in ("median of the models that use no survey", "median of the direct models", "median of the class medians", "mean of the models")]
    N[f"mc.sub.lo.{pk}"], N[f"mc.sub.hi.{pk}"] = f"{min(sub):.2f}", f"{max(sub):.2f}"
for r in pd.read_csv(OUT / "InflationRace" / "model_crowd_curve.csv").to_dict("records"):
    pk = HPER[r["period"]]
    N[f"mcc.m.{r['k']}.{pk}"], N[f"mcc.f.{r['k']}.{pk}"] = f"{r['rmse models']:.2f}", f"{r['rmse forecasters']:.2f}"

# ---- the two crowds since 1981 -----------------------------------------------------------------------
LPER = {"1981-2019": "8119", "1981-2001": "8101", "2002-2019": "0219", "2020-2024": "2024", "1981-2024": "8124", "1986-2019": "8619", "1991-2019": "9119"}
LC = {"median of the models": "", "median of the models that use no survey": "nosurvey.", "median of the models on four series": "four.",
      "median of the class medians": "class.", "mean of the models": "mean."}
for prefix, tag in (("long", "lc"), ("long20", "lc20")):
    for r in pd.read_csv(OUT / "InflationRace" / f"{prefix}_crowd.csv").to_dict("records"):
        pk = LPER[r["period"]]
        N[f"{tag}.n"] = str(int(r["models"])); N[f"{tag}.q.{pk}"] = str(int(r["quarters"])); N[f"{tag}.years.{pk}"] = str(int(r["quarters"]) // 4)
        N[f"{tag}.survey.{pk}"] = f"{r['rmse survey']:.2f}"
        N[f"{tag}.bias.s.{pk}"], N[f"{tag}.bias.m.{pk}"] = signed(r["bias survey"]), signed(r["bias median of the models"])
        N[f"{tag}.nbeat.{pk}"] = str(int(round(r["share of models beating the survey"] * r["models"])))
        N[f"{tag}.gap.{pk}"] = f"{100 * (r['rmse median of the models'] / r['rmse survey'] - 1):.0f}"
        for name, k in LC.items():
            N[f"{tag}.{k}median.{pk}"] = f"{r['rmse ' + name]:.2f}"
            N[f"{tag}.{k}p.{pk}"] = pval(r[f"p survey beats {name}"])
            N[f"{tag}.{k}w.{pk}"] = signed(r[f"weight on survey next to {name}"])
            N[f"{tag}.{k}t0.{pk}"], N[f"{tag}.{k}t1.{pk}"] = signed(r[f"t weight zero, {name}"], 1), signed(r[f"t weight one, {name}"], 1)
        sub = [r["rmse " + n] for n in LC if n != "median of the models"]
        N[f"{tag}.sub.lo.{pk}"], N[f"{tag}.sub.hi.{pk}"] = f"{min(sub):.2f}", f"{max(sub):.2f}"
for r in pd.read_csv(OUT / "InflationRace" / "long_individuals.csv").to_dict("records"):
    pk = LPER[r["period"]]
    N[f"lci.n.{pk}"] = str(int(r["forecasters"]))
    N[f"lci.share.cons.{pk}"], N[f"lci.share.models.{pk}"] = f"{100 * r['share beating median of forecasters']:.0f}", f"{100 * r['share beating median of the models']:.0f}"
    N[f"lci.top.{pk}"], N[f"lci.all.{pk}"], N[f"lci.p.{pk}"] = f"{r['rmse past top third']:.2f}", f"{r['rmse median of all']:.2f}", pval(r["p top beats all"])
lm = pd.read_csv(OUT / "InflationRace" / "long_crowd_members.csv")
for pk_long, pk in LPER.items():
    g = lm[(lm.period == pk_long) & (lm.model == "survey: household survey")]
    N[f"lc.household.{pk}"] = f"{g.rmse.iloc[0]:.2f}"

# ---- benchmarks that hand the model what forecasters know ------------------------------------------------
HY = {"record: median of the models since 1981": "rec81", "record: median of the models since 2002": "rec02", "record: machine learning": "recml",
      "endpoint: glide path": "glide", "endpoint: autoregression on the gap": "argap", "endpoint: VAR on the gap": "vargap",
      "endpoint: machine learning with the long-run forecast": "mlanchor", "endpoint: machine learning around the glide path": "mlglide",
      "survey: machine learning with the survey": "mlsurvey", "survey: machine learning correcting the survey": "mlcorrect",
      "survey: rolling intercept and slope": "line", "survey: glide path from the survey's forecast of the current quarter": "ends",
      "survey: rolling elastic net with the survey, long": "blmlong", "survey: rolling elastic net with the survey, rich": "blmrich",
      "staff: Federal Reserve staff forecast": "staff"}
YPER = {"1981-2019": "8119", "1981-2001": "8101", "1995-2018": "9518", "1992-2019": "9219", "2002-2019": "0219", "2020-2024": "2024", "1992-2024": "9224"}
N["blm.ratio"] = "0.85"       # Bianchi, Ludvigson and Ma (2022), their table of out-of-sample ratios, SPF median, working-paper version
hy = pd.read_csv(OUT / "InflationRace" / "hybrid_scores.csv")
for r in hy.to_dict("records"):
    if r["forecast"] not in HY:
        continue
    k = f"{HY[r['forecast']]}.{YPER[r['period']]}"
    N["hy.rmse." + k], N["hy.ratio." + k], N["hy.mse." + k] = f"{r['rmse']:.2f}", f"{r['ratio']:.2f}", f"{r['mse ratio']:.2f}"
    N["hy.survey." + k], N["hy.q." + k], N["hy.first." + k] = f"{r['rmse survey']:.2f}", str(int(r["quarters"])), r["first"][:4]
    N["hy.p." + k], N["hy.ps." + k] = pval(r["p beats survey"]), pval(r["p survey beats"])
    N["hy.w." + k], N["hy.t0." + k], N["hy.t1." + k] = signed(r["weight on survey"]), signed(r["t weight zero"], 1), signed(r["t weight one"], 1)
    N["hy.mark." + k] = "*" if r["p beats survey"] < 0.05 else ("$\\dagger$" if r["p survey beats"] < 0.05 else "")


LADDER_START = {"8119": "1981", "9219": "1992"}


def ladder_cell(code, pk):
    k = f"{code}.{pk}"
    if "hy.rmse." + k not in N or N["hy.first." + k] != LADDER_START.get(pk, N["hy.first." + k]):       # a forecast that starts later has no entry for the longer period
        return "--"
    return f"{N['hy.rmse.' + k]} ({N['hy.ratio.' + k]}){N['hy.mark.' + k]}"


out = ["\\begin{tabular}{lccc}", "\\toprule", " & 1992--2019 & 2002--2019 & 2020--2024 \\\\", "\\midrule"]
for head, members in (("The public record alone", (("Median of the models since 1981", "rec81"), ("Median of the models since 2002", "rec02"), ("Machine learning", "recml"))),
                      ("With the long-run forecast of the last survey", (("Glide path", "glide"), ("Autoregression on the gap", "argap"), ("VAR on the gap", "vargap"),
                                                                       ("Machine learning with the long-run forecast", "mlanchor"), ("Machine learning around the glide path", "mlglide"))),
                      ("With the survey of the same quarter", (("Machine learning with the survey", "mlsurvey"), ("Machine learning correcting the survey", "mlcorrect"),
                                                              ("Survey, rolling intercept and slope", "line"), ("Glide path between the survey's two ends", "ends"))),
                      ("Outside benchmark", (("Federal Reserve staff", "staff"),))):
    out.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{head}}}}} \\\\")
    for label, code in members:
        out.append("\\quad " + label + " & " + " & ".join(ladder_cell(code, pk) for pk in ("9219", "0219", "2024")) + " \\\\")
out.append("\\midrule")
out.append("Survey & " + " & ".join(N[f"hy.survey.glide.{pk}"] for pk in ("9219", "0219", "2024")) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(HERE / "tables" / "ladder.tex").write_text("\n".join(out) + "\n")

# the short version of the ladder for the main text
cols = ("8119", "9219", "0219", "2024")
out = ["\\begin{tabular}{lcccc}", "\\toprule", " & 1981--2019 & 1992--2019 & 2002--2019 & 2020--2024 \\\\", "\\midrule"]
for head, members in (("The public record alone", ((f"Median of {N['lc.n']} models, data since 1960", "rec81"), (f"Median of {N['mc.n']} models, data since 1992", "rec02"), ("Machine learning", "recml"))),
                      ("Handed the long-run forecast of the last survey", (("Glide path, nothing estimated", "glide"), ("Machine learning", "mlanchor"))),
                      ("Handed the survey of the same quarter", (("Machine learning", "mlsurvey"), ("Glide path between the survey's two ends", "ends"))),
                      ("Outside benchmark", (("Federal Reserve staff", "staff"),))):
    out.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{head}}}}} \\\\")
    for label, code in members:
        out.append("\\quad " + label + " & " + " & ".join(ladder_cell(code, pk) for pk in cols) + " \\\\")
out.append("\\midrule")
out.append("SPF median & " + " & ".join(N[f"hy.survey.{'rec81' if pk == '8119' else 'glide'}.{pk}"] for pk in cols) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(HERE / "tables" / "machines.tex").write_text("\n".join(out) + "\n")

# ---- tables of the filter and of the preliminary release ------------------------------------------
rows = [("Before the release, target: the preliminary reading", "bp", "bpp"), ("Before the release, target: the final reading", "bf", None),
        ("After the release, gain over the preliminary", "ag", "ap")]
out = ["\\begin{tabular}{lcccc}", "\\toprule", " & \\multicolumn{2}{c}{One year} & \\multicolumn{2}{c}{Long run} \\\\",
       "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}", " & Fixed & Moving & Fixed & Moving \\\\", "\\midrule"]
for pk, pl in (("0224", "2002--2024"), ("0219", "2002--2019"), ("2024", "2020--2024"), ("0226", "2002--2026")):
    out.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{pl}}}}} \\\\")
    for label, g, p in rows:
        cells = []
        for h in ("1", "5"):
            for fk in ("fx", "mv"):
                k = f"{h}.{fk}.{pk}"
                cells.append(N[f"{g}.{k}"] + (f" ({N[p + '.' + k]})" if p else ""))
        out.append("\\quad " + label + " & " + " & ".join(cells) + " \\\\")
out += ["\\bottomrule", "\\end{tabular}"]
(HERE / "tables" / "release.tex").write_text("\n".join(out) + "\n")

out = ["\\begin{tabular}{lcc}", "\\toprule", " & One year & Long run \\\\", "\\midrule"]
def row(label, f):
    out.append(label + " & " + f("1") + " & " + f("5") + " \\\\")
row("Months", lambda h: N[f"n.{h}.0224"])
row("Standard deviation of the revision (points)", lambda h: N[f"sdrev.{h}.0224"])
row("Months with no revision (\\%)", lambda h: N[f"zero.{h}.0224"])
row("Slope on (filter forecast $-$ preliminary)", lambda h: f"{N[f'sl.{h}.mv.0224']} ({N[f'tt.{h}.mv.0224']})")
row("Weight the filter implies", lambda h: N[f"w.{h}.mv.0224"])
row("Share of revision variance explained (\\%)", lambda h: N[f"rr.{h}.mv.0224"])
row("Gain over the preliminary, implied weight", lambda h: f"{N[f'ag.{h}.mv.0224']} ({N[f'ap.{h}.mv.0224']})")
row("\\quad filter without pump prices", lambda h: f"{N[f'ag.{h}.mvn.0224']} ({N[f'ap.{h}.mvn.0224']})")
row("\\quad shrinking toward last month's final", lambda h: N[f"tp.{h}.mv.0224"])
row("\\quad preliminary at half of the sample", lambda h: N[f"ag.{h}.mv.0224.half"])
row("Gain, 1994--2001", lambda h: f"{N[f'ag.{h}.mv.9401']} ({N[f'ap.{h}.mv.9401']})")
row("Gain, 2025--2026", lambda h: f"{N[f'ag.{h}.mv.2526']} ({N[f'ap.{h}.mv.2526']})")
out += ["\\bottomrule", "\\end{tabular}"]
(HERE / "tables" / "revision.tex").write_text("\n".join(out) + "\n")

body = ["\\makeatletter", "\\newcommand{\\N}[1]{\\@ifundefined{N@#1}{\\PackageError{paper}{Unknown number #1}{Run make_numbers.py}}{\\csname N@#1\\endcsname}}"]
body += [f"\\@namedef{{N@{k}}}{{{v}}}" for k, v in sorted(N.items())] + ["\\makeatother"]
(HERE / "numbers.tex").write_text("\n".join(body) + "\n")
print(len(N), "numbers;", "tables: information, release, revision, slopes, disagreement, race, ladder, machines")
