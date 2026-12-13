# Handoff: rebuild of "The Information Set of Forecasters"

Written 2026-12-13, 12:30 PM ET. Branch `claude/project-thread-i4nv5l`, 26 commits over `main`, no pull request. `main` and the old manuscript (`Manuscript/paper.tex`) are untouched. Nothing has been deleted.

This file is for whoever picks the paper up next, in a new project. It says where the work stands, how to rerun it, what was decided, and what comes next.

## 1. Where things stand

The paper was rebuilt from the thesis chapter in four waves over 2026-12-12 and 12-13. The working draft is `Manuscript/v2/paper.tex` (draft 8, 17 pages with the appendix, `Manuscript/v2/paper.pdf`). Working title: "Nowcasting Survey Expectations of Inflation: Timing, Information and Sampling Noise". The frame and the title are a proposal that Bruno has read but not formally confirmed.

Sections of draft 8:

1. Introduction (opens on the Michigan preliminary reading of June 2022)
2. Data and the release calendar
3. What moves each survey (information sets dated to the day of each survey)
4. How much of a reading is sampling error
5. A filter with nothing to tune
6. The preliminary release
7. Across horizons and across people (term structure, disagreement)
8. Can a machine beat the surveys? (two pages, one table; cut down on 2026-12-13)
9. What does not work
10. Conclusion (two sentences, to be written)
Appendix A. Surveys against machines: details (each model, the household survey, individual SPF forecasters, two crowds of models, the full ladder of benchmarks, open points)

Open points are red `Open:` boxes in the PDF (`\gap{...}` in the source). Search for `\gap` to list them.

Tests: 142 passed at commit 89cda25 (`pytest Code/Recursive_Evaluation Code/Data_Pipeline -q`). Later commits changed only the manuscript and this handoff.

## 2. What Bruno asked for and decided

- 2026-12-12: act as a coauthor, be proactive. Goal: the best journal possible without a desk reject. The paper is part of his forecasting portfolio, so forecasting stays the main tone. Work in waves (fix and rerun, then alternate take-down and build-up), check with him after each wave.
- 2026-12-12: rebuild the information sets as of each survey's date ("Rebuild as of survey dates, in cloud").
- 2026-12-13: he liked the thesis sections on the rationality gap and on disagreement, and found the term structure interesting. "Let's definitely add term structure and disagreement as is." The rationality gap is "worth investigating further".
- 2026-12-13: "Professionals unbeaten could point to private information." Yes to testing it with the individual SPF forecasts, then with a longer sample ("Let's do it").
- 2026-12-13: asked how to combine structural and forecasting knowledge in a benchmark and how the literature handles machines that cannot be forecasters. Answer: the ladder of benchmarks in Appendix A.
- 2026-12-13: on where the surveys-against-machines results should live, he chose "Keep in this paper, trimmed" (two pages, one table, details in an appendix). Done in draft 8.
- Still open with him: the reframing itself (a decision card offering reframe and take down, reframe and delete nothing, keep the quarterly paper, or pause was never answered). Until he says so, nothing from the old manuscript or the old pipeline is to be deleted.
- Style he wants in prose: no em dashes, no "Moreover" or "Furthermore", no sentences opening with "We find".

## 3. Results in one page

All recursive and in real time. Gains are 1 minus the ratio of mean squared errors against the no-change forecast unless said.

- Information (Section 3). Michigan one-year median, monthly, dated to the day before the preliminary release: the pump price of gasoline gives 0.24 in 2002-24, and 66 variables do not add to it. Michigan long-run median: nothing beyond its own past (0.24). SPF one-year at the true deadline: about 0.21 with all variables. SPF ten-year: 0.08.
- Sampling error (Section 4). Standard error of the monthly Michigan median about 0.15 (one year) and 0.09 (long run). Sampling error is about half of the variance of monthly changes at one year and three quarters at the long run. A split-sample check puts the bootstrap 7 to 10 percent too high.
- Filter (Section 5). A state-space filter with the sampling variance taken as known forecasts the next reading with a gain of 0.37 for the long-run median and 0.27 for the one-year median (2002-24), positive in every sub-period before 2025 for the long run, and in 15 of 15 demographic groups. 2025 fails for every filter.
- Preliminary release (Section 6). Preliminary readings were parsed from the survey's public monthly reports since 1991. The final long-run reading moves from the preliminary toward the filtered signal by the weight the filter implies (slope 0.31 against 0.33). Gain over the preliminary itself 0.24 (p below .001). One-year: small and not significant.
- Horizons and people (Section 7). Energy prices forecast the short end of both term structures (Michigan one-year minus long-run 0.29; the SPF current-quarter forecast 0.75). The monthly movement of household disagreement is mostly sampling error (64 to 92 percent).
- Surveys against machines (Section 8, Appendix A), root mean squared error for CPI inflation over the next year:
  - No model beats the SPF median before 2020. One professional is about as good as the best model; 24 percent of forecasters beat the median; being ahead does not last.
  - Median of 58 models on data from 1992: 1.29 against 1.23 for the survey in 2002-19 (5 percent, p .21). Median of 62 models that learn from data since 1960: 1.59 against 1.22 over 1981-2019 (31 percent, p .001), none of the 62 ahead of the survey. Those models lack the level of inflation (bias +0.79 against +0.34).
  - Ladder from 1992: a glide path to the previous survey's ten-year forecast has 1.10 times the survey's error; a glide path between the survey's own current-quarter forecast and that long-run forecast 1.02. Machine learning adds nothing with the long-run forecast or the survey among its predictors. Federal Reserve staff 1.07 (1992-2019).
  - Households lose to every model before 2020 and lead in 2020-24. That lead is the level of their answers.
- Not supported: forecast errors of either survey are not predictable in real time; the thesis rationality gap does not hold as written; news indexes add nothing.

## 4. Code map and how to run

Everything new is in `Code/Recursive_Evaluation/`. Run from the repository root with `PYTHONPATH=.` and `OMP_NUM_THREADS=1`. Times are for 4 cores.

| Step | Command | Time | Writes |
|---|---|---|---|
| Survey-date nowcasts | `python -m Code.Recursive_Evaluation.run_survey_date --jobs 4` | 15 min | `Output/SurveyDate*` |
| Same, day before the release | `... run_survey_date --targets michigan_1yr michigan_5yr --cutoffs -1 --out-dir Output/SurveyDate_release --jobs 4` | 5 min | `Output/SurveyDate_release` |
| Forecast errors | `... run_survey_date --targets michigan_1yr_error spf_1yr_error` (see `--out-dir`) | 10 min | `Output/SurveyDate_errors_v3` |
| Noise filter | `python -m Code.Recursive_Evaluation.run_noise_filter --jobs 4`, then `run_noise_filter_groups` | 5 min | `Output/NoiseFilter*` |
| Preliminary release | `python -m Code.Recursive_Evaluation.run_preliminary --exact` (`--fetch` downloads the reports again) | 2 min | `Output/Preliminary` |
| Term structure, disagreement | `python -m Code.Recursive_Evaluation.run_slopes_disagreement --jobs 4` | 3 min | `Output/SlopesDisagreement` |
| Race of models and surveys | `python -m Code.Recursive_Evaluation.run_inflation_race --jobs 4` | 2 min | `Output/InflationRace/scores.csv` |
| Individual SPF forecasts | `python -W ignore -m Code.Recursive_Evaluation.run_spf_individuals` | 1 min | `individuals*.csv`, `crowd.csv`, `persistence.csv`, `departures.csv` |
| Crowd of 58 models | `python -W ignore -m Code.Recursive_Evaluation.run_model_crowd --jobs 4` | 1 min | `model_crowd*.csv` |
| Crowd of 62 models since 1981 | `python -W ignore -m Code.Recursive_Evaluation.run_model_crowd_long --jobs 4` (and `--early-day 20 --prefix long20`) | 2 min each | `long_crowd*.csv`, `long20_*` |
| Ladder of benchmarks | `python -W ignore -m Code.Recursive_Evaluation.run_hybrid_benchmarks --jobs 4` | 30 s | `hybrid_*.csv` |
| Vintages from ALFRED | `python -m Code.Recursive_Evaluation.fetch_alfred` (reads a FRED API key from the environment; never put a key in a file) | 5 min | `Input/Data/raw/monthly/` |

The four rows after the race (individual forecasts, the two crowds, the ladder) need its output and run in that order.

Paper: `PYTHONPATH=. python Manuscript/v2/make_numbers.py`, then in `Manuscript/v2`: `pdflatex paper; bibtex paper; pdflatex paper; pdflatex paper`. Rule of the draft: no result is typed in `paper.tex`. The text writes `\N{key}`, and `make_numbers.py` resolves every key from the files in `Output/` and writes `numbers.tex` and `tables/*.tex`. An unknown key stops LaTeX. The one typed constant is `blm.ratio` (0.85, from the working paper of Bianchi, Ludvigson and Ma).

## 5. Data and results that are not in this repository

`Input/Data/` and `Output/` are ignored by git, as before, and the repository is public. Two kinds of file must stay out of it:

- The Michigan individual answers and the preliminary readings extracted from the survey's reports (licence CC BY-NC-ND for researchers: do not redistribute; the repository ships the script that builds the series, `preliminary.py`, not the series).
- Anything holding an API key (`Input/Config/`).

A private bundle of the full `Input/Data` and `Output` folders as they stood at this handoff (20 MB, 3,672 files, no configuration files) was given to Bruno as `forecasters-data-and-results-2026-12-13.tgz`. Extract it at the repository root and every command above, and the paper, runs without recomputing.

In the repository for convenience:

- `handoff/results/`: the score and summary tables that the paper reads, same sub-paths as `Output/`. Missing on purpose: the two files `NoiseFilter/bootstrap_michigan_*_median.csv` (monthly series from the Michigan answers) and all forecast-by-date files.
- `handoff/scratch/`: exploratory scripts of waves 2 to 4 that were not folded into the code. They are not tested and have hard-coded paths. What matters from them is already in `Code/Recursive_Evaluation/`.

Public sources used (no login): Philadelphia Fed (real-time data set, SPF medians and individual answers, survey deadlines, Greenbook file `GBweb_Row_Format.xlsx`), EIA (gasoline, diesel, WTI), Treasury (daily yields), New York Fed (Survey of Consumer Expectations microdata), policyuncertainty.com, San Francisco Fed news sentiment, the Michigan survey's reports page and subgroup tables. ALFRED needs a key.

A data bug of the original pipeline is fixed on this branch with a test: `process_targets.load_spf_10yr` read the SPF one-year column as the ten-year forecast. The processed files in older copies of the data still carry the wrong column; the new code reads `spf10years.xlsx` directly.

## 6. What is next, in the order I would do it

1. Bruno reads draft 8 and settles the frame (title, the eight-section order, what happens to the old manuscript). The take-down pass waits for that.
2. Related work after a library search. Not read in full: Binder (2018), Kilian and Zhou (2022), Binder, Campbell and Ryngaert (2024); survey-statistics precedents (Scott and Smith 1974, Pfeffermann 1991, Tiller 1992, Harvey and Chung 2000) are cited from memory; Wright (2013) and Tallman and Zaman (2020) in abstract only. No claim of novelty is made yet for the filter or for the revision result.
3. Section 7: rerun with the ten-model set (the all-variables column for the gap between the surveys overfits with five models).
4. Section 9 and the conclusion: bring in the instability of the pump-price response, the New York Fed survey and the fixed-panel SPF targets (numbers exist in the wave documents and in `handoff/scratch/`).
5. Appendix A, to make the surveys-against-machines results referee-proof: the thesis's own benchmarks in real time (Phillips curves averaged by BIC, seven-variable BVAR); a faithful replication of Bianchi, Ludvigson and Ma on the GDP deflator (needs SPF PGDP and the real-time deflator); a public nowcast instead of the survey's own current-quarter forecast; published long-run forecasts for the 1980s (Blue Chip, Livingston); models with drifting coefficients.
6. Michigan individual answers for 2025 and 2026 (needs Bruno's login at the survey's data site), with interview dates.
7. Venue. Floated so far: International Journal of Forecasting, Journal of Applied Econometrics, JBES as a first try.

## 7. Traps met on the way

- Slicing a pandas PeriodIndex that is not sorted (after a join) by period strings returns nothing. Sort the index first.
- Next to a leave-one-out median, one more answer earns a positive weight mechanically. Use the resampled-panel null in `run_spf_individuals.pooled_weight`, not a permutation of the consensus error.
- October 2025 CPI was never published. `survey_date.realized_inflation` interpolates in logs over consecutive months.
- The first SPF deadline in the Philadelphia Fed file that can be trusted is 1990Q3. Before it the code assumes day 10 of the middle month (`--early-day`).
- Since 2024 the Michigan preliminary interviews start around the 20th of the month before, so "day 21" can fall after the final release. Date features to the day before each release (`cutoff_day -1`).
- The CPI vintage archive starts in November 1998. Before it the code uses the first vintage cut at the release lag.

## 8. Wave documents

Longer write-ups of each wave, readable by Bruno: wave 1 https://claude.ai/artifact/9VTSZxW2s4cgSqfFou6vQK, wave 2 https://claude.ai/artifact/KWMJdovV3LhmzUx1jkx5B1, wave 3 and everything after https://claude.ai/artifact/FHDneYWQ1iQhofAR2fVMCu.
