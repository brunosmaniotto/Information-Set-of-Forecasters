# The Information Set of Forecasters: An Interpretable Machine Learning Approach

**Bruno Cittolin Smaniotto** | UC Berkeley

## Overview

This paper uses interpretable machine learning to study how households and professionals form inflation expectations. We forecast 125 survey expectation targets using 18 ML models trained on 234 real-time macroeconomic features, then apply SHAP-based interpretability to infer which information forecasters attend to. Expectations are highly predictable from public data, with state-space models dominating across targets. Households attend to consumer-facing prices while professionals track macroeconomic aggregates. Forecast errors are more predictable than the expectations themselves, yet revisions are not, suggesting efficient updating around a systematically distorted anchor.

## Quick Start

```bash
pip install -r requirements.txt
python -m Code.Orchestration.run_all --target michigan_1yr --dev-test
```

## Setup

Create `Input/Config/fred_key.json` with your FRED API key (free from [fred.stlouisfed.org](https://fred.stlouisfed.org/docs/api/api_key.html)):

```json
{"FRED_API_KEY": "your_key_here"}
```

## Replication

The pipeline runs in five waves. Pre-computed output for all 125 targets is included so that figures and tables can be verified without re-running.

**Wave 1 -- Data preparation:**
```bash
python -m Code.Data_Pipeline.download_alfred
python -m Code.Data_Pipeline.build_features
python -m Code.Data_Pipeline.imputation
python -m Code.Data_Pipeline.process_targets
python -m Code.Data_Pipeline.compute_survey_errors
python -m Code.Data_Pipeline.compute_new_targets
python -m Code.Data_Pipeline.load_michigan_microdata
python -m Code.Data_Pipeline.compute_disagreement
python -m Code.Data_Pipeline.compute_all_disagreement
python -m Code.Data_Pipeline.compute_disagreement_term_structure
python -m Code.Rationality_Benchmarks.run_pcbma
python -m Code.Rationality_Benchmarks.run_ml_oracle
python -m Code.Data_Pipeline.compute_rationality_gaps
python -m Code.Data_Pipeline.compute_intersurvey_heterogeneity
```

**Wave 2 -- Forecasting (125 targets, requires cluster):**
```bash
python -m Code.Orchestration.run_all --parallel 18
```

**Waves 3-5 -- Interpretability, statistical tests, factor analysis:**
```bash
python -m Code.Interpretability_Pipeline.run_interpretability --target $TARGET --top-k 3
python -m Code.Statistical_Pipeline.run_statistical --target $TARGET
python -m Code.Dynamics_Pipeline.run_dynamics --target $TARGET
python -m Code.Break_Detection.run_breaks --target $TARGET
python -m Code.Section_Specific.private_info.run_pipeline_tests --target $TARGET
python -m Code.Factor_Pipeline.run_factors --target $TARGET
```

**Figures:**
```bash
python Code/Scripts/fig_shap_levels.py
python Code/Scripts/fig_shap_benchmarks.py
python Code/Scripts/fig_tvp_paths.py
python Code/Scripts/fig_channel_rotation.py
python Code/Scripts/fig_disagreement_asymmetry.py
python Code/Scripts/fig_hump_disagreement.py
python Code/Scripts/fig_intersurvey_gap.py
python Code/Scripts/fig_r2_comparison.py
python Code/Scripts/fig_benchmark_hierarchy.py
```

## Repository Structure

```
Code/
  Data_Pipeline/                Data download, processing, target construction
  Forecasting_Pipeline/         18 ML models, CV, tuning, ensembles
  Orchestration/                Pipeline runners, wave management, checkpointing
  Interpretability_Pipeline/    SHAP, LIME, ALE, permutation importance
  Statistical_Pipeline/         Diebold-Mariano, MCS, SPA tests
  Dynamics_Pipeline/            TVP coefficients, persistence, impulse responses
  Break_Detection/              Bai-Perron, Qu-Perron structural break tests
  Rationality_Benchmarks/       PC-BMA, BVAR, ML Oracle benchmarks
  Factor_Pipeline/              PCA factor sufficiency tests
  Section_Specific/             Private information tests
  Scripts/                      Figure generation scripts
Input/
  Data/raw/                     Raw downloaded data
  Data/processed/               Processed features and targets
  Data/benchmarks/              Benchmark forecast files
Output/
  Forecasting/                  Per-target model results
  Interpretability/             SHAP values, feature importance
  Statistical/                  Statistical test results
  Dynamics/                     TVP paths, persistence
Manuscript/
  paper.tex                     Main manuscript
  Online_Appendix/              Online appendix
  references.bib                Bibliography
```

## Requirements

- Python 3.10+
- R with `BVAR` package (for BVAR benchmark only)
- FRED API key
- Dependencies listed in `requirements.txt`
- Full pipeline requires cluster infrastructure (~20-40 min per target on 18 CPUs)

## Citation

```bibtex
@article{smaniotto2026forecasters,
  title={The Information Set of Forecasters: An Interpretable Machine Learning Approach},
  author={Smaniotto, Bruno Cittolin},
  year={2026},
  journal={Working Paper}
}
```

## License

MIT License -- see [LICENSE](LICENSE).
