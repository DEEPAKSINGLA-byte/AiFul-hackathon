# Deletable Files Quarantine Directory

This directory contains legacy, intermediate, and redundant Python scripts that were used during fast-paced hackathon iterations. They have been safely quarantined here rather than deleted permanently, allowing you to inspect, verify, or archive them at your convenience.

---

## Catalog of Quarantined Files

### 1. Intermediate / Legacy Ensemble Builders
These one-off scripts created intermediate blended submissions (e.g., `newone11`, `newone25`, `newone43-45`) during earlier phases of the competition. Their logic and general ensembling functionality are superseded by `aiful/ensemble.py`, `run.py blend`, and `pipelines/run_championship_models.py`.
- `build_apex_master_ensembles_newone43_44_45.py`
- `build_apex_titan_newone25.py`
- `build_financial_domain_boosters.py`
- `build_full_future_submissions_catalog.py`
- `build_newone11_master_ensemble.py`
- `build_quad_branch_master_ensemble.py`
- `build_ultimate_apex_ensemble.py`
- `optimize_master_ensemble_weights.py`
- `tune_remote_apex_ensemble_optuna.py`
- `tune_remote_relational_optuna.py`

### 2. Redundant Single-Model Remote Cluster Scripts
These scripts were developed during individual exploration runs on the 28-vCPU remote cluster. They are now completely unified under `pipelines/train_remote_cpu_championship.py` and the main `aiful/` package:
- `train_remote_enhanced_te_lgb.py` (Track A)
- `train_remote_goss_lgb.py` (Track B)
- `train_remote_goss_wide_te.py`
- `train_remote_heavy_10x10_cpu_pipeline.py`
- `train_remote_financial_domain_champion.py`
- `train_remote_unified_relational_financial_champion.py`
- `train_remote_strict_month12_champion.py`
- `train_remote_consensus_pseudolabel.py`
- `train_remote_10fold_catboost_sota.py`
- `train_remote_xgb_cat_diversity_championship.py`
- `train_remote_multi_arch_championship.py`
- `run_remote_sota_cpu_pipeline.py`

### 3. Redundant Individual GPU Neural Training Scripts
Individual standalone scripts for specific PyTorch deep learning architectures. All of their model architectures (Tabular ResNet, FT-Transformer, Dual-Stream BiGRU, RealMLP, DCN-v2, Dilated CNN) are now consolidated into `pipelines/train_gpu_neural_suite.py`:
- `train_gpu_tabular_resnet.py`
- `train_gpu_dual_stream_resnet_bigru.py`
- `train_gpu_ft_transformer.py`
- `train_gpu_cnn_bilstm_engineered_suite.py`
- `train_local_gpu_apex_suite.py`
- `train_gpu_deep_learning_suite.py`

### 4. Superseded Research & Ablation Runs
Initial and exploratory ablation experiments. The standardized research suite is maintained in `experiments/ablation.py`, `experiments/advanced_eda.py`, and `pipelines/run_championship_models.py`:
- `run_advanced_championship_experiments.py`
- `run_full_advanced_eda_ablation.py`
- `run_generative_experiments.py` (superseded by generative harmonic suite)
- `run_repayment_deterioration_ablation.py`
- `evaluate_financial_domain_features.py`
- `run_advanced_momentum_and_stress_champion.py` (consolidated into `pipelines/run_championship_models.py`)
- `run_false_positive_reduction_champion.py` (consolidated into `pipelines/run_championship_models.py`)
- `run_generative_improvements_and_harmonics.py` (consolidated into `pipelines/run_championship_models.py`)

### 5. Duplicate Root Submission CSVs (`root_newone_csvs/`)
All 42 `newone*.csv` submission files (`newone10.csv` through `newone65.csv`) are 100% verified, backed up, and permanently archived in [`submissions/`](../submissions/). The duplicate copies that were generated in the root directory have been quarantined here to keep the project root clean and professional.

---

## Action Instructions for User
- If you wish to delete all these redundant files permanently, you can safely remove this folder:
  ```bash
  rm -rf deletable_files
  ```
- If you want to keep them for historical reference, you can leave them here or move them into an archive branch.
