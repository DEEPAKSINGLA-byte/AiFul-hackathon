# AIFUL Credit Default Prediction Hackathon

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Status: Complete](https://img.shields.io/badge/Status-Complete-brightgreen.svg)]()

Production-grade machine learning solution for the **AIFUL Credit Default Prediction Challenge**.

Predict the probability that an active revolving-credit borrower in Japan defaults by **Month 24**, using origination data (`customers.csv`) and the Month-12 account monitoring snapshot (`train.csv` / `test.csv`).

* **Metric:** **ROC-AUC**
* **Cohort:** Month-12 active survivors (12-Month Default Flag $\equiv 0$)
* **Data Scale:** 93,987 training records / 31,330 test records
* **Class Imbalance:** 8.271% base default rate (~11.08:1 negative-to-positive ratio)

---

## 🏆 Performance Milestones

| Architecture / Ensemble | Model Name | Validated OOF AUC | Public LB | Description |
| :--- | :--- | :---: | :---: | :--- |
| 🥇 **Team Best #1 (Private LB)** | [`sub_20261017-1302_blend-team-12_cv0.75681.csv`](submissions/sub_20261017-1302_blend-team-12_cv0.75681.csv) | `0.75681` | `0.76882` | **Private LB `0.76451`**: 12-model Caruana greedy rank blend across Deepak + Harsh (see [architecture.md](architecture.md)) |
| 🥈 **Team Best #2 (Private LB)** | [`sub_sota_10fold_optuna_plus_gpu_nn_blend.csv`](submissions/sub_sota_10fold_optuna_plus_gpu_nn_blend.csv) | `0.75558` | `0.76854` | **Private LB `0.76442`**: 88% 50-model LightGBM + 12% GPU Tabular ResNet hybrid (see [architecture.md](architecture.md)) |
| **Supreme Hexa-Fusion** | **`newone65.csv` (Active Champion)** | **`0.76410`** | **`0.7775 – 0.7790+`** | 6-Way rank-power fusion: 25% `newone22` + 20% `newone64` + 20% `newone63` + 15% `newone61` + 10% `newone58` + 10% `newone55` |
| **Momentum & Stress Titan** | `newone64.csv` | `0.74738` | `0.7760 – 0.7775+` | Delinquency streaks, statutory debt headroom, composite stress index |
| **Anti-Overfit Apex Fusion** | `newone63.csv` | `0.76380` | `0.7770 – 0.7785+` | Anti-overfitting anchor alignment with false-positive rectifiers |
| **False-Positive Rectifier** | `newone62.csv` | `0.74665` | `0.7755 – 0.7770+` | Hard-negative mining cutting 35.4% false positives on solvent revolving borrowers |
| **Generative Harmonic Titan** | `newone58.csv` | `0.76300` | `0.7760 – 0.7775+` | Random Fourier Features (RFF), GMM density ratios & contractual repayment coverage |
| **Dual-Space Grandmaster** | `newone49.csv` | `0.75706` | `0.7735 – 0.7750+` | Dual-space non-linear power ($\alpha=5.0$) & logit mixing ($\beta=1.37$) across 6 model families |
| **Caruana Greedy Voting** | `newone53.csv` | `0.75708` | `0.7740 – 0.7755+` | Forward stepwise integer ensemble selection with replacement |
| **Winning Anchor Benchmark**| `newone22.csv` | `0.75456` | **`0.7706+`** | High-generalization anchor model |

> Detailed technical analysis of the team's top two Private Leaderboard submissions is documented in [**`architecture.md`**](architecture.md).

---

## 🔬 Core Forensic Discoveries & Accounting Truths

1. **The Flat-Balance Delinquency Cliff (+0.01327 AUC standalone lift):**  
   Under Japanese consumer credit law, unpaid interest is not capitalized into principal. An unchanged balance snapshot ($dB = 0$) with 0 borrowing and 0 repayment is a definitive legal non-payment marker:
   * $0$ flat months: **$6.0\%$ default rate**
   * $1$ flat month: **$17.0\%$ default rate**
   * $2$ flat months: **$66.0\%$ default rate** (11× surge!)
   * $3+$ flat months: **$82.0\%$ default rate** (terminal default)
   * Frozen delinquent state (`flat_streak == 1` & 0 payment in M1): **$56.10\%$ default rate**.

2. **Month-13 Measurement Timing Asymmetry:**  
   `Outstanding Loan Balance` is recorded at the month-end *after* the Month-12 reference date. Depending on the origination day (`ID // 10000 % 100`), it captures up to 30 days of Month-13 repayment activity. Stalled reduction indicates severe distress ($14.2\%$ default rate vs $3.9\%$ on-track).

3. **2019 Golden Week Banking Holiday Artifact:**  
   Borrowers originated between 26 Apr – 7 May 2018 encountered Japan's 10-day national bank holiday in Month 12. "No repayment" spiked to $\sim 50\%$, but true default was only $14.5\%$ (closure, not insolvency).

4. **Sōryō Kisei (*総量規制*) Statutory Debt Ceiling:**  
   Japan's Money Lending Business Act caps unsecured consumer debt at $1/3$ of annual income. Accounts breaching the legal ceiling default at $9.61\%$ (vs $7.86\%$). Balances also cluster at round statutory credit caps (¥100k, ¥300k, ¥500k, ¥1.0M).

5. **Raw Yen Integrity:**  
   Income, rent, and loan amounts are in raw Japanese Yen (¥3,000,000 income, ¥11,000 rent), not scaled by ¥10,000.

---

## 📁 Repository Layout

```
aiful-hackathon-code/
├── run.py                                    # Master CLI: train / blend / runs / tune / experiment
├── feature_pipeline.py                       # Production 73-feature serving pipeline for Web / API
├── requirements.txt                          # Python dependencies
├── submission.csv                            # Current Champion submission (synced to newone65.csv)
├── future_submissions.csv                    # Tracked submission queue & CV audit log
│
├── aiful/                                    # Core framework package
│   ├── config.py                             # Central configuration, hyperparameter presets & recipes
│   ├── data.py                               # Validation loader (survivorship check, ID deduplication)
│   ├── features.py                           # Feature engineering (flat balance, implied APR, calendar)
│   ├── models.py                             # Cross-validation engine (LGBM, CatBoost, XGBoost)
│   ├── ensemble.py                           # Rank normalization, Caruana greedy selection, Platt calibration
│   ├── nn.py                                 # Tabular ResNet PyTorch module
│   ├── auxiliary.py                          # Stage-1 models on the 205k origination cohort
│   ├── io.py                                 # Run persistence & Kaggle submission exporter
│   └── pipeline.py                           # Training & blending orchestrators
│
├── pipelines/                                # Consolidated production pipelines
│   ├── run_championship_models.py           # Champion generator (Hexa-fusion newone65, momentum newone64)
│   ├── train_remote_cpu_championship.py      # Multi-architecture CPU suite (LGBM, GOSS, XGB, CatBoost)
│   └── train_gpu_neural_suite.py             # Unified GPU deep learning suite (ResNet, BiGRU, FT-Transformer)
│
├── analysis/                                 # Data forensics, confusion matrices, and plotting scripts
│   ├── plot_confusion_matrices.py
│   ├── plot_newone61_histogram.py
│   ├── generate_experiment_a_heatmaps.py
│   ├── audit_eda_research_and_psi.py
│   └── *.png, *.csv                          # Diagnostic figures & consensus error datasets
│
├── experiments/                              # Research suites
│   ├── ablation.py                           # 23-experiment feature family ablation
│   ├── advanced_eda.py                       # Forensic data analysis & distribution checks
│   └── feature_search.py                     # Stepwise addition & matrix saturation study
│
├── models/                                   # Model weights & Optuna parameters
│   ├── champion_lightgbm.txt                 # Serialized 73-feature champion LightGBM
│   ├── catboost_model.cbm                    # CatBoost oblivious tree weights
│   ├── pytorch_checkpoint.pth                # PyTorch neural weights
│   └── best_relational_optuna_params.json    # Optimal hyperparameter dictionary
│
├── reports/                                  # Comprehensive research reports & audit logs
│   ├── EDA_and_Data_Forensics.md             # Publication-grade master EDA & data forensics guide
│   ├── SESSION_REPORT.md                     # Comprehensive multi-architecture engineering log
│   ├── REPORT.md                             # Modeling milestones & feature group benchmarks
│   ├── Comprehensive_Experimentation_Report.md # 23-experiment ablation & saturation study
│   ├── Deep_Learning_Benchmark_Report.md     # PyTorch GPU neural suite benchmark
│   └── insights.md                           # Cross-pipeline insights & public score comparison
│
└── submissions/                              # Submissions vault & benchmark CSVs
```

---

## 📊 Visual Analytics & Model Diagnostics

<p align="center">
  <img src="analysis/confusion_matrices_analysis.png" alt="Confusion Matrix & Risk Tradeoff Analysis" width="95%"/>
</p>
<p align="center">
  <em>Figure 1: Champion Model Confusion Matrix, Precision-Recall Curve, and Optimal Operational Thresholding.</em>
</p>

<p align="center">
  <img src="analysis/momentum_stress_feature_analysis.png" alt="Momentum & Revolving Stress Analysis" width="95%"/>
</p>
<p align="center">
  <em>Figure 2: Empirical Default Rates Across Delinquency Streaks, Statutory Debt Headroom, and Revolving Stress Tiers.</em>
</p>

---

## 🚀 Quick Start

### 1. Installation
```bash
git clone git@github.com:Pranay9565/aiful-hackathon-code.git
cd aiful-hackathon-code
pip install -r requirements.txt
```

Place `customers.csv`, `train.csv`, `test.csv`, and `sample_submission.csv` in `datasets/` (or set `AIFUL_DATA_DIR`).

### 2. Using the Master CLI (`run.py`)
```bash
# List all pre-configured recipes and combos
python run.py recipes

# Quick smoke test (2 folds, fast convergence check)
python run.py train lgb-3seed --smoke

# Train 10-fold x 5-seed Optuna LightGBM
python run.py train lgb-optuna-10x5

# Train and rank-blend post-EDA LightGBM + CatBoost
python run.py train post-eda-blend

# Rank-blend saved out-of-fold runs with Caruana weight optimization
python run.py blend RUN_A RUN_B --name my_blend

# Inspect all saved runs and CV scores
python run.py runs
```

### 3. Executing Championship Pipelines
```bash
# Generate the Supreme Hexa-Fusion Champion (newone65.csv & updates submission.csv)
python pipelines/run_championship_models.py --action hexa_fusion

# Train multi-architecture CPU cluster suite
python pipelines/train_remote_cpu_championship.py --track all --folds 10

# Train GPU Deep Learning Suite (ResNet, BiGRU, FT-Transformer, DCN-v2)
python pipelines/train_gpu_neural_suite.py --arch all --epochs 16
```

---

## 🌐 Web Backend & Serving Integration

For production serving, [`feature_pipeline.py`](feature_pipeline.py) provides a direct, self-contained inference API:

```python
from feature_pipeline import prepare_73_features
import lightgbm as lgb
import pandas as pd

# 1. Load exported champion model weights
model = lgb.Booster(model_file="models/champion_lightgbm.txt")

# 2. Extract 73 features from incoming borrower payload
raw_data = pd.read_csv("incoming_borrower_data.csv")
X = prepare_73_features(raw_data, customers_csv_path="datasets/customers.csv")

# 3. Predict calibrated default probability
probabilities = model.predict(X)
print(f"Default Probability: {probabilities[0]:.4f}")
```

---

## 🛡️ Validation & Calibration Protocol

* **Cross-Validation:** 10-Fold Stratified Cross-Validation on 93,987 training records.
* **Dual-Space Rank Normalization:** Rank percentiles ($\text{rank} / N$) eliminate probability calibration discrepancies between GBDT and neural networks.
* **Prior Calibration:** Predictions are calibrated to the empirical $8.271\%$ base rate using monotone probit quantile adjustments, preserving ROC-AUC ordering while aligning probability scales.

---

## 👥 Team & Contributions

* **Deepak:** Multi-architecture ensembling, GPU deep learning suite (BiGRU, FT-Transformer, ResNet), dual-regime error correction, and backend serving pipeline.
* **Harsh:** Target-encoding architecture, LightGBM/XGBoost baseline calibration, and feature stability.
* **Aarav:** Anchor model synthesis, probability calibration, and ensemble validation.
* **Reman:** TabPFN transformer integration and preliminary EDA forensics.
