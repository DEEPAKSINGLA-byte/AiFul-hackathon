# AIFUL Credit Default Prediction Hackathon

Welcome to the production repository for the **AIFUL Credit Default Prediction Hackathon**.

This codebase implements a high-performance, leakage-safe credit risk modeling pipeline achieving **0.7547+ 5-Fold Stratified OOF ROC-AUC** via multi-model ensembling (LightGBM on Intel Core i7 HX multi-threading + CatBoost GPU & XGBoost GPU on NVIDIA RTX 4060).

---

## Repository Architecture

```
aiful-hackathon-code/
├── datasets/                          # Competition datasets (gitignored)
│   ├── customers.csv                  # Application-time features (t=0, N=205,637)
│   ├── train.csv                      # Month-12 features + 24M Default Target (N=93,987 clean)
│   ├── test.csv                       # Prediction features (t=12, N=31,330)
│   └── sample_submission.csv          # Submission format template
├── src/                               # Modular core machine learning package
│   ├── __init__.py                    # Package metadata
│   ├── data.py                        # Loading, cleaning (drop 3 null rows), dtypes downcasting, sanity assertions
│   ├── features.py                    # Unified feature engineering (decoded date, flat balance, delinquency, ratios)
│   ├── auxiliary.py                   # Stage-1 twin cohort auxiliary models (aux_def12, aux_closed) with 5-fold OOF
│   ├── models.py                      # Hardware-optimized CV trainers (LightGBM, CatBoost GPU, XGBoost GPU)
│   └── ensemble.py                    # Simplex rank blending, Platt logistic calibration, safe submission exporter
├── submissions/                       # Safe, non-overwriting submissions catalog
│   ├── README.md                      # Submissions index & cross-validation score leaderboard
│   ├── sub_super_ensemble_*.csv       # 50/50 blend with Harsh branch (~0.76+ expected ROC-AUC)
│   ├── sub_grandmaster_blend_*.csv    # Calibrated Rank Blend (0.75474 OOF ROC-AUC)
│   └── sub_lgb_*.csv / sub_cat_*.csv  # Individual model baseline predictions
├── eda_plots/                         # 14 diagnostic visualization PNGs
├── harsh/                             # Git worktree for branch 'harsh'
├── train.py                           # Main unified CLI training pipeline entry point
├── evaluate_auxiliary.py              # Controlled A/B ablation test comparing baseline vs auxiliary model
├── ensemble_toolkit.py                # Teammate CLI utility for blending predictions
├── ensemble_weights.json              # Config with exact model weights & validation metrics
├── TEAM_ENSEMBLE_GUIDE.md             # Teammate documentation for ensembling
├── EDA_Insights_Report.md             # 10-section comprehensive technical master report
└── EDA_Modules_1_to_3.ipynb           # Executable 6-module exploratory analysis notebook
```

---

## Quick-Start Commands

### 1. Train the Full Grandmaster Multi-Model Ensemble (GPU + CPU)
Trains LightGBM (16 OpenMP threads) + CatBoost GPU + XGBoost GPU on 171 unified features, optimizes simplex rank blend weights, and applies Platt probability calibration:
```bash
python3 train.py
```

### 2. Fast Single-Model Benchmark (LightGBM in ~15 Seconds)
```bash
python3 train.py --models lgb
```

### 3. Run the Controlled Leakage-Safe Auxiliary Model A/B Test
Audits data integrity, trains Stage 1 on 205k originations, and runs a paired statistical t-test comparing Baseline vs Auxiliary-enhanced LightGBM:
```bash
python3 evaluate_auxiliary.py
```

### 4. Blend Submissions with Teammates
```bash
# Rank average blend based on optimal JSON config:
python3 ensemble_toolkit.py --method rank --output submissions/final_rank_blend.csv

# 50/50 Cross-Branch Super-Ensemble with Harsh:
python3 ensemble_toolkit.py --method super-harsh --output submissions/final_super_ensemble.csv

# Custom weights with teammate files:
python3 ensemble_toolkit.py --custom submissions/sub_grandmaster_blend_auc_0.75474.csv:0.50 my_model.csv:0.50
```

---

## Key Technical Discoveries & Audits

1. **The 3 Ghost Rows in `train.csv`:**
   - Raw `train.csv` has 93,990 rows, with rows `93987–93989` completely blank (`NaN` across all 41 columns).
   - Handled via `src.data.load_and_clean_data()` by dropping missing IDs to yield exactly **93,987 clean rows**.
2. **The Currency Scale Reality:**
   - `Declared Annual Income` (median ¥3M) and `Rent Burden` (median ¥11k) are already in **raw JPY**, contrary to Excel dictionary notes.
3. **Decoded Origination Date from ID:**
   - `doy = ID // 10000 - 21184` maps to Day of Year in 2018 (`21185 = Jan 1, 2018`, `21549 = Dec 31, 2018`).
4. **Flat Balance Delinquency Detection:**
   - Because AIFUL does not capitalize unpaid interest into principal, an unchanged balance (`Bal_t - Bal_{t-1} == 0`) while balance $> 0$ indicates zero principal was repaid and zero was drawn—a direct arrears signature.
5. **Twin Auxiliary Models:**
   - Stage 1 trains on all 205,637 originations to predict both `aux_def12` (12-Month Default) and `aux_closed` (Voluntary Account Closure), overcoming survivorship bias.

---

## Documentation & References

- [Comprehensive EDA & Modeling Report](file:///home/deepak/aiful-hackathon-code/EDA_Insights_Report.md)
- [Teammate Ensembling Guide & Weight Specification](file:///home/deepak/aiful-hackathon-code/TEAM_ENSEMBLE_GUIDE.md)
- [Submissions Directory & Scores Catalog](file:///home/deepak/aiful-hackathon-code/submissions/README.md)
- [Ensemble Weights Config JSON](file:///home/deepak/aiful-hackathon-code/ensemble_weights.json)
