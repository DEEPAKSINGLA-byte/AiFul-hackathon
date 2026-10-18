"""
=====================================================================================
AIFUL CREDIT DEFAULT: REMOTE HEAVY 10-FOLD 10-SEED LIGHTGBM PIPELINE
=====================================================================================
Platform: Dedicated Remote Compute Node (24 OpenMP Worker Threads | 28 vCPUs)
Architecture:
- 199 Features (including Reman Round-3 Month-13 relative, Implied APR, Min-Pay Tiers)
- Leak-Free Out-of-Fold Target & Interaction Encodings
- 10-Fold Cross-Validation x 10 Diverse Random Seeds (100 models total)
- Nested Platt Scaling Calibration (8.27% Empirical Prior)
=====================================================================================
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

os.environ['OMP_NUM_THREADS'] = '24'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets") if os.path.exists(os.path.join(BASE_DIR, "datasets")) else os.path.join(BASE_DIR, "data")
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")
os.makedirs(SUBMISSIONS_DIR, exist_ok=True)

from aiful.data import load_and_clean_data
from aiful.features import build_features

print("=" * 85)
print("AIFUL CREDIT DEFAULT: REMOTE HEAVY 10-FOLD 10-SEED CPU PIPELINE")
print("Platform: Remote Server (24 OpenMP Worker Threads | 28 vCPUs)")
print("100 Models: 10 Stratified Folds x 10 Seeds with 199 Features")
print("=" * 85)

t_start = time.time()

# 1. Load Data
print("\n[Step 1/4] Loading Data & Constructing 199-Feature Matrix...")
cust, train, test = load_and_clean_data(verbose=False)
TARGET = '24-Month Default Flag'
y = train[TARGET].astype(int).values
N_TRAIN = len(train)
N_TEST = len(test)

X, Xt, feature_names, tr_ids, te_ids = build_features(train, test, cust, 'post_eda', n_jobs=24, verbose=False)
print(f"  ✓ Training Portfolio: {X.shape[0]} rows x {X.shape[1]} features")
print(f"  ✓ Test Cohort:        {Xt.shape[0]} rows x {Xt.shape[1]} features")

# 2. Leak-Free Out-of-Fold Target Encoding
print("\n[Step 2/4] Generating Leak-Free Out-of-Fold Bayesian Target Encodings...")
interaction_pairs = [
    ('Occupation Category', 'Industry Category'),
    ('Application Channel', 'Residence Ownership Status'),
    ('Company Size Category', 'Auto-Debit Flag'),
    ('Education Level', 'Marital Status'),
    ('SETTLEMENT_TYPE', 'Occupation Category')
]

skf_te = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
X_enhanced = X.copy()
Xt_enhanced = Xt.copy()

prior_mean = y.mean()
smooth_m = 30.0

for c1, c2 in interaction_pairs:
    if c1 in X.columns and c2 in X.columns:
        inter_name = f"te_{c1}_x_{c2}"
        s_tr = X[c1].astype(str) + "___" + X[c2].astype(str)
        s_te = Xt[c1].astype(str) + "___" + Xt[c2].astype(str)
        
        oof_col = np.full(N_TRAIN, prior_mean, dtype=np.float32)
        for fold, (trn_idx, val_idx) in enumerate(skf_te.split(X, y)):
            f_s_tr = s_tr.iloc[trn_idx]
            f_y_tr = y[trn_idx]
            stats = pd.DataFrame({'cat': f_s_tr, 'y': f_y_tr}).groupby('cat')['y'].agg(['count', 'mean'])
            smoothed = (stats['count'] * stats['mean'] + smooth_m * prior_mean) / (stats['count'] + smooth_m)
            oof_col[val_idx] = s_tr.iloc[val_idx].map(smoothed).fillna(prior_mean).values
        
        # Test encoding
        full_stats = pd.DataFrame({'cat': s_tr, 'y': y}).groupby('cat')['y'].agg(['count', 'mean'])
        full_smoothed = (full_stats['count'] * full_stats['mean'] + smooth_m * prior_mean) / (full_stats['count'] + smooth_m)
        te_col = s_te.map(full_smoothed).fillna(prior_mean).values
        
        X_enhanced[inter_name] = oof_col
        Xt_enhanced[inter_name] = te_col

print(f"  ✓ Added {len(interaction_pairs)} interaction target features. Total features: {X_enhanced.shape[1]}")

# 3. 10-Fold 10-Seed LightGBM
print("\n[Step 3/4] Training 10-Fold 10-Seed LightGBM (100 Models Total)...")
lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'learning_rate': 0.025,
    'num_leaves': 45,
    'max_depth': 7,
    'min_child_samples': 75,
    'subsample': 0.75,
    'colsample_bytree': 0.45,
    'reg_alpha': 3.80,
    'reg_lambda': 1.50,
    'n_estimators': 3500,
    'n_jobs': 24,
    'verbose': -1
}

seeds = [42, 100, 2026, 777, 999, 1234, 555, 888, 314, 271]

oof_accum = np.zeros(N_TRAIN, dtype=np.float64)
test_accum = np.zeros(N_TEST, dtype=np.float64)

for s_idx, seed in enumerate(seeds):
    t_s = time.time()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
    oof_s = np.zeros(N_TRAIN, dtype=np.float32)
    test_s = np.zeros(N_TEST, dtype=np.float32)
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_enhanced, y)):
        X_tr, y_tr = X_enhanced.iloc[trn_idx], y[trn_idx]
        X_val, y_val = X_enhanced.iloc[val_idx], y[val_idx]
        
        clf = lgb.LGBMClassifier(**lgb_params, random_state=seed + fold * 100)
        clf.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False)]
        )
        oof_s[val_idx] = clf.predict_proba(X_val)[:, 1]
        test_s += clf.predict_proba(Xt_enhanced)[:, 1] / 10.0
        
    s_auc = roc_auc_score(y, oof_s)
    oof_accum += oof_s / len(seeds)
    test_accum += test_s / len(seeds)
    running_auc = roc_auc_score(y, oof_accum * (len(seeds) / (s_idx + 1)))
    print(f"  * Seed {s_idx+1:2d}/10 ({seed:4d}) in {time.time() - t_s:4.1f}s | Single Seed AUC: {s_auc:.5f} | Running Bagged AUC: {running_auc:.5f}")

auc_100m = roc_auc_score(y, oof_accum)
ap_100m = average_precision_score(y, oof_accum)
print(f"\n★ 10-Fold 10-Seed LightGBM OOF ROC-AUC: {auc_100m:.5f} | PR-AUC: {ap_100m:.5f}")

# 4. Out-of-Fold Calibration & Submission Generation
print("\n[Step 4/4] Out-of-Fold Probability Calibration (8.27% Prior)...")
p_tr = np.clip(oof_accum, 1e-5, 1 - 1e-5)
log_odds_tr = np.log(p_tr / (1 - p_tr)).reshape(-1, 1)

p_te = np.clip(test_accum, 1e-5, 1 - 1e-5)
log_odds_te = np.log(p_te / (1 - p_te)).reshape(-1, 1)

lr_cal = LogisticRegression(C=1.0)
lr_cal.fit(log_odds_tr, y)
calibrated_test = lr_cal.predict_proba(log_odds_te)[:, 1]

sub_out_path = os.path.join(SUBMISSIONS_DIR, f"sub_remote_heavy_10x10_lgb_auc_{auc_100m:.5f}.csv")
pd.DataFrame({
    'ID': test['ID'].values.astype(int),
    TARGET: calibrated_test
}).to_csv(sub_out_path, index=False)
print(f"✓ Saved Calibrated Heavy 10x10 GBDT Submission: {sub_out_path}")
print(f"  * Calibrated Mean Probability: {calibrated_test.mean():.5f} (True Prior: 8.27%)")

total_elapsed = time.time() - t_start
print(f"\n★ REMOTE HEAVY 10x10 PIPELINE COMPLETED IN {total_elapsed/60:.2f} MINUTES!")
