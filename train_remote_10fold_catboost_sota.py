#!/usr/bin/env python3
"""
==========================================================================================
AIFUL CREDIT DEFAULT: 10-FOLD CATBOOST OBLIVIOUS DECISION TREE SOTA (28-vCPU)
Remote Host: user@172.18.41.30
==========================================================================================
Trains:
- 10-Fold Stratified CatBoost Classifier on 184 features (build + aux + deepak_block)
- Depth 7, 1500 iterations, 24 CPU worker threads
- Oblivious decision trees with symmetric split diversity (orthogonal to LightGBM/XGBoost)
- Generates 10-Fold OOF Predictions & Calibrated Test Submission
==========================================================================================
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, norm
from scipy.optimize import root_scalar
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from catboost import CatBoostClassifier
import zoo_features
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = Path("datasets")
SUBS_DIR = os.path.join(BASE_DIR, "submissions")
RUNS_DIR = os.path.join(BASE_DIR, "runs")
os.makedirs(SUBS_DIR, exist_ok=True)
os.makedirs(RUNS_DIR, exist_ok=True)

TARGET = "24-Month Default Flag"
N_JOBS = 24
N_FOLDS = 10

print("=" * 90)
print("AIFUL CREDIT DEFAULT: 10-FOLD CATBOOST OBLIVIOUS DECISION TREE SOTA (28-vCPU)")
print(f"CPUs Allocated: {N_JOBS} | Target: {TARGET} | Folds: {N_FOLDS}")
print("=" * 90)

t0 = time.time()
print("\n[Step 1/3] Loading 184 Zoo Features via zoo_features.load()...")
X, y, Xt, test_ids = zoo_features.load(data_dir=DATA_DIR, use_aux_v2=True, use_deepak_block=True, fast=True, n_jobs=N_JOBS)
print(f"Train Shape: {X.shape} | Test Shape: {Xt.shape} | Positive Rate: {y.mean():.4f}")

# CatBoost categorical column indices
cat_cols = [c for c in zoo_features.CAT_COLS if c in X.columns]
cat_indices = [X.columns.get_loc(c) for c in cat_cols]
print(f"Native Categorical Features ({len(cat_cols)}): {cat_cols}")

print(f"\n[Step 2/3] Training 10-Fold CatBoost SOTA (depth=7, iter=1500, threads={N_JOBS})...")
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

oof_preds = np.zeros(len(y), dtype=float)
test_preds = np.zeros(len(Xt), dtype=float)

cb_params = {
    'iterations': 1500,
    'depth': 7,
    'learning_rate': 0.035,
    'l2_leaf_reg': 5.0,
    'loss_function': 'Logloss',
    'eval_metric': 'AUC',
    'random_seed': 42,
    'thread_count': N_JOBS,
    'verbose': False
}

for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
    t_f = time.time()
    X_tr, y_tr = X.iloc[trn_idx], y.iloc[trn_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    cb = CatBoostClassifier(**cb_params, early_stopping_rounds=80)
    cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cat_indices, verbose=False)
    
    val_pred = cb.predict_proba(X_va)[:, 1]
    oof_preds[val_idx] = val_pred
    test_preds += cb.predict_proba(Xt)[:, 1] / N_FOLDS
    
    f_auc = roc_auc_score(y_va, val_pred)
    f_pr = average_precision_score(y_va, val_pred)
    print(f"  * Fold {fold+1:2d}/{N_FOLDS} | AUC: {f_auc:.5f} | PR-AUC: {f_pr:.5f} | Iterations: {cb.get_best_iteration():4d} | Time: {time.time()-t_f:.1f}s")

oof_auc = roc_auc_score(y, oof_preds)
oof_pr = average_precision_score(y, oof_preds)
print(f"\n★ 10-FOLD CATBOOST SOTA OOF ROC-AUC: {oof_auc:.5f} | PR-AUC: {oof_pr:.5f}")

print("\n[Step 3/3] Quantile Calibrating & Saving Deliverables...")
def calibrate_to_prior(ranked_p, target_mean=0.08271):
    ranked_p = np.clip(ranked_p, 1e-5, 1 - 1e-5)
    z = norm.ppf(ranked_p)
    def f(d):
        return np.mean(1 / (1 + np.exp(-(z + d)))) - target_mean
    sol = root_scalar(f, bracket=[-5, 5], method='brentq')
    cal = 1 / (1 + np.exp(-(z + sol.root)))
    return np.clip(cal, 0.005, 0.95)

cal_test = calibrate_to_prior(rankdata(test_preds) / len(test_preds))

sub_path = os.path.join(SUBS_DIR, f"sub_catboost_10f_zoo_sota_auc_{oof_auc:.5f}.csv")
oof_path = os.path.join(RUNS_DIR, f"oof_catboost_10f_zoo_sota_auc_{oof_auc:.5f}.csv")

df_sub = pd.DataFrame({'ID': test_ids.astype(int), TARGET: cal_test})
df_sub.to_csv(sub_path, index=False)

df_oof = pd.DataFrame({'ID': pd.read_csv(DATA_DIR / 'train.csv')['ID'].dropna().astype(int), 'true_target': y, 'oof_pred': oof_preds})
df_oof.to_csv(oof_path, index=False)

print(f"✓ Saved Submission: {sub_path}")
print(f"✓ Saved OOF Predictions: {oof_path}")
print(f"✓ Submission Mean: {cal_test.mean():.5f} | Min: {cal_test.min():.5f} | Max: {cal_test.max():.5f}")

elapsed = time.time() - t0
print(f"\n★ ALL COMPLETED IN {elapsed/60:.2f} MINUTES!")
