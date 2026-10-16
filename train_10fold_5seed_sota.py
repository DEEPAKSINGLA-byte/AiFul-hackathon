#!/usr/bin/env python3
"""
AIFUL Credit Default Prediction Hackathon
Step 1: 10-Fold Stratified Cross-Validation + 5-Seed Optuna LightGBM (90% Data Advantage)
Total Models: 50 Fold-Models (10 Folds x 5 Seeds)
Hardware: Remote 24-Thread Server (user@172.18.41.30)
Target: Break 0.77000+ on Kaggle Public Leaderboard
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

from src.data import load_and_clean_data
from src.auxiliary import train_twin_auxiliary
from src.features import build_unified_features

N_SPLITS = 10
SEEDS = [42, 100, 777, 2024, 2026]
N_JOBS = 24

print("=" * 80)
print("AIFUL CREDIT DEFAULT: 10-FOLD CV x 5-SEED OPTUNA SOTA ENSEMBLE")
print(f"Protocol: {N_SPLITS} Folds (90% Train Data) x {len(SEEDS)} Seeds = 50 Total Models")
print(f"Hardware: Remote Compute Node ({N_JOBS} OpenMP Threads | 28 vCPUs)")
print("=" * 80)

# 1. Load Sanitized Data
cust, train, test = load_and_clean_data(data_dir='datasets')
train_ids = set(train['ID'])
test_ids = set(test['ID'])

# Twin Auxiliary Models
aux_df = train_twin_auxiliary(cust, train_ids, test_ids, n_splits=5, seed=42, n_jobs=N_JOBS)

# Unified Feature Matrix
X, tr_ids = build_unified_features(train, cust, aux_df)
Xt, te_ids = build_unified_features(test, cust, aux_df)
y = train['24-Month Default Flag'].astype(int).values

# 2. Comprehensive Calendar Seasonality & Interaction Multipliers
def add_all_advanced_features(df, ids):
    f = pd.DataFrame(index=df.index)
    
    # Calendar & Date Encodings
    doy = ids.values // 10000 - 21184
    date = pd.DatetimeIndex(pd.Timestamp('2017-12-31') + pd.to_timedelta(doy, unit='D'))
    
    month = date.month.to_numpy(float)
    day = date.day.to_numpy(float)
    dow = date.dayofweek.to_numpy(float)
    doy_val = date.dayofyear.to_numpy(float)
    
    # Cyclical Calendar Encodings
    f['sin_month'] = np.sin(2.0 * np.pi * month / 12.0).astype(np.float32)
    f['cos_month'] = np.cos(2.0 * np.pi * month / 12.0).astype(np.float32)
    f['sin_dow'] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    f['cos_dow'] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    f['sin_doy'] = np.sin(2.0 * np.pi * doy_val / 365.25).astype(np.float32)
    f['cos_doy'] = np.cos(2.0 * np.pi * doy_val / 365.25).astype(np.float32)
    
    # Japanese Macro Seasonality
    f['is_fiscal_yearend'] = ((month == 3) & (day >= 15)).astype(np.int32)
    f['is_summer_bonus_window'] = ((month == 6) | (month == 7)).astype(np.int32)
    f['is_winter_bonus_window'] = (month == 12).astype(np.int32)
    f['is_golden_week_distress'] = (((month == 4) & (day >= 25)) | ((month == 5) & (day <= 6))).astype(np.int32)
    
    # Payday Proximity (Japanese standard 25th)
    f['dist_to_payday'] = np.abs(day - 25.0).astype(np.float32)
    f['is_pre_payday_distress'] = ((day >= 18) & (day <= 24)).astype(np.int32)
    f['is_month_end_app'] = (day >= 24).astype(np.int32)
    
    # Financial Capacity Ratios
    inc = df['Total Annual Income'].clip(lower=100000)
    bal = df['Outstanding Loan Balance']
    repay1 = df['Repayment Amount (Past 1 Month)']
    borrow1 = df['Additional Borrowing Amount (Past 1 Month)']
    f['repay_to_income_ann'] = (repay1 * 12.0 / inc).astype(np.float32)
    f['borrow_to_income_ann'] = (borrow1 * 12.0 / inc).astype(np.float32)
    f['net_cashflow_to_inc'] = ((borrow1 - repay1) * 12.0 / inc).astype(np.float32)
    f['legal_cap_utilization'] = (bal / (inc / 3.0 + 1.0)).astype(np.float32)
    f['severe_overleverage'] = (f['legal_cap_utilization'] > 0.95).astype(np.int32)
    
    # Delinquency Multipliers
    f['delinq_x_overleverage'] = (df['delinq_1m'] * f['severe_overleverage']).astype(np.int32)
    f['delinq_x_unverified_inc'] = (df['delinq_1m'] * df['unverified_inc_surge']).astype(np.int32)
    f['delinq_x_neg_work'] = (df['delinq_1m'] * df['is_negative_work_experience']).astype(np.int32)
    f['delinq_momentum'] = (df['delinq_2m'] - df['delinq_1m']).astype(np.int32)
    f['flat_x_breach'] = (df['flat_run_recent'] * df['soryo_kisei_breach']).astype(np.float32)
    
    # Seasonality Interaction with Overleverage
    f['fiscal_yearend_x_overleverage'] = (f['is_fiscal_yearend'] * f['severe_overleverage']).astype(np.int32)
    f['pre_payday_x_delinq'] = (f['is_pre_payday_distress'] * df['delinq_1m']).astype(np.int32)
    return f

print("\n[Step 1/3] Building Grandmaster 189-Feature Matrix...")
t0 = time.time()
X_full = pd.concat([X, add_all_advanced_features(X, tr_ids)], axis=1)
Xt_full = pd.concat([Xt, add_all_advanced_features(Xt, te_ids)], axis=1)

CAT_COLS = [
    'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
    'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
    'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag',
    'Income Proof Submitted'
]
valid_cats = [c for c in CAT_COLS if c in X_full.columns]
for c in valid_cats:
    X_full[c] = X_full[c].fillna(-1).astype(int)
    Xt_full[c] = Xt_full[c].fillna(-1).astype(int)

print(f"✓ Grandmaster Matrix Ready: Train {X_full.shape} | Test {Xt_full.shape} ({time.time()-t0:.1f}s)")

# 3. Winning Optuna Hyperparameter Dictionary
optuna_params = dict(
    n_estimators=4500,
    learning_rate=0.025,
    num_leaves=45,
    max_depth=7,
    min_child_samples=75,
    colsample_bytree=0.45,
    subsample=0.70,
    subsample_freq=1,
    reg_lambda=1.3726,
    reg_alpha=3.7973,
    cat_smooth=24.31,
    cat_l2=23.33,
    verbose=-1,
    n_jobs=N_JOBS
)

# 4. Execute 10-Fold CV across 5 Diverse Random Seeds
print(f"\n[Step 2/3] Training 10-Fold CV across {len(SEEDS)} Seeds ({len(SEEDS)*N_SPLITS} Models Total)...")
total_start = time.time()

oof_total = np.zeros(len(y), dtype=np.float32)
test_total = np.zeros(len(Xt_full), dtype=np.float32)
seed_scores = []

for s_idx, s in enumerate(SEEDS):
    t_seed = time.time()
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=s)
    oof_s = np.zeros(len(y), dtype=np.float32)
    test_s = np.zeros(len(Xt_full), dtype=np.float32)
    
    optuna_params['random_state'] = s
    
    for fold_i, (trn_idx, val_idx) in enumerate(skf.split(X_full, y)):
        m = lgb.LGBMClassifier(**optuna_params)
        m.fit(
            X_full.iloc[trn_idx], y[trn_idx],
            eval_set=[(X_full.iloc[val_idx], y[val_idx])],
            categorical_feature=valid_cats,
            callbacks=[lgb.early_stopping(200, verbose=False)]
        )
        oof_s[val_idx] = m.predict_proba(X_full.iloc[val_idx])[:, 1]
        test_s += m.predict_proba(Xt_full)[:, 1] / float(N_SPLITS)
        
    auc_s = roc_auc_score(y, oof_s)
    pr_s = average_precision_score(y, oof_s)
    seed_scores.append(auc_s)
    
    oof_total += oof_s / float(len(SEEDS))
    test_total += test_s / float(len(SEEDS))
    
    # Running cumulative average score
    running_auc = roc_auc_score(y, oof_total * len(SEEDS) / (s_idx + 1))
    running_pr = average_precision_score(y, oof_total * len(SEEDS) / (s_idx + 1))
    print(f"  ★ Seed {s:<4} ({s_idx+1}/{len(SEEDS)}) | 10-Fold AUC: {auc_s:.5f} | Running Bagged AUC: {running_auc:.5f} | Running PR: {running_pr:.5f} ({time.time()-t_seed:.1f}s)")

final_auc = roc_auc_score(y, oof_total)
final_prauc = average_precision_score(y, oof_total)
total_duration = time.time() - total_start

print("\n" + "=" * 80)
print("★ 10-FOLD x 5-SEED OPTUNA SOTA ENSEMBLE RESULTS:")
print(f"  - Seeds Evaluated : {SEEDS}")
print(f"  - Mean Seed AUC   : {np.mean(seed_scores):.5f} (±{np.std(seed_scores):.4f})")
print(f"  - Final 50-Model OOF ROC-AUC : {final_auc:.5f}")
print(f"  - Final 50-Model OOF PR-AUC  : {final_prauc:.5f}")
print(f"  - Total Training Runtime     : {total_duration:.1f}s ({total_duration/60.0:.2f} mins)")
print("=" * 80)

# 5. Monotonic Platt Probability Calibration
print("\n[Step 3/3] Performing Platt Scaling Probability Calibration...")
feat_func = lambda v: np.column_stack([np.log(np.clip(v, 1e-6, 1)), np.log(np.clip(1 - v, 1e-6, 1))])
calib = LogisticRegression(C=1e6).fit(feat_func(oof_total), y)
final_test_calib = calib.predict_proba(feat_func(test_total))[:, 1]

sub_dir = Path('submissions')
sub_dir.mkdir(parents=True, exist_ok=True)

# 1. Uncalibrated Average Submission (Direct Tree Output)
sub_raw_path = sub_dir / f'sub_10fold_5seed_optuna_lgb_auc_{final_auc:.5f}.csv'
pd.DataFrame({'ID': te_ids.values, '24-Month Default Flag': test_total}).to_csv(sub_raw_path, index=False)
print(f"✓ Saved 10-Fold 5-Seed Direct Submission to: {sub_raw_path.resolve()}")
print(f"  Rows: {len(test_total):,} | Mean Prob: {test_total.mean():.4f} | Range: [{test_total.min():.4f}, {test_total.max():.4f}]")

# 2. Calibrated Submission
sub_calib_path = sub_dir / f'sub_10fold_5seed_optuna_lgb_calibrated_auc_{final_auc:.5f}.csv'
pd.DataFrame({'ID': te_ids.values, '24-Month Default Flag': final_test_calib}).to_csv(sub_calib_path, index=False)
print(f"✓ Saved 10-Fold 5-Seed Calibrated Submission to: {sub_calib_path.resolve()}")
print(f"  Rows: {len(final_test_calib):,} | Mean Prob: {final_test_calib.mean():.4f} | Range: [{final_test_calib.min():.4f}, {final_test_calib.max():.4f}]")

# Save OOF
oof_path = sub_dir / 'oof_predictions_10fold_5seed_optuna.csv'
pd.DataFrame({'ID': tr_ids.values, 'true_target': y, 'oof_10fold_5seed': oof_total}).to_csv(oof_path, index=False)
print(f"✓ Saved OOF predictions to: {oof_path.resolve()}")
