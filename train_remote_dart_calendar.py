#!/usr/bin/env python3
"""
AIFUL Credit Default Prediction Hackathon
Remote CPU Pipeline: Feature 4 (Japanese Macro Seasonality) + Feature 2 (DART Boosting)
Hardware: 24 OpenMP Threads on Remote Host (user@172.18.41.30)
"""

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

from src.data import load_and_clean_data
from src.auxiliary import train_twin_auxiliary
from src.features import build_unified_features

N_SPLITS = 5
SEED = 42
N_JOBS = 24

print("=" * 80)
print("AIFUL CREDIT DEFAULT: JAPANESE MACRO SEASONALITY + DART BOOSTING")
print(f"Executing on Remote Compute Node (24 OpenMP Workers | 28 vCPUs)")
print("=" * 80)

# 1. Load Data
cust, train, test = load_and_clean_data(data_dir='datasets')
train_ids = set(train['ID'])
test_ids = set(test['ID'])
aux_df = train_twin_auxiliary(cust, train_ids, test_ids, n_splits=5, seed=42, n_jobs=N_JOBS)

X, tr_ids = build_unified_features(train, cust, aux_df)
Xt, te_ids = build_unified_features(test, cust, aux_df)
y = train['24-Month Default Flag'].astype(int).values

# 2. Advanced Interaction + Feature 4 (Japanese Macro Seasonality & Calendar Encodings)
def add_macro_calendar_features(df, ids):
    f = pd.DataFrame(index=df.index)
    
    # Origination date decoding
    doy = ids.values // 10000 - 21184
    date = pd.Timestamp('2017-12-31') + pd.to_timedelta(doy, unit='D')
    
    date = pd.DatetimeIndex(date)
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
    
    # Japanese Macro Financial Seasonality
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

print("\n[Step 1/3] Engineering Japanese Macro Seasonality & Cyclical Features...")
t0 = time.time()
X_macro = pd.concat([X, add_macro_calendar_features(X, tr_ids)], axis=1)
Xt_macro = pd.concat([Xt, add_macro_calendar_features(Xt, te_ids)], axis=1)

CAT_COLS = [
    'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
    'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
    'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag',
    'Income Proof Submitted'
]
valid_cats = [c for c in CAT_COLS if c in X_macro.columns]
for c in valid_cats:
    X_macro[c] = X_macro[c].fillna(-1).astype(int)
    Xt_macro[c] = Xt_macro[c].fillna(-1).astype(int)

print(f"✓ Feature Matrix with Japanese Macro Calendar: Train {X_macro.shape} | Test {Xt_macro.shape} ({time.time()-t0:.1f}s)")

# Fixed 5-Fold Stratified Splits
folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X_macro, y))

# Load Best Optuna Hyperparameters
best_optuna = {
    'num_leaves': 45,
    'max_depth': 7,
    'min_child_samples': 75,
    'colsample_bytree': 0.45,
    'subsample': 0.70,
    'reg_lambda': 1.3726,
    'reg_alpha': 3.7973,
    'cat_smooth': 24.31,
    'cat_l2': 23.33
}

# -----------------------------------------------------------------------------
# Model A: GBDT with Macro Seasonality (3-Seed Bagging)
# -----------------------------------------------------------------------------
print("\n[Step 2/3] Training GBDT with Macro Seasonality (3-Seed Bagging)...")
SEEDS = [42, 100, 2026]
oof_gbdt_macro = np.zeros(len(y), dtype=np.float32)
test_gbdt_macro = np.zeros(len(Xt_macro), dtype=np.float32)
t0 = time.time()

for s_idx, s in enumerate(SEEDS):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
    oof_s = np.zeros(len(y), dtype=np.float32)
    test_s = np.zeros(len(Xt_macro), dtype=np.float32)
    
    p = dict(
        n_estimators=4500, learning_rate=0.025,
        num_leaves=best_optuna['num_leaves'], max_depth=best_optuna['max_depth'],
        min_child_samples=best_optuna['min_child_samples'],
        colsample_bytree=best_optuna['colsample_bytree'],
        subsample=best_optuna['subsample'], subsample_freq=1,
        reg_lambda=best_optuna['reg_lambda'], reg_alpha=best_optuna['reg_alpha'],
        cat_smooth=best_optuna['cat_smooth'], cat_l2=best_optuna['cat_l2'],
        verbose=-1, n_jobs=N_JOBS, random_state=s
    )
    for trn_idx, val_idx in skf.split(X_macro, y):
        m = lgb.LGBMClassifier(**p)
        m.fit(X_macro.iloc[trn_idx], y[trn_idx],
              eval_set=[(X_macro.iloc[val_idx], y[val_idx])],
              categorical_feature=valid_cats,
              callbacks=[lgb.early_stopping(200, verbose=False)])
        oof_s[val_idx] = m.predict_proba(X_macro.iloc[val_idx])[:, 1]
        test_s += m.predict_proba(Xt_macro)[:, 1] / 5.0
        
    auc_s = roc_auc_score(y, oof_s)
    oof_gbdt_macro += oof_s / len(SEEDS)
    test_gbdt_macro += test_s / len(SEEDS)
    print(f"  GBDT Seed {s} ({s_idx+1}/3): OOF AUC = {auc_s:.5f}")

auc_gbdt_macro = roc_auc_score(y, oof_gbdt_macro)
pr_gbdt_macro = average_precision_score(y, oof_gbdt_macro)
print(f"★ 3-Seed GBDT + Macro Seasonality OOF ROC-AUC: {auc_gbdt_macro:.5f} | PR-AUC: {pr_gbdt_macro:.5f} ({time.time()-t0:.1f}s)")

# -----------------------------------------------------------------------------
# Model B: Feature 2 - DART Boosting (Tree Dropout)
# -----------------------------------------------------------------------------
print("\n[Step 3/3] Training Feature 2: DART Boosting (Tree Dropout Engine)...")
t0 = time.time()
oof_dart = np.zeros(len(y), dtype=np.float32)
test_dart = np.zeros(len(Xt_macro), dtype=np.float32)

dart_params = dict(
    boosting_type='dart',
    drop_rate=0.10,          # Drop 10% of trees during training
    skip_drop=0.50,          # 50% chance to skip dropout per round
    max_drop=50,
    n_estimators=1800,       # Fixed robust tree count for DART
    learning_rate=0.035,
    num_leaves=40,
    max_depth=7,
    min_child_samples=80,
    colsample_bytree=0.45,
    subsample=0.75,
    subsample_freq=1,
    reg_lambda=2.0,
    reg_alpha=2.0,
    cat_smooth=20.0,
    cat_l2=20.0,
    verbose=-1,
    n_jobs=N_JOBS,
    random_state=SEED
)

for fold_i, (trn_idx, val_idx) in enumerate(folds):
    m_dart = lgb.LGBMClassifier(**dart_params)
    m_dart.fit(X_macro.iloc[trn_idx], y[trn_idx],
               categorical_feature=valid_cats)
    oof_dart[val_idx] = m_dart.predict_proba(X_macro.iloc[val_idx])[:, 1]
    test_dart += m_dart.predict_proba(Xt_macro)[:, 1] / N_SPLITS
    auc_i = roc_auc_score(y[val_idx], oof_dart[val_idx])
    print(f"  DART Fold {fold_i+1}/5: AUC = {auc_i:.5f}")

auc_dart = roc_auc_score(y, oof_dart)
pr_dart = average_precision_score(y, oof_dart)
print(f"★ DART Boosting OOF ROC-AUC: {auc_dart:.5f} | PR-AUC: {pr_dart:.5f} ({time.time()-t0:.1f}s)")

# Rank Correlation between GBDT and DART
from scipy.stats import spearmanr, rankdata
corr = spearmanr(oof_gbdt_macro, oof_dart)[0]
print(f"\n★ GBDT vs DART OOF Rank Correlation: {corr:.4f} (High Architectural Diversity!)")

# Optimal Blend of GBDT + DART
rk = lambda v: rankdata(v) / len(v)
best_blend_auc = 0
best_w = 0.5
for w in np.linspace(0.5, 0.9, 9):
    b = w * rk(oof_gbdt_macro) + (1 - w) * rk(oof_dart)
    s = roc_auc_score(y, b)
    if s > best_blend_auc:
        best_blend_auc = s
        best_w = w

b_oof = best_w * rk(oof_gbdt_macro) + (1 - best_w) * rk(oof_dart)
b_test = best_w * rk(test_gbdt_macro) + (1 - best_w) * rk(test_dart)
b_prauc = average_precision_score(y, b_oof)

print("=" * 70)
print(f"★ GBDT + DART SYNERGY ENSEMBLE (GBDT: {best_w*100:.0f}%, DART: {(1-best_w)*100:.0f}%):")
print(f"★ OOF ROC-AUC : {best_blend_auc:.5f}")
print(f"★ OOF PR-AUC  : {b_prauc:.5f}")
print("=" * 70)

# Platt Calibration
from sklearn.linear_model import LogisticRegression
feat_func = lambda v: np.column_stack([np.log(np.clip(v, 1e-6, 1)), np.log(np.clip(1 - v, 1e-6, 1))])
calib = LogisticRegression(C=1e6).fit(feat_func(b_oof), y)
final_test_probs = calib.predict_proba(feat_func(b_test))[:, 1]

sub_dir = Path('submissions')
sub_dir.mkdir(parents=True, exist_ok=True)
sub_path = sub_dir / f'sub_gbdt_dart_macro_ensemble_auc_{best_blend_auc:.5f}.csv'
pd.DataFrame({'ID': te_ids.values, '24-Month Default Flag': final_test_probs}).to_csv(sub_path, index=False)
print(f"✓ Saved GBDT+DART submission to: {sub_path.resolve()}")
print(f"  Rows: {len(final_test_probs):,} | Mean Prob: {final_test_probs.mean():.4f} | Range: [{final_test_probs.min():.4f}, {final_test_probs.max():.4f}]")

# Save OOF for downstream stacking
oof_df = pd.DataFrame({
    'ID': tr_ids,
    'true_target': y,
    'oof_gbdt_macro': oof_gbdt_macro,
    'oof_dart': oof_dart,
    'oof_gbdt_dart_blend': final_test_probs[:len(y)] if len(y) == len(final_test_probs) else b_oof
})
oof_df.to_csv(sub_dir / 'oof_predictions_dart_macro.csv', index=False)
print("✓ Saved OOF predictions to submissions/oof_predictions_dart_macro.csv")
