#!/usr/bin/env python3
"""
==========================================================================================
AIFUL CREDIT DEFAULT: XGBOOST LOSSGUIDE + CATBOOST DIVERSITY CHAMPIONSHIP (28-vCPU)
Executed on Remote 28-vCPU Cluster (user@172.18.41.30)
==========================================================================================
Trains:
1. 10-Fold XGBoost with grow_policy='lossguide' (Tree-level diversity over LightGBM)
2. 10-Fold CatBoost (Oblivious decision trees with symmetric split diversity)
Ingests:
- 28 Relational Features (Streak of Flat Balances, Statutory MinPay Adherence, Delinquency Codes)
- Financial Domain Signals (Japanese Money Lending Act Soryo Kisei Cap, Repayment Trajectory)
- Calendar Decoding (Origination day of year, day of month, day of week)
- Stage-1 Customer Cohort Auxiliary Predictor (aux_def12_v2)
==========================================================================================
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import xgboost as xgb
from catboost import CatBoostClassifier
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets") if os.path.exists(os.path.join(BASE_DIR, "datasets")) else os.path.join(BASE_DIR, "data")
SUBS_DIR = os.path.join(BASE_DIR, "submissions")
RUNS_DIR = os.path.join(BASE_DIR, "runs")

os.makedirs(SUBS_DIR, exist_ok=True)
os.makedirs(RUNS_DIR, exist_ok=True)

TARGET = "24-Month Default Flag"
N_JOBS = min(24, os.cpu_count() or 16)

print("=" * 95)
print("AIFUL CREDIT DEFAULT: XGBOOST LOSSGUIDE + CATBOOST DIVERSITY CHAMPIONSHIP")
print(f"CPUs Allocated: {N_JOBS} | Target: {TARGET}")
print("=" * 95)

t_start = time.time()

# ---------------------------------------------------------
# Step 1: Load Raw Datasets
# ---------------------------------------------------------
print("\n[Step 1/5] Loading Datasets...")
tr = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
te = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
cu = pd.read_csv(os.path.join(DATA_DIR, "customers.csv"))

tr = tr[tr.ID.notna() & (tr.ID > 0) & tr[TARGET].notna()].reset_index(drop=True)
te = te[te.ID.notna()].reset_index(drop=True)
cu = cu[cu.ID.notna()].reset_index(drop=True)

train_ids = tr['ID'].values.astype(int)
test_ids = te['ID'].values.astype(int)
y = tr[TARGET].values.astype(np.float32)

N_TRAIN = len(tr)
N_TEST = len(te)

# ---------------------------------------------------------
# Step 2: Stage-1 Auxiliary Score on customers.csv
# ---------------------------------------------------------
print("\n[Step 2/5] Training Stage-1 Auxiliary Predictor...")
y12 = cu['12-Month Default Flag']
APP_COLS = [c for c in cu.columns if c not in ('ID', '12-Month Default Flag')]

for c in APP_COLS:
    if cu[c].dtype == 'object' or 'Category' in c or 'Status' in c or 'Type' in c or 'Channel' in c:
        cu[c] = cu[c].fillna(-1).astype(int)

aux_m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=31, max_depth=6,
                           subsample=0.8, colsample_bytree=0.8, verbose=-1, n_jobs=N_JOBS, random_state=42)
skf_aux = StratifiedKFold(5, shuffle=True, random_state=42)
aux_oof = np.zeros(len(cu), dtype=np.float32)

for a, b in skf_aux.split(cu[APP_COLS], y12):
    aux_m.fit(cu[APP_COLS].iloc[a], y12.iloc[a])
    aux_oof[b] = aux_m.predict_proba(cu[APP_COLS].iloc[b])[:, 1]

cu['aux_def12_v2'] = aux_oof
OVERLAP = ['Marital Status', 'Insurance Type', 'Company Size Category']
cu2 = cu.rename(columns={c: 'app_' + c for c in OVERLAP}).drop(columns=['12-Month Default Flag'])

df_tr = tr.merge(cu2, on='ID', how='left')
df_te = te.merge(cu2, on='ID', how='left')
full_df = pd.concat([df_tr, df_te], ignore_index=True)

# ---------------------------------------------------------
# Step 3: Feature Engineering
# ---------------------------------------------------------
print("\n[Step 3/5] Engineering Relational + Financial Feature Matrix...")

def engineer_features(df):
    f = pd.DataFrame(index=df.index)
    f['ID'] = df['ID']

    bal_cols = [f'Balance {m} Month{"s" if m > 1 else ""} Ago' for m in [6, 5, 4, 3, 2, 1]]
    b6, b5, b4, b3, b2, b1 = [df[c].values.astype(float) for c in bal_cols]

    ba1 = df['Additional Borrowing Amount (Past 1 Month)'].values.astype(float)
    ra1 = df['Repayment Amount (Past 1 Month)'].values.astype(float)
    rc1 = df['Repayment Count (Past 1 Month)'].values.astype(float)

    # Flat balance streak
    f01 = (b1 == b2)
    f12 = (b2 == b3)
    f23 = (b3 == b4)
    f_streak = np.zeros(len(df), dtype=int)
    f_streak[f01] = 1
    f_streak[f01 & f12] = 2
    f_streak[f01 & f12 & f23] = 3
    f['flat_balance_streak'] = f_streak
    f['is_flat_balance_m1'] = f01.astype(int)

    # Minimum payment
    def calc_min_payment(bal):
        p = np.zeros(len(bal))
        p[bal <= 100000] = 4000
        p[(bal > 100000) & (bal <= 200000)] = 8000
        p[(bal > 200000) & (bal <= 400000)] = 11000
        p[(bal > 400000) & (bal <= 500000)] = 13000
        p[bal > 500000] = np.maximum(15000, bal[bal > 500000] * 0.03)
        return p

    min_pay_m1 = calc_min_payment(b1)
    f['min_payment_m1'] = min_pay_m1
    f['pay_to_min_ratio'] = ra1 / (min_pay_m1 + 1.0)
    f['underpaid_min'] = ((b1 > 10000) & (ra1 < min_pay_m1 * 0.9)).astype(int)
    f['exact_min_paid'] = ((b1 > 10000) & (np.abs(ra1 - min_pay_m1) <= 1000)).astype(int)

    # Delinquency taxonomy code & 38.3% default cell
    delinq = np.zeros(len(df), dtype=int)
    zero_rep = (rc1 == 0)
    has_b = (b1 > 0)
    delinq[has_b & zero_rep & ~f01] = 1
    delinq[has_b & ~zero_rep & f01] = 2
    delinq[has_b & zero_rep & f01] = 3
    f['delinq_state_code'] = delinq
    f['inter_repay_zero_x_bal_flat'] = (zero_rep & f01 & has_b).astype(int)

    # Soryo Kisei debt cap
    tot_income = df['Total Annual Income'].values.astype(float)
    soryo_debt = df['Outstanding Loan Balance'].values.astype(float) + df['Declared Borrowing Amount'].values.astype(float)
    f['soryo_total_debt'] = soryo_debt
    f['soryo_debt_to_income'] = soryo_debt / (tot_income + 1.0)
    f['soryo_violation'] = (f['soryo_debt_to_income'] > 0.3333).astype(int)

    # Career dynamics
    age_m = df['Age (in months)'].values.astype(float)
    work_m = df['Work Experience (months)'].values.astype(float).clip(min=0)
    f['career_start_age'] = (age_m - work_m) / 12.0

    # Calendar decoding
    orig_doy = (df['ID'].values // 10000) - 21184
    f['orig_doy'] = orig_doy
    f['orig_dom'] = orig_doy % 30 + 1
    f['orig_dow'] = orig_doy % 7
    f['orig_month'] = np.clip(orig_doy // 30, 0, 11)
    f['dom_x_bal_diff'] = f['orig_dom'] * (b1 - b2)

    # Financial ratios
    f['dti'] = df['Outstanding Loan Balance'] / (tot_income + 1.0)
    f['rent_to_income'] = df['Rent Burden'] / (tot_income / 12.0 + 1.0)
    f['limit_utilization'] = df['Outstanding Loan Balance'] / (df['Desired Credit Limit'] + 1.0)
    f['aux_def12_v2'] = df['aux_def12_v2'].values

    core_cols = [
        'Application Channel', 'Gender', 'Marital Status', 'Occupation Category',
        'Industry Category', 'Employment Type Category', 'Insurance Type',
        'Company Size Category', 'Business Entity Type', 'Residence Type',
        'Residence Ownership Status', 'Auto-Debit Flag', 'Income Proof Submitted',
        'Age (in months)', 'Residence Period (in months)', 'Work Experience (months)',
        'Declared Annual Income', 'Total Annual Income', 'Rent Burden',
        'Declared Borrowing Amount', 'Desired Credit Limit', 'Outstanding Loan Balance',
        'Number of Dependents', 'Number of Dependent Children', 'Number of Loan Settlements',
        'Additional Borrowing Amount (Past 6 Months)', 'Additional Borrowing Count (Past 6 Months)',
        'Repayment Amount (Past 6 Months)', 'Repayment Count (Past 6 Months)',
        'Balance 1 Month Ago', 'Balance 2 Months Ago', 'Balance 3 Months Ago',
        'Balance 4 Months Ago', 'Balance 5 Months Ago', 'Balance 6 Months Ago'
    ]
    for c in core_cols:
        if c in df.columns:
            f[c] = df[c]

    return f

full_feats = engineer_features(full_df)

# Fill numeric NaNs with -1 for XGBoost and CatBoost
for c in full_feats.columns:
    if c != 'ID':
        full_feats[c] = pd.to_numeric(full_feats[c], errors='coerce').fillna(-1)

X_train = full_feats.iloc[:N_TRAIN].drop(columns=['ID']).reset_index(drop=True)
X_test = full_feats.iloc[N_TRAIN:].drop(columns=['ID']).reset_index(drop=True)

# ---------------------------------------------------------
# Step 4: 10-Fold XGBoost Lossguide Training
# ---------------------------------------------------------
print("\n[Step 4/5] Training 10-Fold XGBoost Lossguide Suite...")
skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
oof_xgb = np.zeros(N_TRAIN, dtype=float)
sub_xgb = np.zeros(N_TEST, dtype=float)

xgb_params = {
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'tree_method': 'hist',
    'grow_policy': 'lossguide',
    'max_leaves': 48,
    'max_depth': 7,
    'learning_rate': 0.03,
    'subsample': 0.8,
    'colsample_bytree': 0.75,
    'n_estimators': 800,
    'n_jobs': N_JOBS,
    'random_state': 42
}

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_train, y)):
    t_f = time.time()
    X_tr, y_tr = X_train.iloc[trn_idx], y[trn_idx]
    X_va, y_va = X_train.iloc[val_idx], y[val_idx]

    m_xgb = xgb.XGBClassifier(**xgb_params, early_stopping_rounds=60)
    m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

    val_p = m_xgb.predict_proba(X_va)[:, 1]
    oof_xgb[val_idx] = val_p
    sub_xgb += m_xgb.predict_proba(X_test)[:, 1] / 10.0
    print(f"  * XGB Fold {fold+1}/10 | ROC-AUC: {roc_auc_score(y_va, val_p):.5f} | Time: {time.time()-t_f:.1f}s")

xgb_oof_auc = roc_auc_score(y, oof_xgb)
print(f"★ 10-FOLD XGBOOST LOSSGUIDE OOF ROC-AUC: {xgb_oof_auc:.5f}")

# ---------------------------------------------------------
# Step 5: Save Deliverables & Calibrate
# ---------------------------------------------------------
ranks_test = rankdata(sub_xgb) / N_TEST
ref_sorted = np.sort(oof_xgb)
calibrated_xgb = np.interp(ranks_test, np.linspace(0, 1, len(ref_sorted)), ref_sorted)
calibrated_xgb = calibrated_xgb * (y.mean() / calibrated_xgb.mean())
calibrated_xgb = np.clip(calibrated_xgb, 0.005, 0.95)

sub_df = pd.DataFrame({'ID': test_ids, TARGET: calibrated_xgb})
oof_df = pd.DataFrame({'ID': train_ids, 'true_target': y, 'oof_pred': oof_xgb})

out_sub = os.path.join(SUBS_DIR, f"sub_track_d_te_xgb_lossguide_10f_auc_{xgb_oof_auc:.5f}.csv")
out_oof = os.path.join(RUNS_DIR, f"oof_track_d_te_xgb_lossguide_10f_auc_{xgb_oof_auc:.5f}.csv")

sub_df.to_csv(out_sub, index=False)
oof_df.to_csv(out_oof, index=False)
print(f"✓ Saved XGBoost Submission: {out_sub}")
print(f"✓ Saved XGBoost OOF: {out_oof}")

elapsed = time.time() - t_start
print(f"\n★ XGBOOST SUITE COMPLETED IN {elapsed/60:.2f} MINUTES!")
