#!/usr/bin/env python3
"""
==========================================================================================
AIFUL CREDIT DEFAULT: OPTUNA HYPERPARAMETER TUNING FOR UNIFIED RELATIONAL MODEL
Executed on Remote 28-vCPU Cluster (user@172.18.41.30) using .venv
==========================================================================================
1. Builds the 69-feature Unified Relational + Financial + Calendar dataset.
2. Runs 40 Optuna Trials (Multivariate TPE Sampler) on 5-Fold Stratified CV to find
   the optimal LightGBM hyperparameters for the Relational Feature Suite.
3. Automatically trains a 10-Fold 5-Seed (50 models) Championship Model using the
   discovered optimal hyperparameters on all 28 vCPUs.
4. Generates calibrated predictions aligned to the 8.27% empirical base rate.
==========================================================================================
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb
import optuna
import warnings
warnings.filterwarnings('ignore')

optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets") if os.path.exists(os.path.join(BASE_DIR, "datasets")) else os.path.join(BASE_DIR, "data")
SUBS_DIR = os.path.join(BASE_DIR, "submissions")
RUNS_DIR = os.path.join(BASE_DIR, "runs")

os.makedirs(SUBS_DIR, exist_ok=True)
os.makedirs(RUNS_DIR, exist_ok=True)

TARGET = "24-Month Default Flag"
N_JOBS = min(24, os.cpu_count() or 16)
N_TRIALS = 35

print("=" * 95)
print("AIFUL CREDIT DEFAULT: OPTUNA HYPERPARAMETER TUNING FOR RELATIONAL MODEL")
print(f"CPUs: {N_JOBS} | Trials: {N_TRIALS} | Sampler: Multivariate TPE")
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
print(f"  ✓ Train: {N_TRAIN:,} rows | Test: {N_TEST:,} rows | Base Rate: {y.mean()*100:.2f}%")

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
# Step 3: Feature Engineering (69 Unified Features)
# ---------------------------------------------------------
print("\n[Step 3/5] Generating 69 Unified Relational + Financial Features...")

def engineer_features(df):
    f = pd.DataFrame(index=df.index)
    f['ID'] = df['ID']

    bal_cols = [f'Balance {m} Month{"s" if m > 1 else ""} Ago' for m in [6, 5, 4, 3, 2, 1]]
    b6, b5, b4, b3, b2, b1 = [df[c].values.astype(float) for c in bal_cols]
    
    ba1 = df['Additional Borrowing Amount (Past 1 Month)'].values.astype(float)
    ba2 = df['Additional Borrowing Amount (Past 2 Months)'].values.astype(float) - ba1
    ba3 = df['Additional Borrowing Amount (Past 3 Months)'].values.astype(float) - df['Additional Borrowing Amount (Past 2 Months)'].values.astype(float)
    ba4 = df['Additional Borrowing Amount (Past 4 Months)'].values.astype(float) - df['Additional Borrowing Amount (Past 3 Months)'].values.astype(float)
    ba5 = df['Additional Borrowing Amount (Past 5 Months)'].values.astype(float) - df['Additional Borrowing Amount (Past 4 Months)'].values.astype(float)
    ba6 = df['Additional Borrowing Amount (Past 6 Months)'].values.astype(float) - df['Additional Borrowing Amount (Past 5 Months)'].values.astype(float)

    ra1 = df['Repayment Amount (Past 1 Month)'].values.astype(float)
    ra2 = df['Repayment Amount (Past 2 Months)'].values.astype(float) - ra1
    ra3 = df['Repayment Amount (Past 3 Months)'].values.astype(float) - df['Repayment Amount (Past 2 Months)'].values.astype(float)
    ra4 = df['Repayment Amount (Past 4 Months)'].values.astype(float) - df['Repayment Amount (Past 3 Months)'].values.astype(float)
    ra5 = df['Repayment Amount (Past 5 Months)'].values.astype(float) - df['Repayment Amount (Past 4 Months)'].values.astype(float)
    ra6 = df['Repayment Amount (Past 6 Months)'].values.astype(float) - df['Repayment Amount (Past 5 Months)'].values.astype(float)

    rc1 = df['Repayment Count (Past 1 Month)'].values.astype(float)
    bc1 = df['Additional Borrowing Count (Past 1 Month)'].values.astype(float)

    # Relational Streaks
    f01 = (b1 == b2)
    f12 = (b2 == b3)
    f23 = (b3 == b4)
    f34 = (b4 == b5)
    f_streak = np.zeros(len(df), dtype=int)
    f_streak[f01] = 1
    f_streak[f01 & f12] = 2
    f_streak[f01 & f12 & f23] = 3
    f_streak[f01 & f12 & f23 & f34] = 4
    f['flat_balance_streak'] = f_streak
    f['is_flat_balance_m1'] = f01.astype(int)
    f['flat_streak_gt_1'] = (f_streak >= 2).astype(int)

    # Statutory Minimum Payment Adherence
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
    f['generous_paydown'] = (ra1 >= min_pay_m1 * 2.0).astype(int)

    # Delinquency Taxonomy
    delinq = np.zeros(len(df), dtype=int)
    zero_rep = (rc1 == 0)
    has_b = (b1 > 0)
    delinq[has_b & zero_rep & ~f01] = 1
    delinq[has_b & ~zero_rep & f01] = 2
    delinq[has_b & zero_rep & f01] = 3
    f['delinq_state_code'] = delinq
    f['inter_repay_zero_x_bal_flat'] = (zero_rep & f01 & has_b).astype(int)

    # Borrowing Freeze / Surge
    avg_hist_borrow = (df['Additional Borrowing Amount (Past 6 Months)'].values.astype(float) - ba1) / 5.0
    was_active = (avg_hist_borrow > 10000)
    f['borrowing_frozen_m1'] = (was_active & (ba1 == 0)).astype(int)
    f['frozen_and_flat'] = (was_active & (ba1 == 0) & f01).astype(int)
    f['borrowing_surge_m1'] = (was_active & (ba1 > 2.5 * avg_hist_borrow)).astype(int)

    # Soryo Kisei Cap
    tot_income = df['Total Annual Income'].values.astype(float)
    soryo_debt = df['Outstanding Loan Balance'].values.astype(float) + df['Declared Borrowing Amount'].values.astype(float)
    f['soryo_total_debt'] = soryo_debt
    f['soryo_debt_to_income'] = soryo_debt / (tot_income + 1.0)
    f['soryo_violation'] = (f['soryo_debt_to_income'] > 0.3333).astype(int)

    # Trajectory Slopes
    ra_matrix = np.column_stack([ra6, ra5, ra4, ra3, ra2, ra1])
    weights = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
    f['repay_slope'] = np.dot(ra_matrix, weights) / 100000.0
    f['repay_acceleration'] = (ra1 - 2*ra2 + ra3) / 10000.0

    med_hist_ra = np.median(ra_matrix[:, :-1], axis=1)
    f['cur_ra_to_med_hist'] = ra1 / (med_hist_ra + 1.0)
    mad_ra = np.median(np.abs(ra_matrix[:, :-1] - med_hist_ra[:, None]), axis=1) + 1.0
    f['z_robust'] = np.clip((ra1 - med_hist_ra) / mad_ra, -10.0, 10.0)

    # Career Dynamics
    age_m = df['Age (in months)'].values.astype(float)
    work_m = df['Work Experience (months)'].values.astype(float).clip(min=0)
    f['career_start_age'] = (age_m - work_m) / 12.0

    if 'Insurance Type' in df.columns and 'app_Insurance Type' in df.columns:
        f['double_career_shock'] = ((df['Insurance Type'] == 1) & (df['app_Insurance Type'] == 3)).astype(int)
        f['trans_insurance'] = df['Insurance Type'].astype(str) + "_" + df['app_Insurance Type'].astype(str)
    else:
        f['double_career_shock'] = 0
        f['trans_insurance'] = "0_0"

    if 'Company Size Category' in df.columns and 'app_Company Size Category' in df.columns:
        f['trans_comp_size'] = df['Company Size Category'].astype(str) + "_" + df['app_Company Size Category'].astype(str)
    else:
        f['trans_comp_size'] = "0_0"

    # Calendar Origination Decoding
    orig_doy = (df['ID'].values // 10000) - 21184
    f['orig_doy'] = orig_doy
    f['orig_dom'] = orig_doy % 30 + 1
    f['orig_dow'] = orig_doy % 7
    f['orig_month'] = np.clip(orig_doy // 30, 0, 11)
    f['dom_x_bal_diff'] = f['orig_dom'] * (b1 - b2)

    # Ratios
    f['dti'] = df['Outstanding Loan Balance'] / (tot_income + 1.0)
    f['rent_to_income'] = df['Rent Burden'] / (tot_income / 12.0 + 1.0)
    f['limit_utilization'] = df['Outstanding Loan Balance'] / (df['Desired Credit Limit'] + 1.0)
    f['limit_headroom_depletion'] = (df['Desired Credit Limit'] - df['Outstanding Loan Balance']) / (df['Desired Credit Limit'] + 1.0)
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

cat_cols = [
    'Application Channel', 'Gender', 'Marital Status', 'Occupation Category',
    'Industry Category', 'Employment Type Category', 'Insurance Type',
    'Company Size Category', 'Business Entity Type', 'Residence Type',
    'Residence Ownership Status', 'Auto-Debit Flag', 'Income Proof Submitted',
    'trans_insurance', 'trans_comp_size'
]

for col in cat_cols:
    if col in full_feats.columns:
        full_feats[col] = full_feats[col].astype('category')

X_train = full_feats.iloc[:N_TRAIN].drop(columns=['ID']).reset_index(drop=True)
X_test = full_feats.iloc[N_TRAIN:].drop(columns=['ID']).reset_index(drop=True)

feature_names = list(X_train.columns)
print(f"  ✓ Total Unified Features: {len(feature_names)} features")

# ---------------------------------------------------------
# Step 4: Optuna Study on 5-Fold Stratified CV
# ---------------------------------------------------------
print(f"\n[Step 4/5] Launching Optuna Study ({N_TRIALS} Trials)...")

skf_tune = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tune_splits = list(skf_tune.split(X_train, y))

def objective(trial):
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': trial.suggest_int('num_leaves', 31, 80),
        'max_depth': trial.suggest_int('max_depth', 5, 9),
        'learning_rate': trial.suggest_float('learning_rate', 0.018, 0.045, log=True),
        'min_child_samples': trial.suggest_int('min_child_samples', 25, 90),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.45, 0.85, step=0.05),
        'subsample': trial.suggest_float('subsample', 0.70, 0.95, step=0.05),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.05, 8.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.5, 20.0, log=True),
        'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 0.5),
        'n_estimators': 800,
        'n_jobs': N_JOBS,
        'verbose': -1
    }

    fold_aucs = []
    for trn_idx, val_idx in tune_splits:
        X_tr, y_tr = X_train.iloc[trn_idx], y[trn_idx]
        X_va, y_va = X_train.iloc[val_idx], y[val_idx]

        model = lgb.LGBMClassifier(**params, random_state=42)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)]
        )
        val_p = model.predict_proba(X_va)[:, 1]
        fold_aucs.append(roc_auc_score(y_va, val_p))

    return np.mean(fold_aucs)

study = optuna.create_study(
    direction='maximize',
    sampler=optuna.samplers.TPESampler(multivariate=True, seed=42)
)

t0_opt = time.time()
study.optimize(objective, n_trials=N_TRIALS, timeout=900)
opt_time = time.time() - t0_opt

best_p = study.best_params
best_score = study.best_value
print(f"\n★ OPTUNA OPTIMIZATION COMPLETE in {opt_time:.1f}s!")
print(f"★ Best 5-Fold CV ROC-AUC: {best_score:.5f}")
print("★ Optimal Hyperparameters:")
for k, v in best_p.items():
    print(f"    {k}: {v}")

with open(os.path.join(BASE_DIR, "best_relational_optuna_params.json"), "w") as fp:
    json.dump(best_p, fp, indent=2)

# ---------------------------------------------------------
# Step 5: Full 10-Fold 5-Seed Championship Model
# ---------------------------------------------------------
print("\n[Step 5/5] Training 10-Fold 5-Seed Championship Model with Tuned Hyperparameters...")

final_params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'num_leaves': best_p['num_leaves'],
    'max_depth': best_p['max_depth'],
    'learning_rate': best_p['learning_rate'],
    'min_child_samples': best_p['min_child_samples'],
    'colsample_bytree': best_p['colsample_bytree'],
    'subsample': best_p['subsample'],
    'reg_alpha': best_p['reg_alpha'],
    'reg_lambda': best_p['reg_lambda'],
    'min_split_gain': best_p.get('min_split_gain', 0.0),
    'n_estimators': 1200,
    'n_jobs': N_JOBS,
    'verbose': -1
}

SEEDS = [42, 2026, 777, 100, 999]
N_SPLITS = 10

oof_preds_all = np.zeros(N_TRAIN, dtype=float)
test_preds_all = np.zeros(N_TEST, dtype=float)

for s_idx, seed in enumerate(SEEDS):
    t_s = time.time()
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    seed_oof = np.zeros(N_TRAIN, dtype=float)
    seed_test = np.zeros(N_TEST, dtype=float)

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_train, y)):
        X_tr, y_tr = X_train.iloc[trn_idx], y[trn_idx]
        X_va, y_va = X_train.iloc[val_idx], y[val_idx]

        model = lgb.LGBMClassifier(**final_params, random_state=seed + fold)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
        )
        val_p = model.predict_proba(X_va)[:, 1]
        seed_oof[val_idx] = val_p
        seed_test += model.predict_proba(X_test)[:, 1] / N_SPLITS

    s_auc = roc_auc_score(y, seed_oof)
    print(f"  ✓ Seed {seed} 10-Fold OOF ROC-AUC: {s_auc:.5f} | Time: {time.time()-t_s:.1f}s")
    oof_preds_all += seed_oof / len(SEEDS)
    test_preds_all += seed_test / len(SEEDS)

total_auc = roc_auc_score(y, oof_preds_all)
total_prauc = average_precision_score(y, oof_preds_all)

print("\n" + "=" * 95)
print(f"★ OPTUNA-TUNED 10F5S RELATIONAL CHAMPION OOF ROC-AUC: {total_auc:.5f} | PR-AUC: {total_prauc:.5f}")
print("=" * 95)

# Empirical Quantile Calibration
ranks_test = rankdata(test_preds_all) / N_TEST
ref_sorted = np.sort(oof_preds_all)
calibrated_test_preds = np.interp(ranks_test, np.linspace(0, 1, len(ref_sorted)), ref_sorted)
calibrated_test_preds = calibrated_test_preds * (y.mean() / calibrated_test_preds.mean())
calibrated_test_preds = np.clip(calibrated_test_preds, 0.005, 0.95)

sub_df = pd.DataFrame({'ID': test_ids, TARGET: calibrated_test_preds})
oof_df = pd.DataFrame({'ID': train_ids, 'true_target': y, 'oof_pred': oof_preds_all})

out_sub = os.path.join(SUBS_DIR, f"sub_relational_optuna_tuned_10f5s_auc_{total_auc:.5f}.csv")
out_oof = os.path.join(RUNS_DIR, f"oof_relational_optuna_tuned_10f5s_auc_{total_auc:.5f}.csv")

sub_df.to_csv(out_sub, index=False)
oof_df.to_csv(out_oof, index=False)

print(f"✓ Saved Tuned Submission: {out_sub}")
print(f"✓ Saved Tuned OOF: {out_oof}")
print(f"★ PIPELINE FINISHED IN {(time.time()-t_start)/60:.2f} MINUTES ON {N_JOBS}-CORE CLUSTER!")
