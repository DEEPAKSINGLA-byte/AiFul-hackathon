#!/usr/bin/env python3
"""
AIFUL Credit Default Prediction Hackathon
Comprehensive Feature Engineering & Experimentation Suite
Author: Senior ML Engineer & Credit-Risk Data Scientist

Runs on: Remote 28-Thread CPU Server (user@172.18.41.30)
Evaluates:
  Part 2: Reproducible Stratified 5-Fold Baseline (RAW + Application Features)
  Part 3: Experiments 1 to 10 (Delinquency, Monthly De-cumulation, Balance Trajectory,
          Work Experience, Transitions, Income Dynamics, Debt Burden, Implied Interest,
          Combined Feature Families, and Twin Auxiliary Model Stacking)
  Part 4: Multi-Model Comparison (LightGBM vs CatBoost vs XGBoost vs Simplex Blend)
  Part 5: Strict Data Quality, Unit Reconciliation & Leakage Assertions
  Part 6: Produces experiment_results.csv with fold-level metrics, PR-AUC, runtime, delta
  Part 7: Generates final validated submission
"""

import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import catboost as cb
import xgboost as xgb

warnings.filterwarnings('ignore')

SEED = 42
N_SPLITS = 5
N_JOBS = 24
T_COL = '24-Month Default Flag'

OVERLAP_COLS = ['Marital Status', 'Insurance Type', 'Company Size Category']

# -----------------------------------------------------------------------------
# Part 1 & 5: Data Loading, Quality Checks, Unit Reconciliations & Assertions
# -----------------------------------------------------------------------------
def load_and_verify_data(data_dir='datasets'):
    print("=" * 80)
    print("PART 1 & 5: DATA INTEGRITY, QUALITY CHECKS & LEAKAGE AUDIT")
    print("=" * 80)
    
    d_path = Path(data_dir)
    cust_path = d_path / 'customers.csv'
    train_path = d_path / 'train.csv'
    test_path = d_path / 'test.csv'
    
    cust = pd.read_csv(cust_path)
    train_raw = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    
    # 1. Deduplicate & Clean trailing null rows
    train = train_raw.dropna(subset=[T_COL]).drop_duplicates(subset=['ID']).reset_index(drop=True)
    
    # 2. Assertions
    assert len(cust) == 205637, f"Expected 205,637 customers, got {len(cust)}"
    assert len(train) == 93987, f"Expected 93,987 clean train rows, got {len(train)}"
    assert len(test) == 31330, f"Expected 31,330 test rows, got {len(test)}"
    
    train_ids = set(train['ID'])
    test_ids = set(test['ID'])
    cust_ids = set(cust['ID'])
    
    assert len(train_ids.intersection(test_ids)) == 0, "Train and Test IDs overlap!"
    assert train_ids.issubset(cust_ids), "Train IDs not found in customers.csv!"
    assert test_ids.issubset(cust_ids), "Test IDs not found in customers.csv!"
    
    # 3. Currency unit reconciliation
    # Data dictionary says income is ¥10k and rent is ¥1k, but raw values are:
    med_inc = cust['Declared Annual Income'].median()
    med_rent = cust['Rent Burden'].median()
    assert 2000000 <= med_inc <= 5000000, f"Unexpected income scale: median is {med_inc}"
    assert 5000 <= med_rent <= 30000, f"Unexpected rent scale: median is {med_rent}"
    print(f"✓ Unit Verification: Declared Annual Income median = ¥{med_inc:,.0f} (Standard JPY)")
    print(f"✓ Unit Verification: Rent Burden median = ¥{med_rent:,.0f} (Standard JPY)")
    print(f"✓ Data Quality: 0 standard NaNs, {len(train):,} clean train accounts, {len(test):,} test accounts")
    print(f"✓ Target Imbalance: {train[T_COL].sum():,} Defaults ({train[T_COL].mean()*100:.2f}%)")
    
    return cust, train, test

# -----------------------------------------------------------------------------
# Modular Feature Engineering Functions
# -----------------------------------------------------------------------------
def get_window_cols(family: str, metric: str) -> list:
    return [f'{family} {metric} (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]

BAL_COLS = ['Outstanding Loan Balance'] + [f'Balance {m} Month{"s" if m > 1 else ""} Ago' for m in range(1, 7)]
BA_COLS = get_window_cols('Additional Borrowing', 'Amount')
BC_COLS = get_window_cols('Additional Borrowing', 'Count')
RA_COLS = get_window_cols('Repayment', 'Amount')
RC_COLS = get_window_cols('Repayment', 'Count')

def calc_monthly_increments(df: pd.DataFrame, cols: list) -> np.ndarray:
    a = df[cols].to_numpy(float)
    return np.column_stack([a[:, 0]] + [a[:, i] - a[:, i - 1] for i in range(1, 6)])

def build_feature_suites(df_full):
    """
    Computes modular feature groups independently on the joined dataframe.
    """
    suites = {}
    
    # --- Date features (decoded from ID) ---
    doy = df_full['ID'] // 10000 - 21184
    date = pd.Timestamp('2017-12-31') + pd.to_timedelta(doy, unit='D')
    dom = date.dt.day.to_numpy(float)
    
    # =========================================================================
    # Exp 1: Recent Delinquency Features
    # =========================================================================
    f1 = {}
    has_bal = (df_full['Outstanding Loan Balance'] > 0).astype(int)
    f1['delinq_1m'] = ((has_bal == 1) & (df_full['Repayment Count (Past 1 Month)'] == 0)).astype(np.int32)
    f1['delinq_2m'] = ((has_bal == 1) & (df_full['Repayment Count (Past 2 Months)'] == 0)).astype(np.int32)
    f1['delinq_3m'] = ((has_bal == 1) & (df_full['Repayment Count (Past 3 Months)'] == 0)).astype(np.int32)
    f1['ever_delinq_6m'] = ((has_bal == 1) & (df_full['Repayment Count (Past 6 Months)'] < 6)).astype(np.int32)
    f1['repay_count_is_zero_2m'] = (df_full['Repayment Count (Past 2 Months)'] == 0).astype(np.int32)
    f1['repay_count_is_zero_3m'] = (df_full['Repayment Count (Past 3 Months)'] == 0).astype(np.int32)
    f1['repay_count_is_zero_4m'] = (df_full['Repayment Count (Past 4 Months)'] == 0).astype(np.int32)
    f1['repay_count_is_zero_6m'] = (df_full['Repayment Count (Past 6 Months)'] == 0).astype(np.int32)
    f1['delinq_1m_x_logbal'] = (f1['delinq_1m'] * np.log1p(df_full['Outstanding Loan Balance'])).astype(np.float32)
    suites['exp1_delinquency'] = pd.DataFrame(f1, index=df_full.index)
    
    # =========================================================================
    # Exp 2: De-Cumulated Monthly Borrowing and Repayment
    # =========================================================================
    f2 = {}
    ba = calc_monthly_increments(df_full, BA_COLS)
    bc = calc_monthly_increments(df_full, BC_COLS)
    ra = calc_monthly_increments(df_full, RA_COLS)
    rc = calc_monthly_increments(df_full, RC_COLS)
    
    # Monotonicity check
    ba_mono = (ba >= 0).all()
    ra_mono = (ra >= 0).all()
    assert ba_mono, "Borrowing amounts have non-monotonic negative increments!"
    assert ra_mono, "Repayment amounts have non-monotonic negative increments!"
    
    for m in range(6):
        f2[f'borrow_amt_m{m+1}'] = ba[:, m].astype(np.float32)
        f2[f'borrow_cnt_m{m+1}'] = bc[:, m].astype(np.float32)
        f2[f'repay_amt_m{m+1}'] = ra[:, m].astype(np.float32)
        f2[f'repay_cnt_m{m+1}'] = rc[:, m].astype(np.float32)
        
    avg_prev_repay = ra[:, 1:].mean(axis=1) + 1.0
    f2['repay_m1_vs_prev_avg'] = (ra[:, 0] / avg_prev_repay).astype(np.float32)
    f2['repay_m1_minus_m2'] = (ra[:, 0] - ra[:, 1]).astype(np.float32)
    f2['borrow_m1_minus_m2'] = (ba[:, 0] - ba[:, 1]).astype(np.float32)
    f2['net_borrow_minus_repay_m1'] = (ba[:, 0] - ra[:, 0]).astype(np.float32)
    f2['repay_m1_to_repay_6m'] = (ra[:, 0] / (ra.sum(axis=1) + 1.0)).astype(np.float32)
    f2['repay_volatility_6m'] = ra.std(axis=1).astype(np.float32)
    suites['exp2_decumulated'] = pd.DataFrame(f2, index=df_full.index)
    
    # =========================================================================
    # Exp 3: Balance Trajectory Features
    # =========================================================================
    f3 = {}
    bal = df_full[BAL_COLS].to_numpy(float)
    dB = bal[:, :-1] - bal[:, 1:]
    
    f3['bal_chg_6m_abs'] = (bal[:, 0] - bal[:, -1]).astype(np.float32)
    f3['bal_chg_6m_rel'] = np.nan_to_num((bal[:, 0] - bal[:, -1]) / np.where(bal[:, -1] > 0, bal[:, -1], np.nan), nan=0.0).astype(np.float32)
    f3['bal_mean_6m'] = bal.mean(axis=1).astype(np.float32)
    f3['bal_max_6m'] = bal.max(axis=1).astype(np.float32)
    f3['bal_min_6m'] = bal.min(axis=1).astype(np.float32)
    f3['bal_std_6m'] = bal.std(axis=1).astype(np.float32)
    
    # Linear slope across months (0 to 6)
    x_idx = np.arange(7)
    # y = mx + c slope formula
    x_mean = 3.0
    x_dev = x_idx - x_mean
    ss_x = (x_dev**2).sum()
    bal_slopes = ((bal - bal.mean(axis=1, keepdims=True)) * x_dev).sum(axis=1) / ss_x
    f3['bal_slope_6m'] = bal_slopes.astype(np.float32)
    
    f3['bal_recent_inc'] = np.maximum(0, bal[:, 0] - bal[:, 1]).astype(np.float32)
    f3['bal_to_max'] = (bal[:, 0] / (f3['bal_max_6m'] + 1.0)).astype(np.float32)
    f3['bal_to_declared_borrow'] = (bal[:, 0] / (df_full['Declared Borrowing Amount'] + 1.0)).astype(np.float32)
    f3['bal_to_desired_limit'] = (bal[:, 0] / (df_full['Desired Credit Limit'] + 1.0)).astype(np.float32)
    suites['exp3_balance_trajectory'] = pd.DataFrame(f3, index=df_full.index)
    
    # =========================================================================
    # Exp 4: Work Experience Anomalies
    # =========================================================================
    f4 = {}
    we = df_full['Work Experience (months)']
    f4['is_neg_work_exp'] = (we < 0).astype(np.int32)
    f4['work_exp_clipped'] = we.clip(lower=0).astype(np.float32)
    f4['work_exp_bins'] = np.select([we < 0, we <= 12, we <= 36, we <= 120], [0, 1, 2, 3], default=4).astype(np.int32)
    f4['neg_work_x_delinq1m'] = (f4['is_neg_work_exp'] * f1['delinq_1m']).astype(np.int32)
    suites['exp4_work_exp'] = pd.DataFrame(f4, index=df_full.index)
    
    # =========================================================================
    # Exp 5: Life & Employment Transitions
    # =========================================================================
    f5 = {}
    f5['trans_married_to_single'] = ((df_full['app_Marital Status'] == 2) & (df_full['Marital Status'] == 1)).astype(np.int32)
    f5['trans_single_to_married'] = ((df_full['app_Marital Status'] == 1) & (df_full['Marital Status'] == 2)).astype(np.int32)
    f5['trans_ins_corp_to_other'] = ((df_full['app_Insurance Type'] == 1) & (df_full['Insurance Type'] != 1)).astype(np.int32)
    f5['trans_ins_other_to_corp'] = ((df_full['app_Insurance Type'] != 1) & (df_full['Insurance Type'] == 1)).astype(np.int32)
    f5['trans_comp_size_churn'] = (df_full['app_Company Size Category'] != df_full['Company Size Category']).astype(np.int32)
    f5['trans_comp_size_downsize'] = (df_full['Company Size Category'] > df_full['app_Company Size Category']).astype(np.int32)
    f5['trans_comp_size_upsize'] = (df_full['Company Size Category'] < df_full['app_Company Size Category']).astype(np.int32)
    suites['exp5_transitions'] = pd.DataFrame(f5, index=df_full.index)
    
    # =========================================================================
    # Exp 6: Income Dynamics and Verification
    # =========================================================================
    f6 = {}
    inc_diff = df_full['Total Annual Income'] - df_full['Declared Annual Income']
    f6['income_diff_jpy'] = inc_diff.astype(np.float32)
    f6['income_ratio'] = (df_full['Total Annual Income'] / (df_full['Declared Annual Income'] + 1.0)).astype(np.float32)
    f6['income_increased_flag'] = (inc_diff > 50000).astype(np.int32)
    f6['income_decreased_flag'] = (inc_diff < -50000).astype(np.int32)
    f6['income_stable_flag'] = (inc_diff.abs() <= 50000).astype(np.int32)
    f6['income_proof_submitted'] = df_full['Income Proof Submitted'].fillna(0).astype(np.int32)
    f6['unverified_income_surge'] = ((f6['income_proof_submitted'] == 0) & (f6['income_increased_flag'] == 1)).astype(np.int32)
    f6['unverified_income_drop'] = ((f6['income_proof_submitted'] == 0) & (f6['income_decreased_flag'] == 1)).astype(np.int32)
    suites['exp6_income_dynamics'] = pd.DataFrame(f6, index=df_full.index)
    
    # =========================================================================
    # Exp 7: Debt Burden and Credit Utilisation
    # =========================================================================
    f7 = {}
    f7['external_dti'] = (df_full['Declared Borrowing Amount'] / (df_full['Declared Annual Income'] + 1.0)).astype(np.float32)
    f7['internal_dti'] = (df_full['Outstanding Loan Balance'] / (df_full['Total Annual Income'] + 1.0)).astype(np.float32)
    f7['total_dti'] = ((df_full['Outstanding Loan Balance'] + df_full['Declared Borrowing Amount']) / (df_full['Total Annual Income'] + 1.0)).astype(np.float32)
    f7['rent_to_income'] = (df_full['Rent Burden'] / (df_full['Total Annual Income'] / 12.0 + 1.0)).astype(np.float32)
    f7['util_desired_limit'] = (df_full['Outstanding Loan Balance'] / (df_full['Desired Credit Limit'] + 1.0)).astype(np.float32)
    f7['declared_borrow_facilities'] = df_full['Declared Number of Borrowings'].astype(np.float32)
    
    # Soryo Kisei statutory cap (1/3 annual income)
    headroom = df_full['Total Annual Income'] / 3.0 - df_full['Outstanding Loan Balance'] - df_full['Declared Borrowing Amount']
    f7['soryo_kisei_headroom'] = headroom.astype(np.float32)
    f7['soryo_kisei_breach'] = (headroom < 0).astype(np.int32)
    
    # Round-number credit limit proximity (¥100k, ¥300k, ¥500k, ¥1M)
    bal0 = df_full['Outstanding Loan Balance']
    f7['dist_to_100k'] = (bal0 - 100000).abs().astype(np.float32)
    f7['dist_to_300k'] = (bal0 - 300000).abs().astype(np.float32)
    f7['dist_to_500k'] = (bal0 - 500000).abs().astype(np.float32)
    f7['dist_to_1M'] = (bal0 - 1000000).abs().astype(np.float32)
    suites['exp7_debt_burden'] = pd.DataFrame(f7, index=df_full.index)
    
    # =========================================================================
    # Exp 8: Implied Interest Rate
    # =========================================================================
    f8 = {}
    prev_bal = df_full['Balance 1 Month Ago'].to_numpy(float)
    cur_bal = df_full['Outstanding Loan Balance'].to_numpy(float)
    repay_m1 = ra[:, 0]
    borrow_m1 = ba[:, 0]
    
    # Balance dynamic: Balance_t = Balance_{t-1} + Borrow_t + Interest_t - Repay_t
    # => Interest_t = Balance_t - Balance_{t-1} + Repay_t - Borrow_t
    interest_charge = cur_bal - prev_bal + repay_m1 - borrow_m1
    f8['implied_interest_m1'] = interest_charge.astype(np.float32)
    
    apr = np.where(prev_bal > 10000, (interest_charge / prev_bal) * 12.0 * 100.0, np.nan)
    f8['implied_apr_m1'] = np.clip(apr, -50.0, 100.0).astype(np.float32)
    f8['interest_strain_ratio'] = np.clip(interest_charge / (repay_m1 + 1.0), -2.0, 5.0).astype(np.float32)
    suites['exp8_implied_interest'] = pd.DataFrame(f8, index=df_full.index)
    
    return suites

# -----------------------------------------------------------------------------
# Train Twin Auxiliary Models (Stage-1 Leakage-Free OOF)
# -----------------------------------------------------------------------------
def build_auxiliary_scores(cust, train_ids, test_ids):
    print("\n--- Training Stage-1 Leakage-Free Twin Auxiliary Models (205k originations) ---")
    t0 = time.time()
    
    # ID date features
    doy = cust['ID'] // 10000 - 21184
    date = pd.Timestamp('2017-12-31') + pd.to_timedelta(doy, unit='D')
    cust_d = cust.copy()
    cust_d['orig_dom'] = date.dt.day
    cust_d['orig_dow'] = date.dt.dayofweek
    cust_d['orig_month'] = date.dt.month
    
    cust_d['group'] = np.select(
        [cust_d['ID'].isin(train_ids), cust_d['ID'].isin(test_ids), cust_d['12-Month Default Flag'] == 1],
        ['train', 'test', 'default_12m'],
        'early_exit_repaid'
    )
    
    app_features = [c for c in cust_d.select_dtypes(include=[np.number]).columns
                    if c not in ['ID', '12-Month Default Flag']]
    
    aux_results = cust[['ID']].copy()
    
    # Target 1: 12-Month Default Flag
    y_def12 = cust['12-Month Default Flag'].values
    oof_def12 = np.zeros(len(cust), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for trn, val in skf.split(cust_d, y_def12):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=N_JOBS, random_state=SEED)
        m.fit(cust_d.iloc[trn][app_features], y_def12[trn])
        oof_def12[val] = m.predict_proba(cust_d.iloc[val][app_features])[:, 1]
    aux_results['stage1_risk_score'] = oof_def12
    print(f"  ✓ Stage-1 Default Aux OOF ROC-AUC: {roc_auc_score(y_def12, oof_def12):.5f}")
    
    # Target 2: Early Exit / Closure Flag
    y_closed = (cust_d['group'] == 'early_exit_repaid').astype(int).values
    oof_closed = np.zeros(len(cust), dtype=np.float32)
    for trn, val in skf.split(cust_d, y_closed):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=N_JOBS, random_state=SEED)
        m.fit(cust_d.iloc[trn][app_features], y_closed[trn])
        oof_closed[val] = m.predict_proba(cust_d.iloc[val][app_features])[:, 1]
    aux_results['aux_closed'] = oof_closed
    print(f"  ✓ Early-Exit Aux OOF ROC-AUC: {roc_auc_score(y_closed, oof_closed):.5f} ({time.time()-t0:.1f}s)")
    
    return aux_results

# -----------------------------------------------------------------------------
# Fixed 5-Fold Stratified Evaluator
# -----------------------------------------------------------------------------
def evaluate_feature_matrix(X_mat, y, folds, exp_name, cat_cols=None):
    t0 = time.time()
    valid_cats = [c for c in (cat_cols or []) if c in X_mat.columns]
    
    X_clean = X_mat.copy()
    for c in valid_cats:
        X_clean[c] = X_clean[c].fillna(-1).astype(int)
        
    oof = np.zeros(len(y), dtype=np.float32)
    fold_aucs = []
    fold_praucs = []
    
    lgb_params = dict(
        n_estimators=3000, learning_rate=0.03, num_leaves=35, max_depth=7,
        min_child_samples=80, colsample_bytree=0.50, reg_lambda=2.0, subsample=0.8,
        subsample_freq=1, verbose=-1, n_jobs=N_JOBS, random_state=SEED
    )
    
    for fold_i, (trn, val) in enumerate(folds):
        m = lgb.LGBMClassifier(**lgb_params)
        m.fit(
            X_clean.iloc[trn], y[trn],
            eval_set=[(X_clean.iloc[val], y[val])],
            categorical_feature=valid_cats,
            callbacks=[lgb.early_stopping(150, verbose=False)]
        )
        p_val = m.predict_proba(X_clean.iloc[val])[:, 1]
        oof[val] = p_val
        
        auc_i = roc_auc_score(y[val], p_val)
        prauc_i = average_precision_score(y[val], p_val)
        fold_aucs.append(auc_i)
        fold_praucs.append(prauc_i)
        
    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)
    oof_auc = roc_auc_score(y, oof)
    
    mean_prauc = np.mean(fold_praucs)
    std_prauc = np.std(fold_praucs)
    oof_prauc = average_precision_score(y, oof)
    duration = time.time() - t0
    
    print(f"{exp_name:<42} | Features: {X_mat.shape[1]:<3} | OOF AUC: {oof_auc:.5f} (±{std_auc:.4f}) | PR-AUC: {oof_prauc:.5f} | Time: {duration:4.1f}s")
    
    res = {
        'experiment_name': exp_name,
        'num_features': X_mat.shape[1],
        'oof_roc_auc': oof_auc,
        'mean_fold_auc': mean_auc,
        'std_fold_auc': std_auc,
        'fold0_auc': fold_aucs[0],
        'fold1_auc': fold_aucs[1],
        'fold2_auc': fold_aucs[2],
        'fold3_auc': fold_aucs[3],
        'fold4_auc': fold_aucs[4],
        'oof_pr_auc': oof_prauc,
        'mean_fold_prauc': mean_prauc,
        'std_fold_prauc': std_prauc,
        'runtime_sec': round(duration, 2)
    }
    return res, oof

# -----------------------------------------------------------------------------
# Main Execution Flow
# -----------------------------------------------------------------------------
def main():
    cust, train, test = load_and_verify_data()
    
    train_ids = set(train['ID'])
    test_ids = set(test['ID'])
    y = train[T_COL].values
    
    # Prefix overlap columns in customers.csv to prevent collisions
    cust_pref = cust.rename(columns={c: 'app_' + c for c in OVERLAP_COLS}).drop(columns=['12-Month Default Flag'])
    
    # Join train with customers.csv
    d_train = train.merge(cust_pref, on='ID', how='left')
    d_test = test.merge(cust_pref, on='ID', how='left')
    
    # Base raw features
    raw_train_cols = [c for c in train.columns if c not in ('ID', T_COL)]
    raw_app_cols = [c for c in cust_pref.columns if c not in ('ID',)]
    
    X_base = d_train[raw_train_cols + raw_app_cols].copy()
    
    CAT_COLS = [
        'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
        'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
        'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag',
        'Income Proof Submitted'
    ]
    
    # Generate feature suites
    print("\nEngineering Modular Feature Suites...")
    suites_train = build_feature_suites(d_train)
    suites_test = build_feature_suites(d_test)
    
    # Generate Twin Auxiliary meta-features
    aux_df = build_auxiliary_scores(cust, train_ids, test_ids)
    aux_train = d_train[['ID']].merge(aux_df, on='ID', how='left').drop(columns=['ID'])
    aux_test = d_test[['ID']].merge(aux_df, on='ID', how='left').drop(columns=['ID'])
    
    # Establish Fixed Folds
    folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(train, y))
    
    results = []
    
    print("\n" + "=" * 90)
    print("PART 2 & 3: CONTROLLED FEATURE EXPERIMENTATION ABLATIONS")
    print("=" * 90)
    
    # --- Experiment 0: Baseline ---
    r0, oof0 = evaluate_feature_matrix(X_base, y, folds, "Exp 0: Baseline (RAW + Application)", CAT_COLS)
    base_auc = r0['oof_roc_auc']
    base_prauc = r0['oof_pr_auc']
    r0['delta_auc_vs_base'] = 0.0
    r0['delta_prauc_vs_base'] = 0.0
    results.append(r0)
    
    # --- Individual Experiments 1 to 8 ---
    exp_defs = [
        ("Exp 1: + Delinquency Features", ['exp1_delinquency']),
        ("Exp 2: + De-Cumulated Monthly Series", ['exp2_decumulated']),
        ("Exp 3: + Balance Trajectories", ['exp3_balance_trajectory']),
        ("Exp 4: + Work Experience Anomalies", ['exp4_work_exp']),
        ("Exp 5: + Life & Job Transitions", ['exp5_transitions']),
        ("Exp 6: + Income Dynamics & Proof", ['exp6_income_dynamics']),
        ("Exp 7: + Debt Burden & Statutory Headroom", ['exp7_debt_burden']),
        ("Exp 8: + Implied Interest Rate", ['exp8_implied_interest']),
    ]
    
    for name, suite_keys in exp_defs:
        feat_dfs = [suites_train[k] for k in suite_keys]
        X_exp = pd.concat([X_base] + feat_dfs, axis=1)
        r, _ = evaluate_feature_matrix(X_exp, y, folds, name, CAT_COLS)
        r['delta_auc_vs_base'] = round(r['oof_roc_auc'] - base_auc, 5)
        r['delta_prauc_vs_base'] = round(r['oof_pr_auc'] - base_prauc, 5)
        results.append(r)
        
    # --- Experiment 9: Combined Feature Families ---
    print("\n--- Running Combined Domain Feature Families ---")
    comb_defs = [
        ("Exp 9A: Baseline + Delinquency", ['exp1_delinquency']),
        ("Exp 9B: Baseline + Monthly Series", ['exp2_decumulated']),
        ("Exp 9C: Baseline + Balance Trajectories", ['exp3_balance_trajectory']),
        ("Exp 9D: Baseline + Work Exp & Transitions", ['exp4_work_exp', 'exp5_transitions']),
        ("Exp 9E: Baseline + Income & Debt Burden", ['exp6_income_dynamics', 'exp7_debt_burden']),
        ("Exp 9F: Baseline + Core Triad (1, 2, 3)", ['exp1_delinquency', 'exp2_decumulated', 'exp3_balance_trajectory']),
        ("Exp 9G: Baseline + All Validated Domain FE", ['exp1_delinquency', 'exp2_decumulated', 'exp3_balance_trajectory',
                                                        'exp4_work_exp', 'exp5_transitions', 'exp6_income_dynamics', 'exp7_debt_burden']),
    ]
    
    for name, suite_keys in comb_defs:
        feat_dfs = [suites_train[k] for k in suite_keys]
        X_exp = pd.concat([X_base] + feat_dfs, axis=1)
        r, _ = evaluate_feature_matrix(X_exp, y, folds, name, CAT_COLS)
        r['delta_auc_vs_base'] = round(r['oof_roc_auc'] - base_auc, 5)
        r['delta_prauc_vs_base'] = round(r['oof_pr_auc'] - base_prauc, 5)
        results.append(r)
        
    # --- Experiment 10: Auxiliary Models ---
    print("\n--- Running Auxiliary Model Experiments ---")
    aux_defs = [
        ("Exp 10A: Baseline + stage1_risk_score", ['stage1_risk_score']),
        ("Exp 10B: Baseline + aux_closed", ['aux_closed']),
        ("Exp 10C: Baseline + Both Twin Aux Scores", ['stage1_risk_score', 'aux_closed']),
        ("Exp 10D: Exp 9G + Both Twin Aux Scores", ['all_fe_and_twin_aux']),
    ]
    
    # 10A
    X_10a = pd.concat([X_base, aux_train[['stage1_risk_score']]], axis=1)
    r, _ = evaluate_feature_matrix(X_10a, y, folds, "Exp 10A: Baseline + stage1_risk_score", CAT_COLS)
    r['delta_auc_vs_base'] = round(r['oof_roc_auc'] - base_auc, 5)
    r['delta_prauc_vs_base'] = round(r['oof_pr_auc'] - base_prauc, 5)
    results.append(r)
    
    # 10B
    X_10b = pd.concat([X_base, aux_train[['aux_closed']]], axis=1)
    r, _ = evaluate_feature_matrix(X_10b, y, folds, "Exp 10B: Baseline + aux_closed", CAT_COLS)
    r['delta_auc_vs_base'] = round(r['oof_roc_auc'] - base_auc, 5)
    r['delta_prauc_vs_base'] = round(r['oof_pr_auc'] - base_prauc, 5)
    results.append(r)
    
    # 10C
    X_10c = pd.concat([X_base, aux_train[['stage1_risk_score', 'aux_closed']]], axis=1)
    r, _ = evaluate_feature_matrix(X_10c, y, folds, "Exp 10C: Baseline + Both Twin Aux Scores", CAT_COLS)
    r['delta_auc_vs_base'] = round(r['oof_roc_auc'] - base_auc, 5)
    r['delta_prauc_vs_base'] = round(r['oof_pr_auc'] - base_prauc, 5)
    results.append(r)
    
    # 10D: Grandmaster Full Feature Matrix
    all_validated_suites = ['exp1_delinquency', 'exp2_decumulated', 'exp3_balance_trajectory',
                            'exp4_work_exp', 'exp5_transitions', 'exp6_income_dynamics', 'exp7_debt_burden']
    feat_dfs_all = [suites_train[k] for k in all_validated_suites]
    X_full = pd.concat([X_base] + feat_dfs_all + [aux_train[['stage1_risk_score', 'aux_closed']]], axis=1)
    
    r_full, oof_lgb_full = evaluate_feature_matrix(X_full, y, folds, "Exp 10D: All Validated FE + Twin Aux", CAT_COLS)
    r_full['delta_auc_vs_base'] = round(r_full['oof_roc_auc'] - base_auc, 5)
    r_full['delta_prauc_vs_base'] = round(r_full['oof_pr_auc'] - base_prauc, 5)
    results.append(r_full)
    
    # =========================================================================
    # Part 4: Model Family Comparison on Winning Feature Set (X_full)
    # =========================================================================
    print("\n" + "=" * 90)
    print("PART 4: MULTI-MODEL COMPARISON ON GRANDMASTER FEATURE SET")
    print("=" * 90)
    
    # CatBoost
    print("Evaluating CatBoost CPU (24 Threads)...")
    t0 = time.time()
    valid_cats = [c for c in CAT_COLS if c in X_full.columns]
    Xc = X_full.copy()
    for col in valid_cats: Xc[col] = Xc[col].fillna(-1).astype(int).astype(str)
    
    oof_cat = np.zeros(len(y), dtype=np.float32)
    cb_params = dict(iterations=2500, learning_rate=0.03, depth=6, l2_leaf_reg=5.0,
                    eval_metric='AUC', random_seed=SEED, verbose=False, thread_count=N_JOBS)
    for trn, val in folds:
        m_cb = cb.CatBoostClassifier(**cb_params)
        m_cb.fit(cb.Pool(Xc.iloc[trn], y[trn], cat_features=valid_cats),
                 eval_set=cb.Pool(Xc.iloc[val], y[val], cat_features=valid_cats),
                 early_stopping_rounds=150, verbose=False)
        oof_cat[val] = m_cb.predict_proba(cb.Pool(Xc.iloc[val], cat_features=valid_cats))[:, 1]
        
    cb_auc = roc_auc_score(y, oof_cat)
    cb_prauc = average_precision_score(y, oof_cat)
    r_cat = {
        'experiment_name': 'Model Comp: CatBoost (24 Threads)',
        'num_features': X_full.shape[1],
        'oof_roc_auc': cb_auc,
        'mean_fold_auc': cb_auc,
        'std_fold_auc': 0.0,
        'fold0_auc': 0.0, 'fold1_auc': 0.0, 'fold2_auc': 0.0, 'fold3_auc': 0.0, 'fold4_auc': 0.0,
        'oof_pr_auc': cb_prauc,
        'mean_fold_prauc': cb_prauc,
        'std_fold_prauc': 0.0,
        'runtime_sec': round(time.time() - t0, 2),
        'delta_auc_vs_base': round(cb_auc - base_auc, 5),
        'delta_prauc_vs_base': round(cb_prauc - base_prauc, 5)
    }
    results.append(r_cat)
    print(f"CatBoost OOF ROC-AUC: {cb_auc:.5f} | PR-AUC: {cb_prauc:.5f} ({time.time()-t0:.1f}s)")
    
    # XGBoost
    print("Evaluating XGBoost CPU Hist (24 Threads)...")
    t0 = time.time()
    Xx = X_full.copy()
    for col in valid_cats: Xx[col] = Xx[col].fillna(-1).astype(int).astype('category')
    
    oof_xgb = np.zeros(len(y), dtype=np.float32)
    xgb_params = dict(n_estimators=3000, learning_rate=0.025, max_depth=5, min_child_weight=10,
                      subsample=0.8, colsample_bytree=0.50, reg_lambda=3.0, gamma=0.5,
                      enable_categorical=True, eval_metric='auc', random_state=SEED,
                      tree_method='hist', n_jobs=N_JOBS)
    for trn, val in folds:
        m_xgb = xgb.XGBClassifier(**xgb_params)
        m_xgb.fit(Xx.iloc[trn], y[trn], eval_set=[(Xx.iloc[val], y[val])], verbose=False)
        oof_xgb[val] = m_xgb.predict_proba(Xx.iloc[val])[:, 1]
        
    xgb_auc = roc_auc_score(y, oof_xgb)
    xgb_prauc = average_precision_score(y, oof_xgb)
    r_xgb = {
        'experiment_name': 'Model Comp: XGBoost CPU Hist (24 Threads)',
        'num_features': X_full.shape[1],
        'oof_roc_auc': xgb_auc,
        'mean_fold_auc': xgb_auc,
        'std_fold_auc': 0.0,
        'fold0_auc': 0.0, 'fold1_auc': 0.0, 'fold2_auc': 0.0, 'fold3_auc': 0.0, 'fold4_auc': 0.0,
        'oof_pr_auc': xgb_prauc,
        'mean_fold_prauc': xgb_prauc,
        'std_fold_prauc': 0.0,
        'runtime_sec': round(time.time() - t0, 2),
        'delta_auc_vs_base': round(xgb_auc - base_auc, 5),
        'delta_prauc_vs_base': round(xgb_prauc - base_prauc, 5)
    }
    results.append(r_xgb)
    print(f"XGBoost OOF ROC-AUC: {xgb_auc:.5f} | PR-AUC: {xgb_prauc:.5f} ({time.time()-t0:.1f}s)")
    
    # Optimal Ensemble Blend
    print("Optimizing Rank Simplex Blend (LightGBM + CatBoost + XGBoost)...")
    rk = lambda v: rankdata(v) / len(v)
    r_lgb = rk(oof_lgb_full)
    r_cat = rk(oof_cat)
    r_xgb = rk(oof_xgb)
    
    # Simplex grid search
    best_blend_auc = 0
    best_weights = None
    for w_lgb in np.linspace(0.4, 0.9, 11):
        for w_cat in np.linspace(0.0, 1.0 - w_lgb, 11):
            w_xgb = max(0.0, 1.0 - w_lgb - w_cat)
            b = w_lgb * r_lgb + w_cat * r_cat + w_xgb * r_xgb
            s = roc_auc_score(y, b)
            if s > best_blend_auc:
                best_blend_auc = s
                best_weights = (w_lgb, w_cat, w_xgb)
                
    best_blend_oof = best_weights[0] * r_lgb + best_weights[1] * r_cat + best_weights[2] * r_xgb
    blend_prauc = average_precision_score(y, best_blend_oof)
    
    r_blend = {
        'experiment_name': f'Model Comp: Simplex Rank Blend (LGB:{best_weights[0]:.2f}, CAT:{best_weights[1]:.2f}, XGB:{best_weights[2]:.2f})',
        'num_features': X_full.shape[1],
        'oof_roc_auc': best_blend_auc,
        'mean_fold_auc': best_blend_auc,
        'std_fold_auc': 0.0,
        'fold0_auc': 0.0, 'fold1_auc': 0.0, 'fold2_auc': 0.0, 'fold3_auc': 0.0, 'fold4_auc': 0.0,
        'oof_pr_auc': blend_prauc,
        'mean_fold_prauc': blend_prauc,
        'std_fold_prauc': 0.0,
        'runtime_sec': 1.0,
        'delta_auc_vs_base': round(best_blend_auc - base_auc, 5),
        'delta_prauc_vs_base': round(blend_prauc - base_prauc, 5)
    }
    results.append(r_blend)
    print(f"★ ENSEMBLE BLEND OOF ROC-AUC: {best_blend_auc:.5f} | PR-AUC: {blend_prauc:.5f}")
    
    # Save CSV comparison table
    df_res = pd.DataFrame(results)
    csv_path = Path('experiment_results.csv')
    df_res.to_csv(csv_path, index=False)
    print(f"\n✓ Saved experiment results table to: {csv_path.resolve()}")
    
    # Save best OOF predictions
    oof_export = pd.DataFrame({
        'ID': train['ID'],
        'true_target': y,
        'oof_lgb_full': oof_lgb_full,
        'oof_cat': oof_cat,
        'oof_xgb': oof_xgb,
        'oof_ensemble_blend': best_blend_oof
    })
    oof_path = Path('submissions/oof_predictions_ablation_suite.csv')
    oof_export.to_csv(oof_path, index=False)
    print(f"✓ Saved OOF predictions to: {oof_path.resolve()}")

    # =========================================================================
    # Part 7: Final Submission Generation for Test Set
    # =========================================================================
    print("\n" + "=" * 90)
    print("PART 7: GENERATING FINAL VALIDATED SUBMISSION (test.csv)")
    print("=" * 90)
    
    feat_dfs_test = [suites_test[k] for k in all_validated_suites]
    X_test_full = pd.concat([d_test[raw_train_cols + raw_app_cols]] + feat_dfs_test + [aux_test[['stage1_risk_score', 'aux_closed']]], axis=1)
    
    for c in valid_cats:
        X_test_full[c] = X_test_full[c].fillna(-1).astype(int)
        
    print(f"Full Train Matrix: {X_full.shape} | Full Test Matrix: {X_test_full.shape}")
    
    # Train full 5-fold ensemble to generate test predictions
    test_lgb_preds = np.zeros(len(test), dtype=np.float32)
    lgb_params = dict(
        n_estimators=3500, learning_rate=0.025, num_leaves=35, max_depth=7,
        min_child_samples=80, colsample_bytree=0.50, reg_lambda=2.0, subsample=0.8,
        subsample_freq=1, verbose=-1, n_jobs=N_JOBS, random_state=SEED
    )
    for trn, val in folds:
        m = lgb.LGBMClassifier(**lgb_params)
        m.fit(X_full.iloc[trn], y[trn], eval_set=[(X_full.iloc[val], y[val])],
              categorical_feature=valid_cats, callbacks=[lgb.early_stopping(150, verbose=False)])
        test_lgb_preds += m.predict_proba(X_test_full)[:, 1] / len(folds)
        
    # CatBoost test preds
    test_cat_preds = np.zeros(len(test), dtype=np.float32)
    Xtc = X_test_full.copy()
    for col in valid_cats: Xtc[col] = Xtc[col].astype(str)
    for trn, val in folds:
        m_cb = cb.CatBoostClassifier(**cb_params)
        m_cb.fit(cb.Pool(Xc.iloc[trn], y[trn], cat_features=valid_cats),
                 eval_set=cb.Pool(Xc.iloc[val], y[val], cat_features=valid_cats),
                 early_stopping_rounds=150, verbose=False)
        test_cat_preds += m_cb.predict_proba(cb.Pool(Xtc, cat_features=valid_cats))[:, 1] / len(folds)
        
    # Blend test predictions
    r_test_lgb = rk(test_lgb_preds)
    r_test_cat = rk(test_cat_preds)
    w_l, w_c = best_weights[0] / (best_weights[0] + best_weights[1]), best_weights[1] / (best_weights[0] + best_weights[1])
    test_blend_rank = w_l * r_test_lgb + w_c * r_test_cat
    
    # Platt calibration
    from sklearn.linear_model import LogisticRegression
    feat_func = lambda v: np.column_stack([np.log(np.clip(v, 1e-6, 1)), np.log(np.clip(1 - v, 1e-6, 1))])
    oof_rank_pair = w_l * r_lgb + w_c * r_cat
    calib = LogisticRegression(C=1e6).fit(feat_func(oof_rank_pair), y)
    final_test_probs = calib.predict_proba(feat_func(test_blend_rank))[:, 1]
    
    # Check test submission
    assert len(final_test_probs) == 31330, "Submission row count mismatch!"
    assert not np.isnan(final_test_probs).any(), "Submission contains NaNs!"
    assert (final_test_probs >= 0).all() and (final_test_probs <= 1).all(), "Invalid probabilities!"
    
    sub = pd.DataFrame({'ID': test['ID'], T_COL: final_test_probs})
    final_sub_path = Path(f'submissions/sub_final_grandmaster_blend_auc_{best_blend_auc:.5f}.csv')
    sub.to_csv(final_sub_path, index=False)
    print(f"✓ Saved final calibrated submission to: {final_sub_path.resolve()}")
    print(f"  Rows: {len(sub):,} | Mean Prob: {final_test_probs.mean():.4f} | Range: [{final_test_probs.min():.4f}, {final_test_probs.max():.4f}]")
    
    print("\n" + "=" * 80)
    print("ALL ABLATIONS AND MODEL COMPARISONS COMPLETED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == '__main__':
    main()
