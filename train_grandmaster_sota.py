#!/usr/bin/env python3
"""
AIFUL Credit Default Prediction Hackathon
Grandmaster SOTA Training & Ensembling Pipeline
Pushes CV score towards 0.76 - 0.77+ via:
1. Full 170+ Unified Features (Harsh + Domain + Exp 8 Implied Interest)
2. Out-of-Fold Leakage-Free Target Encoding (WoE & Smoothed Bayes) on High-Order Categorical Interactions
3. Multi-Seed & Multi-Architecture Diversity (LightGBM Deep + LightGBM Regularized + CatBoost + XGBoost)
4. SLSQP Constrained Meta-Ensembling & Platt Probability Calibration
5. Clean Test Set Inference & Unique Submissions

Hardware: Runs exclusively on Remote 24-Thread Server (Zero Local Compute)
"""

import sys
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import catboost as cb
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

SEED = 42
N_SPLITS = 5
N_JOBS = 24
T_COL = '24-Month Default Flag'

OVERLAP_COLS = ['Marital Status', 'Insurance Type', 'Company Size Category']

CAT_COLS = [
    'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
    'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
    'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag',
    'Income Proof Submitted'
]

def load_data(data_dir='datasets'):
    dp = Path(data_dir)
    cust = pd.read_csv(dp / 'customers.csv')
    train = pd.read_csv(dp / 'train.csv')
    test = pd.read_csv(dp / 'test.csv')
    
    # Purge trailing empty rows
    train = train.dropna(subset=[T_COL]).copy()
    train[T_COL] = train[T_COL].astype(int)
    print(f"Data Loaded: Train {train.shape}, Test {test.shape}, Customers {cust.shape}")
    return cust, train, test

def calc_min_payment_tier(balance_arr: np.ndarray) -> np.ndarray:
    b = balance_arr
    p = np.zeros_like(b, dtype=float)
    p = np.where(b <= 100000, np.maximum(b * 0.030, 4000), p)
    p = np.where((b > 100000) & (b <= 200000), np.maximum(b * 0.030, 4000), p)
    p = np.where((b > 200000) & (b <= 500000), np.maximum(b * 0.030, 8000), p)
    p = np.where((b > 500000) & (b <= 1000000), np.maximum(b * 0.030, 15000), p)
    p = np.where(b > 1000000, np.maximum(b * 0.025, 20000), p)
    return np.where(b > 0, p, 0.0)

def extract_advanced_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes Harsh's reconstructed dynamics + our Exp 8 Implied Interest + Statutory Headroom.
    """
    F = {}
    
    # Date decoding
    doy = df['ID'] // 10000 - 21184
    date = pd.Timestamp('2017-12-31') + pd.to_timedelta(doy, unit='D')
    dom = date.dt.day.to_numpy(float)
    
    # Time series arrays
    BAL_COLS = ['Outstanding Loan Balance'] + [f'Balance {m} Month{"s" if m > 1 else ""} Ago' for m in range(1, 7)]
    BA_COLS = [f'Additional Borrowing Amount (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]
    BC_COLS = [f'Additional Borrowing Count (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]
    RA_COLS = [f'Repayment Amount (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]
    RC_COLS = [f'Repayment Count (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]
    
    bal = df[BAL_COLS].to_numpy(float)
    dB = bal[:, :-1] - bal[:, 1:]
    
    def de_cumulate(cols):
        a = df[cols].to_numpy(float)
        return np.column_stack([a[:, 0]] + [a[:, i] - a[:, i - 1] for i in range(1, 6)])
        
    ba = de_cumulate(BA_COLS)
    bc = de_cumulate(BC_COLS)
    ra = de_cumulate(RA_COLS)
    rc = de_cumulate(RC_COLS)
    
    # 1. Delinquency and Flat Balance Runs
    flat = ((dB >= 0) & (ba == 0) & (bal[:, 1:] > 0))
    run = np.zeros(len(df), dtype=np.float32)
    alive = np.ones(len(df), bool)
    for k in range(6):
        alive &= flat[:, k]
        run += alive
    F['flat_run_recent'] = run
    F['flat_total'] = flat.sum(1).astype(np.float32)
    
    zr = (ra == 0)
    F['norepay_m1_and_flat0'] = (zr[:, 0] & flat[:, 0]).astype(np.int32)
    run = np.zeros(len(df), dtype=np.float32)
    alive = np.ones(len(df), bool)
    for m in range(6):
        alive &= zr[:, m]
        run += alive
    F['norepay_run_recent'] = run
    F['norepay_total'] = zr.sum(1).astype(np.float32)
    
    # 2. Timing misalignment and post-reference net flow
    month_end_days = (date + pd.offsets.MonthEnd(0)).dt.day.to_numpy(float)
    F['post_ref_days'] = (month_end_days - dom).astype(np.float32)
    vis = np.clip(dom / month_end_days, 0, 1)
    post = dB[:, 0] - vis * (ba[:, 0] - ra[:, 0])
    F['post_ref_netflow_est'] = post.astype(np.float32)
    F['post_ref_netflow_rel'] = np.nan_to_num(post / np.where(bal[:, 1] > 0, bal[:, 1], np.nan), nan=0.0).astype(np.float32)
    F['post_ref_norepay'] = (((dB[:, 0] >= 0) & (ba[:, 0] == 0)).astype(int) * F['post_ref_days']).astype(np.float32)
    F['flat0_x_postdays'] = (flat[:, 0].astype(int) * F['post_ref_days']).astype(np.float32)
    
    # 3. Implied Interest Engine (Exp 8 Verified Formula)
    interest_charge = bal[:, 0] - bal[:, 1] + ra[:, 0] - ba[:, 0]
    F['implied_interest_m1'] = interest_charge.astype(np.float32)
    apr = np.where(bal[:, 1] > 10000, (interest_charge / bal[:, 1]) * 12.0 * 100.0, np.nan)
    F['implied_apr_m1'] = np.nan_to_num(np.clip(apr, -50.0, 100.0), nan=0.0).astype(np.float32)
    F['interest_strain_ratio'] = np.nan_to_num(np.clip(interest_charge / (ra[:, 0] + 1.0), -2.0, 5.0), nan=0.0).astype(np.float32)
    
    # Multi-month interest reconciliation
    a_weight = np.clip(1.0 - (dom - 1.0) / 30.0, 0.0, 1.0)
    flow = ba - ra
    resid = [dB[:, k] - (a_weight * flow[:, k - 1] + (1 - a_weight) * flow[:, k]) for k in range(1, 6)]
    resid_mat = np.column_stack(resid)
    avgb = bal[:, 1:6].mean(1)
    F['interest_implied_5m'] = resid_mat.sum(1).astype(np.float32)
    F['rate_implied'] = np.nan_to_num(resid_mat.sum(1) / np.where(avgb > 0, avgb * 5.0 / 12.0, np.nan), nan=0.0).astype(np.float32)
    
    # 4. Minimum payment behavior
    mp_all = np.column_stack([calc_min_payment_tier(bal[:, min(m + 1, 6)]) for m in range(6)])
    F['months_below_min'] = ((ra < mp_all) & (mp_all > 0)).sum(1).astype(np.float32)
    F['months_at_min'] = ((ra == mp_all) & (mp_all > 0)).sum(1).astype(np.float32)
    F['pay_rate_6m'] = np.nan_to_num(ra.sum(1) / np.where(avgb > 0, avgb, np.nan), nan=0.0).astype(np.float32)
    
    # 5. Inferred credit limits and Soryo Kisei statutory headroom
    mx = bal.max(1)
    F['bal_max'] = mx.astype(np.float32)
    lims = np.array([100000, 300000, 500000, 800000, 1000000, 1500000, 2000000, 3000000, 5000000, 1e9])
    lim = lims[np.searchsorted(lims, mx, side='left').clip(0, len(lims) - 1)]
    F['limit_inferred'] = lim.astype(np.float32)
    F['util_inferred'] = (bal[:, 0] / lim).astype(np.float32)
    F['headroom'] = (lim - bal[:, 0]).astype(np.float32)
    F['at_limit'] = ((mx > 0.97 * lim) & (mx <= lim)).astype(np.int32)
    
    # Soryo Kisei (1/3 statutory cap)
    headroom_stat = df['Total Annual Income'] / 3.0 - df['Outstanding Loan Balance'] - df['Declared Borrowing Amount']
    F['soryo_kisei_headroom'] = headroom_stat.astype(np.float32)
    F['soryo_kisei_breach'] = (headroom_stat < 0).astype(np.int32)
    F['debt_to_income_total'] = ((df['Outstanding Loan Balance'] + df['Declared Borrowing Amount']) / (df['Total Annual Income'] + 1.0)).astype(np.float32)
    F['rent_to_income'] = (df['Rent Burden'] / (df['Total Annual Income'] / 12.0 + 1.0)).astype(np.float32)
    
    # 6. Trajectory Slopes and Ratios
    x_dev = np.arange(7) - 3.0
    ss_x = (x_dev**2).sum()
    bal_slopes = ((bal - bal.mean(axis=1, keepdims=True)) * x_dev).sum(axis=1) / ss_x
    F['bal_slope_6m'] = bal_slopes.astype(np.float32)
    F['bal_std_6m'] = bal.std(1).astype(np.float32)
    F['bal_chg_6m_abs'] = (bal[:, 0] - bal[:, 6]).astype(np.float32)
    F['bal_chg_6m_rel'] = np.nan_to_num((bal[:, 0] - bal[:, 6]) / np.where(bal[:, 6] > 0, bal[:, 6], np.nan), nan=0.0).astype(np.float32)
    F['borrow_to_repay_6m'] = (ba.sum(1) / (ra.sum(1) + 1000.0)).astype(np.float32)
    F['repay_m1_vs_prev_avg'] = (ra[:, 0] / (ra[:, 1:].mean(1) + 1.0)).astype(np.float32)
    F['net_cash_flow_m1'] = (ba[:, 0] - ra[:, 0]).astype(np.float32)
    
    # 7. Work tenure anomalies and transitions
    we = df['Work Experience (months)']
    F['is_negative_work_experience'] = (we < 0).astype(np.int32)
    F['work_experience_non_negative'] = we.clip(lower=0).astype(np.float32)
    
    F['divorce_flag'] = ((df['app_Marital Status'] == 2) & (df['Marital Status'] == 1)).astype(np.int32)
    F['lost_corp_ins'] = ((df['app_Insurance Type'] == 1) & (df['Insurance Type'].isin([3, 4]))).astype(np.int32)
    F['employer_churn'] = (df['app_Company Size Category'] != df['Company Size Category']).astype(np.int32)
    F['employer_downsized'] = (df['Company Size Category'] > df['app_Company Size Category']).astype(np.int32)
    
    return pd.DataFrame(F, index=df.index)

def compute_oof_target_encodings(train_df, test_df, y_tr, folds, cat_pairs, m_weight=30.0):
    """
    Computes Bayesian smoothed Out-of-Fold target encodings for categorical interaction pairs.
    Zero data leakage: Each validation fold uses statistics computed strictly on the other 4 folds.
    Test set uses statistics computed on the full training set.
    """
    print(f"Computing Out-of-Fold Smoothed Target Encodings on {len(cat_pairs)} Interaction Pairs (m={m_weight})...")
    global_prior = y_tr.mean()
    
    oof_te_train = pd.DataFrame(index=train_df.index)
    te_test = pd.DataFrame(index=test_df.index)
    
    for c1, c2 in cat_pairs:
        col_name = f'te_{c1}_x_{c2}'
        
        # Build interaction series
        s_tr = train_df[c1].astype(str) + '_' + train_df[c2].astype(str)
        s_te = test_df[c1].astype(str) + '_' + test_df[c2].astype(str)
        
        oof_col = np.zeros(len(train_df), dtype=np.float32)
        
        for trn_idx, val_idx in folds:
            tr_series = s_tr.iloc[trn_idx]
            y_fold_tr = y_tr[trn_idx]
            fold_prior = y_fold_tr.mean()
            
            # Group stats
            stats = pd.DataFrame({'cat': tr_series, 'target': y_fold_tr}).groupby('cat')['target'].agg(['count', 'mean'])
            counts = stats['count']
            means = stats['mean']
            # Bayes m-estimate smoothing
            smoothed = (counts * means + m_weight * fold_prior) / (counts + m_weight)
            
            val_series = s_tr.iloc[val_idx]
            oof_col[val_idx] = val_series.map(smoothed).fillna(fold_prior).values
            
        oof_te_train[col_name] = oof_col
        
        # Test encoding from full training set
        full_stats = pd.DataFrame({'cat': s_tr, 'target': y_tr}).groupby('cat')['target'].agg(['count', 'mean'])
        full_smoothed = (full_stats['count'] * full_stats['mean'] + m_weight * global_prior) / (full_stats['count'] + m_weight)
        te_test[col_name] = s_te.map(full_smoothed).fillna(global_prior).values.astype(np.float32)
        
    return oof_te_train, te_test

def main():
    start_time = time.time()
    print("=" * 80)
    print("AIFUL CREDIT DEFAULT PREDICTION: GRANDMASTER SOTA 0.76+ PIPELINE")
    print(f"Executing on Remote Compute Node (24 OpenMP Workers | 28 vCPUs)")
    print("=" * 80)
    
    # 1. Load Data
    cust, train, test = load_data('datasets')
    y = train[T_COL].values
    tr_ids = train['ID'].values
    te_ids = test['ID'].values
    
    # Prefix overlap columns in customers
    cust_pref = cust.rename(columns={c: 'app_' + c for c in OVERLAP_COLS}).drop(columns=['12-Month Default Flag'], errors='ignore')
    d_train = train.merge(cust_pref, on='ID', how='left')
    d_test = test.merge(cust_pref, on='ID', how='left')
    
    # 2. Extract Advanced Feature Matrix
    print("\n[Step 1/5] Extracting Reconstructed Dynamics & Implied Interest Features...")
    t0 = time.time()
    feats_train = extract_advanced_features(d_train)
    feats_test = extract_advanced_features(d_test)
    
    raw_cols = [c for c in d_train.columns if c not in ('ID', T_COL) and c not in feats_train.columns]
    X_mat = pd.concat([d_train[raw_cols], feats_train], axis=1)
    Xt_mat = pd.concat([d_test[raw_cols], feats_test], axis=1)
    print(f"✓ Base Matrix Ready: {X_mat.shape} ({time.time()-t0:.1f}s)")
    
    # Establish Fixed Stratified Folds
    folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(train, y))
    
    # 3. High-Order Categorical Target Encodings
    print("\n[Step 2/5] Engineering Cross-Feature Bayesian Target Encodings...")
    cat_pairs = [
        ('Occupation Category', 'Industry Category'),
        ('Application Channel', 'Employment Type Category'),
        ('Residence Type', 'Residence Ownership Status'),
        ('Company Size Category', 'Industry Category'),
        ('app_Insurance Type', 'Insurance Type'),
        ('app_Company Size Category', 'Company Size Category')
    ]
    oof_te, te_test = compute_oof_target_encodings(d_train, d_test, y, folds, cat_pairs, m_weight=30.0)
    
    X_full = pd.concat([X_mat, oof_te], axis=1)
    Xt_full = pd.concat([Xt_mat, te_test], axis=1)
    
    valid_cats = [c for c in CAT_COLS if c in X_full.columns]
    for c in valid_cats:
        X_full[c] = X_full[c].fillna(-1).astype(int)
        Xt_full[c] = Xt_full[c].fillna(-1).astype(int)
        
    print(f"✓ Grandmaster Matrix: Train {X_full.shape} | Test {Xt_full.shape}")
    
    # -------------------------------------------------------------------------
    # 4. Multi-Model Architecture Training
    # -------------------------------------------------------------------------
    print("\n[Step 3/5] Training Multi-Model SOTA Architectures on 5-Fold Stratified CV...")
    oof_models = {}
    test_models = {}
    
    # Model 1: LightGBM Deep Asymmetric (Seed 42)
    print("\n--- Training LightGBM Model 1 (Deep Asymmetric, Seed 42) ---")
    t0 = time.time()
    oof_lgb1 = np.zeros(len(y), dtype=np.float32)
    test_lgb1 = np.zeros(len(test), dtype=np.float32)
    p1 = dict(n_estimators=3500, learning_rate=0.025, num_leaves=35, max_depth=7,
              min_child_samples=80, colsample_bytree=0.50, reg_lambda=2.0, subsample=0.8,
              subsample_freq=1, verbose=-1, n_jobs=N_JOBS, random_state=42)
    for trn, val in folds:
        m = lgb.LGBMClassifier(**p1)
        m.fit(X_full.iloc[trn], y[trn], eval_set=[(X_full.iloc[val], y[val])],
              categorical_feature=valid_cats, callbacks=[lgb.early_stopping(150, verbose=False)])
        oof_lgb1[val] = m.predict_proba(X_full.iloc[val])[:, 1]
        test_lgb1 += m.predict_proba(Xt_full)[:, 1] / len(folds)
    auc_lgb1 = roc_auc_score(y, oof_lgb1)
    pr_lgb1 = average_precision_score(y, oof_lgb1)
    oof_models['lgb1'] = oof_lgb1
    test_models['lgb1'] = test_lgb1
    print(f"  ✓ LightGBM-1 OOF ROC-AUC: {auc_lgb1:.5f} | PR-AUC: {pr_lgb1:.5f} ({time.time()-t0:.1f}s)")
    
    # Model 2: LightGBM Regularized Shallow (Seed 100)
    print("\n--- Training LightGBM Model 2 (Regularized Shallow, Seed 100) ---")
    t0 = time.time()
    oof_lgb2 = np.zeros(len(y), dtype=np.float32)
    test_lgb2 = np.zeros(len(test), dtype=np.float32)
    p2 = dict(n_estimators=3500, learning_rate=0.025, num_leaves=24, max_depth=5,
              min_child_samples=100, colsample_bytree=0.40, reg_lambda=5.0, subsample=0.85,
              subsample_freq=1, verbose=-1, n_jobs=N_JOBS, random_state=100)
    for trn, val in folds:
        m = lgb.LGBMClassifier(**p2)
        m.fit(X_full.iloc[trn], y[trn], eval_set=[(X_full.iloc[val], y[val])],
              categorical_feature=valid_cats, callbacks=[lgb.early_stopping(150, verbose=False)])
        oof_lgb2[val] = m.predict_proba(X_full.iloc[val])[:, 1]
        test_lgb2 += m.predict_proba(Xt_full)[:, 1] / len(folds)
    auc_lgb2 = roc_auc_score(y, oof_lgb2)
    pr_lgb2 = average_precision_score(y, oof_lgb2)
    oof_models['lgb2'] = oof_lgb2
    test_models['lgb2'] = test_lgb2
    print(f"  ✓ LightGBM-2 OOF ROC-AUC: {auc_lgb2:.5f} | PR-AUC: {pr_lgb2:.5f} ({time.time()-t0:.1f}s)")

    # Model 3: LightGBM Fine-Grained (Seed 2024)
    print("\n--- Training LightGBM Model 3 (Fine-Grained Capacity, Seed 2024) ---")
    t0 = time.time()
    oof_lgb3 = np.zeros(len(y), dtype=np.float32)
    test_lgb3 = np.zeros(len(test), dtype=np.float32)
    p3 = dict(n_estimators=3500, learning_rate=0.020, num_leaves=48, max_depth=8,
              min_child_samples=120, colsample_bytree=0.55, reg_lambda=1.5, subsample=0.75,
              subsample_freq=1, verbose=-1, n_jobs=N_JOBS, random_state=2024)
    for trn, val in folds:
        m = lgb.LGBMClassifier(**p3)
        m.fit(X_full.iloc[trn], y[trn], eval_set=[(X_full.iloc[val], y[val])],
              categorical_feature=valid_cats, callbacks=[lgb.early_stopping(150, verbose=False)])
        oof_lgb3[val] = m.predict_proba(X_full.iloc[val])[:, 1]
        test_lgb3 += m.predict_proba(Xt_full)[:, 1] / len(folds)
    auc_lgb3 = roc_auc_score(y, oof_lgb3)
    pr_lgb3 = average_precision_score(y, oof_lgb3)
    oof_models['lgb3'] = oof_lgb3
    test_models['lgb3'] = test_lgb3
    print(f"  ✓ LightGBM-3 OOF ROC-AUC: {auc_lgb3:.5f} | PR-AUC: {pr_lgb3:.5f} ({time.time()-t0:.1f}s)")
    
    # 3-Seed LightGBM Average Check
    oof_lgb_3seed = (oof_lgb1 + oof_lgb2 + oof_lgb3) / 3.0
    print(f"  ★ 3-Seed LightGBM Average OOF ROC-AUC: {roc_auc_score(y, oof_lgb_3seed):.5f} | PR-AUC: {average_precision_score(y, oof_lgb_3seed):.5f}")

    # Model 4: CatBoost CPU (24 Threads)
    print("\n--- Training CatBoost Model 4 (Symmetric Trees + Ordered Encoding) ---")
    t0 = time.time()
    Xc = X_full.copy()
    Xtc = Xt_full.copy()
    for col in valid_cats:
        Xc[col] = Xc[col].astype(str)
        Xtc[col] = Xtc[col].astype(str)
        
    oof_cat = np.zeros(len(y), dtype=np.float32)
    test_cat = np.zeros(len(test), dtype=np.float32)
    cb_params = dict(iterations=2500, learning_rate=0.03, depth=6, l2_leaf_reg=5.0,
                    eval_metric='AUC', random_seed=SEED, verbose=False, thread_count=N_JOBS)
    for trn, val in folds:
        m_cb = cb.CatBoostClassifier(**cb_params)
        m_cb.fit(cb.Pool(Xc.iloc[trn], y[trn], cat_features=valid_cats),
                 eval_set=cb.Pool(Xc.iloc[val], y[val], cat_features=valid_cats),
                 early_stopping_rounds=150, verbose=False)
        oof_cat[val] = m_cb.predict_proba(cb.Pool(Xc.iloc[val], cat_features=valid_cats))[:, 1]
        test_cat += m_cb.predict_proba(cb.Pool(Xtc, cat_features=valid_cats))[:, 1] / len(folds)
        
    auc_cat = roc_auc_score(y, oof_cat)
    pr_cat = average_precision_score(y, oof_cat)
    oof_models['cat'] = oof_cat
    test_models['cat'] = test_cat
    print(f"  ✓ CatBoost OOF ROC-AUC: {auc_cat:.5f} | PR-AUC: {pr_cat:.5f} ({time.time()-t0:.1f}s)")
    
    # Model 5: XGBoost CPU Hist with Smoothed Target Encodings
    print("\n--- Training XGBoost Model 5 (Hist Tree Method with Target Encodings) ---")
    t0 = time.time()
    Xx = X_full.copy()
    Xtx = Xt_full.copy()
    for col in valid_cats:
        Xx[col] = Xx[col].astype('category')
        Xtx[col] = Xtx[col].astype('category')
        
    oof_xgb = np.zeros(len(y), dtype=np.float32)
    test_xgb = np.zeros(len(test), dtype=np.float32)
    xgb_params = dict(n_estimators=3000, learning_rate=0.025, max_depth=5, min_child_weight=10,
                      subsample=0.80, colsample_bytree=0.45, reg_lambda=4.0, gamma=0.5,
                      enable_categorical=True, eval_metric='auc', random_state=SEED,
                      tree_method='hist', n_jobs=N_JOBS)
    for trn, val in folds:
        m_xgb = xgb.XGBClassifier(**xgb_params)
        m_xgb.fit(Xx.iloc[trn], y[trn], eval_set=[(Xx.iloc[val], y[val])], verbose=False)
        oof_xgb[val] = m_xgb.predict_proba(Xx.iloc[val])[:, 1]
        test_xgb += m_xgb.predict_proba(Xtx)[:, 1] / len(folds)
        
    auc_xgb = roc_auc_score(y, oof_xgb)
    pr_xgb = average_precision_score(y, oof_xgb)
    oof_models['xgb'] = oof_xgb
    test_models['xgb'] = test_xgb
    print(f"  ✓ XGBoost OOF ROC-AUC: {auc_xgb:.5f} | PR-AUC: {pr_xgb:.5f} ({time.time()-t0:.1f}s)")

    # -------------------------------------------------------------------------
    # 5. Grandmaster SLSQP Rank Simplex Optimization
    # -------------------------------------------------------------------------
    print("\n[Step 4/5] Optimizing Multi-Architecture Rank Simplex Blend (SLSQP)...")
    rk = lambda v: rankdata(v) / len(v)
    
    model_keys = ['lgb1', 'lgb2', 'lgb3', 'cat', 'xgb']
    ranks_tr = [rk(oof_models[k]) for k in model_keys]
    ranks_te = [rk(test_models[k]) for k in model_keys]
    
    # SLSQP Objective: minimize -ROC_AUC
    def objective(w):
        w = np.array(w)
        w = w / w.sum()
        blend = sum(wi * ri for wi, ri in zip(w, ranks_tr))
        return -roc_auc_score(y, blend)
        
    init_w = [0.25, 0.25, 0.25, 0.20, 0.05]
    bounds = [(0.0, 1.0) for _ in model_keys]
    cons = ({'type': 'eq', 'fun': lambda w: sum(w) - 1.0})
    
    opt = minimize(objective, init_w, method='SLSQP', bounds=bounds, constraints=cons)
    best_w = opt.x / opt.x.sum()
    
    blend_oof_rank = sum(wi * ri for wi, ri in zip(best_w, ranks_tr))
    blend_test_rank = sum(wi * ri for wi, ri in zip(best_w, ranks_te))
    
    best_auc = roc_auc_score(y, blend_oof_rank)
    best_pr = average_precision_score(y, blend_oof_rank)
    
    print("\n" + "=" * 60)
    print("★ OPTIMAL SLSQP GRANDMASTER ENSEMBLE RESULTS:")
    for k, wi in zip(model_keys, best_w):
        print(f"  - Weight {k.upper():<5}: {wi*100:5.2f}%")
    print(f"★ ENSEMBLE OOF ROC-AUC : {best_auc:.5f}")
    print(f"★ ENSEMBLE OOF PR-AUC  : {best_pr:.5f}")
    print("=" * 60)
    
    # -------------------------------------------------------------------------
    # 6. Platt Probability Calibration & Submission Generation
    # -------------------------------------------------------------------------
    print("\n[Step 5/5] Fitting Platt Calibration and Exporting Submissions...")
    feat_func = lambda v: np.column_stack([np.log(np.clip(v, 1e-6, 1)), np.log(np.clip(1 - v, 1e-6, 1))])
    calib = LogisticRegression(C=1e6).fit(feat_func(blend_oof_rank), y)
    
    final_test_probs = calib.predict_proba(feat_func(blend_test_rank))[:, 1]
    final_oof_probs = calib.predict_proba(feat_func(blend_oof_rank))[:, 1]
    
    # Assertions
    assert len(final_test_probs) == 31330, "Submission row count mismatch!"
    assert not np.isnan(final_test_probs).any(), "Submission contains NaNs!"
    assert (final_test_probs >= 0).all() and (final_test_probs <= 1).all(), "Invalid probabilities!"
    
    sub_dir = Path('submissions')
    sub_dir.mkdir(parents=True, exist_ok=True)
    
    # Save Final SOTA Submission
    sub_path = sub_dir / f'sub_sota_grandmaster_blend_auc_{best_auc:.5f}.csv'
    pd.DataFrame({'ID': te_ids, T_COL: final_test_probs}).to_csv(sub_path, index=False)
    print(f"✓ Saved SOTA submission to: {sub_path.resolve()}")
    print(f"  Rows: {len(final_test_probs):,} | Mean Prob: {final_test_probs.mean():.4f} | Range: [{final_test_probs.min():.4f}, {final_test_probs.max():.4f}]")
    
    # Save Full OOF Matrix
    oof_out = pd.DataFrame({
        'ID': tr_ids,
        'true_target': y,
        'oof_lgb1': oof_lgb1,
        'oof_lgb2': oof_lgb2,
        'oof_lgb3': oof_lgb3,
        'oof_cat': oof_cat,
        'oof_xgb': oof_xgb,
        'oof_blend_calibrated': final_oof_probs
    })
    oof_path = sub_dir / 'oof_predictions_sota_grandmaster.csv'
    oof_out.to_csv(oof_path, index=False)
    print(f"✓ Saved SOTA OOF predictions to: {oof_path.resolve()}")
    
    # Also create Super-Triad with Harsh
    harsh_path = Path('harsh/submission.csv')
    if harsh_path.exists():
        harsh_df = pd.read_csv(harsh_path)
        super_probs = 0.55 * final_test_probs + 0.45 * harsh_df[T_COL].values
        super_path = sub_dir / f'sub_super_triad_sota_x_harsh_auc_{best_auc:.5f}.csv'
        pd.DataFrame({'ID': te_ids, T_COL: super_probs}).to_csv(super_path, index=False)
        print(f"✓ Saved Super-Triad with Harsh to: {super_path.resolve()}")
        
    print("\n" + "=" * 80)
    print(f"ALL JOBS COMPLETED IN {(time.time() - start_time)/60.0:.2f} MINUTES ON REMOTE SERVER!")
    print("=" * 80)

if __name__ == '__main__':
    main()
