#!/usr/bin/env python3
"""
==========================================================================================
AIFUL CREDIT DEFAULT: CONTROLLED 5-FOLD ABLATION OF FINANCIAL DOMAIN FEATURES
Evaluating Statutory Minimum Underpayment, Payment Coverage, Soryo-Kisei Debt Cap,
and Repayment Trajectory Signals on Identical Folds
==========================================================================================
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets") if os.path.exists(os.path.join(BASE_DIR, "datasets")) else os.path.join(BASE_DIR, "data")

CPU = 24 if os.cpu_count() >= 24 else os.cpu_count()
TARGET = "24-Month Default Flag"

print("=" * 85)
print("CONTROLLED 5-FOLD ABLATION: FINANCIAL DOMAIN & STATUTORY REPAYMENT FEATURES")
print(f"CPUs: {CPU} | Target: {TARGET}")
print("=" * 85)

t_start = time.time()

# 1. Load Data
tr = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
te = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
cu = pd.read_csv(os.path.join(DATA_DIR, "customers.csv"))

tr = tr[tr.ID.notna() & (tr.ID > 0) & tr[TARGET].notna()].reset_index(drop=True)
te = te[te.ID.notna()].reset_index(drop=True)
cu = cu[cu.ID.notna()].reset_index(drop=True)

y = tr[TARGET].values.astype(int)
N_TRAIN = len(tr)
N_TEST = len(te)

print(f"Loaded Clean Train: {N_TRAIN:,} rows | Test: {N_TEST:,} rows | Default Rate: {y.mean():.4f}")

# 2. Stage-1 Auxiliary Score on customers.csv
print("\nTraining Stage-1 Auxiliary Model on customers.csv cohort...")
y12 = cu['12-Month Default Flag']
APP_COLS = [c for c in cu.columns if c not in ('ID', '12-Month Default Flag')]

for c in APP_COLS:
    if cu[c].dtype == 'object' or 'Category' in c or 'Status' in c or 'Type' in c or 'Channel' in c:
        cu[c] = cu[c].fillna(-1).astype(int)

aux_m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=31, max_depth=6,
                           subsample=0.8, colsample_bytree=0.8, verbose=-1, n_jobs=CPU, random_state=42)
skf_aux = StratifiedKFold(5, shuffle=True, random_state=42)
aux_oof = np.zeros(len(cu), dtype=np.float32)

for a, b in skf_aux.split(cu[APP_COLS], y12):
    aux_m.fit(cu[APP_COLS].iloc[a], y12.iloc[a])
    aux_oof[b] = aux_m.predict_proba(cu[APP_COLS].iloc[b])[:, 1]

cu['aux_def12_v2'] = aux_oof
print(f"  ✓ Stage-1 Aux Model Trained (Mean: {aux_oof.mean():.4f})")

# Overlap renaming
OVERLAP = ['Marital Status', 'Insurance Type', 'Company Size Category']
cu2 = cu.rename(columns={c: 'app_' + c for c in OVERLAP}).drop(columns=['12-Month Default Flag'])

df_tr = tr.merge(cu2, on='ID', how='left')
df_te = te.merge(cu2, on='ID', how='left')

# 3. Base Features
BAL_COLS = [f'Balance {m} Month{"s" if m > 1 else ""} Ago' for m in range(1, 7)]
BA_COLS = [f'Additional Borrowing Amount (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]
BC_COLS = [f'Additional Borrowing Count (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]
RA_COLS = [f'Repayment Amount (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]
RC_COLS = [f'Repayment Count (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]

def monthly(df, cols):
    c = df[cols].to_numpy(float)
    return np.column_stack([c[:, 0], c[:, 1:] - c[:, :-1]])

edges = [0, 100000, 200000, 400000, 500000, 700000, 1000000, 2000000, np.inf]
pays = [4000, 8000, 11000, 13000, 18000, 26000, 30000, 40000]
def min_pay(b):
    return np.select([(b > edges[i]) & (b <= edges[i + 1]) for i in range(8)], pays, default=0)

def extract_features(df, include_new_domain=False):
    F = {}
    doy = df.ID // 10000 - 21184
    date = pd.Timestamp('2017-12-31') + pd.to_timedelta(doy, unit='D')
    F['orig_doy'] = doy
    F['orig_dom'] = date.dt.day
    F['orig_dow'] = date.dt.dayofweek
    F['orig_month'] = date.dt.month
    F['orig_seq'] = df.ID % 10000

    ba = monthly(df, BA_COLS)
    bc = monthly(df, BC_COLS)
    ra = monthly(df, RA_COLS)
    rc = monthly(df, RC_COLS)

    for m in range(6):
        F[f'borrow_amt_m{m+1}'] = ba[:, m]
        F[f'borrow_cnt_m{m+1}'] = bc[:, m]
        F[f'repay_amt_m{m+1}'] = ra[:, m]
        F[f'repay_cnt_m{m+1}'] = rc[:, m]

    bal = df[BAL_COLS].to_numpy(float)
    dB = bal[:, :-1] - bal[:, 1:]

    flat = (dB == 0) & (bal[:, 1:] > 0)
    for k in range(5):
        F[f'flat_k{k}'] = flat[:, k].astype(int)
        F[f'dBrel_k{k}'] = dB[:, k] / np.where(bal[:, k + 1] > 0, bal[:, k + 1], np.nan)

    run = np.zeros(len(df))
    alive = np.ones(len(df), bool)
    for k in range(5):
        alive &= flat[:, k]
        run += alive
    F['flat_run_recent'] = run
    F['flat_total'] = flat.sum(1)

    for m in range(5):
        mp = min_pay(bal[:, m + 1])
        intr = bal[:, m] - bal[:, m + 1] + ra[:, m] - ba[:, m]
        F[f'interest_m{m+1}'] = intr
        F[f'pay_to_min_m{m+1}'] = ra[:, m] / np.where(mp > 0, mp, np.nan)
        F[f'below_min_m{m+1}'] = ((ra[:, m] < mp) & (bal[:, m + 1] > 0)).astype(int)

    F['months_below_min'] = sum(F[f'below_min_m{m+1}'] for m in range(5))
    F['repay_total'] = ra.sum(1)
    F['borrow_total'] = ba.sum(1)
    F['net_repay_flow'] = F['repay_total'] - F['borrow_total']
    F['repay_to_borrow_ratio'] = F['repay_total'] / np.where(F['borrow_total'] > 0, F['borrow_total'], 1.0)

    # Repayment deterioration
    repay_std = np.std(ra, axis=1)
    repay_mean = np.mean(ra, axis=1)
    F['repay_volatility_cv'] = repay_std / np.where(repay_mean > 0, repay_mean, 1.0)
    F['repay_ratio_m1_to_hist'] = ra[:, 0] / np.where(repay_mean > 0, repay_mean, 1.0)
    F['repay_dropped_to_zero'] = ((ra[:, 0] == 0) & (repay_mean > 0)).astype(int)

    # Month 13
    m13_bal = df['Outstanding Loan Balance'].to_numpy(float)
    F['m13_bal'] = m13_bal
    F['m13_diff_to_m1'] = m13_bal - bal[:, 0]
    F['m13_ratio_to_m1'] = m13_bal / np.where(bal[:, 0] > 0, bal[:, 0], np.nan)
    F['m13_to_inc'] = m13_bal / np.where(df['Total Annual Income'] > 0, df['Total Annual Income'], np.nan)

    # Inferred limit
    mx = np.nanmax(np.column_stack([bal, m13_bal[:, None]]), axis=1)
    lims = np.array([100000, 300000, 500000, 800000, 1000000, 1500000, 2000000, 3000000, 5000000, 1e9])
    lim = lims[np.searchsorted(lims, mx, side='left').clip(0, len(lims) - 1)]
    F['limit_inferred'] = lim
    F['utilization_m1'] = bal[:, 0] / np.where(lim > 0, lim, np.nan)
    F['utilization_m13'] = m13_bal / np.where(lim > 0, lim, np.nan)

    # Static demographic columns
    static_cols = ['Total Annual Income', 'Work Experience (months)', 'Age (in months)',
                   'Occupation Category', 'Industry Category', 'Employment Type Category',
                   'Business Entity Type', 'Residence Type', 'Residence Ownership Status',
                   'Application Channel', 'Income Proof Submitted', 'Auto-Debit Flag',
                   'Number of Loan Settlements']
    for c in static_cols:
        if c in df.columns:
            F[c] = df[c].values

    # Auxiliary score
    F['aux_def12_v2'] = df['aux_def12_v2'].values

    # -------------------------------------------------------------
    # NEW FINANCIAL DISTRESS & STATUTORY DELINQUENCY FEATURE BLOCK
    # -------------------------------------------------------------
    if include_new_domain:
        mp_6m = np.column_stack([min_pay(bal[:, m]) for m in range(6)])
        underpay = np.maximum(0, mp_6m - ra)

        # 1. Total monetary shortfall against statutory repayment schedule
        F['underpay_total_amount'] = np.sum(underpay, axis=1)
        F['underpay_count_6m'] = np.sum(underpay > 0, axis=1)
        F['underpay_recent_m1'] = underpay[:, 0]
        F['coverage_ratio_m1'] = ra[:, 0] / np.where(mp_6m[:, 0] > 0, mp_6m[:, 0], np.nan)
        F['coverage_ratio_min_6m'] = np.min(ra / np.where(mp_6m > 0, mp_6m, np.nan), axis=1)

        # 2. Linear regression slope of repayment amounts over time
        t = np.arange(6)
        denom = 17.5
        F['trend_repay_slope'] = np.sum((5 - t)[None, :] * (ra - np.mean(ra, axis=1, keepdims=True)), axis=1) / denom

        # 3. Japanese Soryo-Kisei (1/3 Legal Cap) Metrics
        tot_debt = bal[:, 0] + df['Declared Borrowing Amount'].astype(float).fillna(0)
        legal_cap = df['Total Annual Income'].astype(float) / 3.0
        F['soryo_total_debt'] = tot_debt
        F['soryo_debt_to_cap'] = tot_debt / np.where(legal_cap > 0, legal_cap, np.nan)
        F['soryo_headroom_yen'] = legal_cap - tot_debt
        F['soryo_cap_breached'] = (tot_debt > legal_cap).astype(int)

        # 4. Limit Headroom & Exhaustion
        F['limit_headroom_m1'] = np.maximum(0, lim - bal[:, 0])
        F['limit_headroom_m13'] = np.maximum(0, lim - m13_bal)
        F['limit_headroom_depletion'] = (F['limit_headroom_m1'] - F['limit_headroom_m13']) / np.where(F['limit_headroom_m1'] > 0, F['limit_headroom_m1'], 1.0)

        # 5. Income Verification Discrepancy (Self-Reported vs Verified)
        inc_ver = df['Total Annual Income'].astype(float)
        inc_dec = df['Declared Annual Income'].astype(float).fillna(inc_ver)
        F['inc_discrepancy_diff'] = inc_dec - inc_ver
        F['inc_discrepancy_ratio'] = inc_ver / np.where(inc_dec > 0, inc_dec, np.nan)

        # 6. Contactability / Stability Scoring
        phones = ['Home Phone Number Available', 'Mobile Phone Number Available', 'Employer Phone Number Available', 'Driver Licence Number Available']
        avail_phones = [p for p in phones if p in df.columns]
        if avail_phones:
            F['contactability_sum'] = df[avail_phones].sum(axis=1)

    return pd.DataFrame(F, index=df.index)

print("\nExtracting Baseline Feature Set...")
X_base = extract_features(df_tr, include_new_domain=False)
CAT_COLS = [c for c in X_base.columns if 'Category' in c or 'Status' in c or 'Type' in c or 'Channel' in c or 'Flag' in c]
for c in CAT_COLS:
    X_base[c] = X_base[c].fillna(-1).astype(int)

print(f"  ✓ Baseline Features: {X_base.shape[1]} Columns")

print("\nExtracting Candidate Feature Set (+ Financial Distress & Soryo-Kisei Block)...")
X_new = extract_features(df_tr, include_new_domain=True)
for c in CAT_COLS:
    X_new[c] = X_new[c].fillna(-1).astype(int)

print(f"  ✓ Candidate Features: {X_new.shape[1]} Columns (+{X_new.shape[1] - X_base.shape[1]} new domain features)")

# 4. Run Controlled 5-Fold Cross-Validation on Identical Folds
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lgb_params = dict(
    learning_rate=0.03,
    num_leaves=40,
    max_depth=7,
    min_child_samples=80,
    colsample_bytree=0.5,
    reg_lambda=2.0,
    subsample=0.8,
    subsample_freq=1,
    n_estimators=2500,
    verbose=-1,
    n_jobs=CPU,
    random_state=42
)

def evaluate_matrix(X_mat, label):
    oof_preds = np.zeros(N_TRAIN, dtype=np.float32)
    t_m = time.time()
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_mat, y)):
        Xa, ya = X_mat.iloc[trn_idx], y[trn_idx]
        Xb, yb = X_mat.iloc[val_idx], y[val_idx]
        
        m = lgb.LGBMClassifier(**lgb_params)
        m.fit(Xa, ya, eval_set=[(Xb, yb)], eval_metric='auc',
              categorical_feature=CAT_COLS, callbacks=[lgb.early_stopping(100, verbose=False)])
        
        preds = m.predict_proba(Xb)[:, 1]
        oof_preds[val_idx] = preds
        
        f_auc = roc_auc_score(yb, preds)
        print(f"    Fold {fold+1}/5 | AUC: {f_auc:.5f}")
        
    overall_auc = roc_auc_score(y, oof_preds)
    overall_prauc = average_precision_score(y, oof_preds)
    elapsed = time.time() - t_m
    print(f"  ★ {label:<32} | Overall OOF AUC: {overall_auc:.5f} | PR-AUC: {overall_prauc:.5f} | Time: {elapsed:.1f}s")
    return overall_auc, overall_prauc, oof_preds

print("\n" + "=" * 85)
print("RUNNING CONTROLLED 5-FOLD BENCHMARK (IDENTICAL FOLDS & PARAMS)")
print("=" * 85)

print("\n[Model A] Evaluating Baseline Feature Matrix...")
auc_a, prauc_a, oof_a = evaluate_matrix(X_base, "Model A: Baseline")

print("\n[Model B] Evaluating Candidate Feature Matrix (+ Statutory Delinquency & Soryo Block)...")
auc_b, prauc_b, oof_b = evaluate_matrix(X_new, "Model B: Enhanced Domain")

delta_auc = auc_b - auc_a
delta_prauc = prauc_b - prauc_a

print("\n" + "=" * 85)
print("FINAL ABLATION VERDICT:")
print(f"  * Baseline OOF ROC-AUC:   {auc_a:.5f} | PR-AUC: {prauc_a:.5f}")
print(f"  * Candidate OOF ROC-AUC:  {auc_b:.5f} | PR-AUC: {prauc_b:.5f}")
print(f"  ★ ROC-AUC Delta:          {delta_auc:+.5f} ({'+' if delta_auc >= 0 else ''}{delta_auc*10000:.1f} bps)")
print(f"  ★ PR-AUC Delta:           {delta_prauc:+.5f} ({'+' if delta_prauc >= 0 else ''}{delta_prauc*10000:.1f} bps)")
print("=" * 85)
