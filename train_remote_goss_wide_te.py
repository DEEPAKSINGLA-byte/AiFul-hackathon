#!/usr/bin/env python3
"""
==========================================================================================
AIFUL CREDIT DEFAULT: GOSS + WIDE TARGET-ENCODED LIGHTGBM CHAMPION PIPELINE
Fuses Harsh a13_lgb_family (GOSS + Wide TE) with Deepak Repayment Volatility Signals
10 Folds x 5 Seeds (50 Models) on Remote 28-vCPU Node
==========================================================================================
"""

import os
import sys
import time
import glob
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets")
SUBS_DIR = os.path.join(BASE_DIR, "submissions")
RUNS_DIR = os.path.join(BASE_DIR, "runs")

os.makedirs(SUBS_DIR, exist_ok=True)
os.makedirs(RUNS_DIR, exist_ok=True)

TARGET = "24-Month Default Flag"
CPU = 28
N_FOLDS = 10
SEEDS = [100, 101, 102, 103, 104]
N_SEEDS = len(SEEDS)

print("=" * 90)
print("AIFUL CREDIT DEFAULT: GOSS + WIDE TARGET-ENCODED LIGHTGBM CHAMPION")
print("Harsh a13_lgb_family (GOSS + Wide TE) + Deepak Repayment Volatility Signals")
print(f"Hardware: Remote Node ({CPU} vCPUs) | {N_FOLDS} Folds x {N_SEEDS} Seeds (50 Models)")
print("=" * 90)

t_start = time.time()

# Step 1: Data Ingestion
print("\n[Step 1/5] Loading Primary and Auxiliary Datasets...")
train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
cust_df = pd.read_csv(os.path.join(DATA_DIR, "customers.csv"))

valid_mask = (train_df['ID'] > 0) & (train_df[TARGET].notna())
train_df = train_df[valid_mask].reset_index(drop=True)

train_ids = train_df['ID'].values
test_ids = test_df['ID'].values
y = train_df[TARGET].values.astype(int)

N_TRAIN = len(train_df)
N_TEST = len(test_df)
print(f"  ✓ Clean Train: {N_TRAIN:,} rows | Test: {N_TEST:,} rows | Default Base Rate: {y.mean():.4f}")

# Step 2: Stage-1 Auxiliary Model (aux_def12_v2)
print("\n[Step 2/5] Training Stage-1 Auxiliary Model on customers.csv...")
c_valid = cust_df[cust_df['Default_12M_Target'].notna()].copy()
y_aux = c_valid['Default_12M_Target'].values.astype(int)

aux_num = ['Total Annual Income', 'Work Experience (months)', 'Age (in months)']
aux_cat = ['Marital Status', 'Occupation Category', 'Industry Category', 'Employment Type Category',
           'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
           'Company Size Category', 'Application Channel']

for c in aux_cat:
    c_valid[c] = c_valid[c].fillna(-1).astype(int)
    train_df[c] = train_df[c].fillna(-1).astype(int)
    test_df[c] = test_df[c].fillna(-1).astype(int)

aux_feat_cols = aux_num + aux_cat
X_aux = c_valid[aux_feat_cols]

aux_lgb_params = dict(
    n_estimators=300, learning_rate=0.04, num_leaves=31, max_depth=6,
    subsample=0.8, colsample_bytree=0.8, verbose=-1, n_jobs=CPU, random_state=42
)
skf_aux = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_aux_preds = np.zeros(len(c_valid))
test_aux_preds = np.zeros(N_TEST)
train_aux_preds = np.zeros(N_TRAIN)

for fold, (trn_idx, val_idx) in enumerate(skf_aux.split(X_aux, y_aux)):
    m_aux = lgb.LGBMClassifier(**aux_lgb_params)
    m_aux.fit(X_aux.iloc[trn_idx], y_aux[trn_idx], eval_set=[(X_aux.iloc[val_idx], y_aux[val_idx])],
              categorical_feature=aux_cat, callbacks=[lgb.early_stopping(30, verbose=False)])
    oof_aux_preds[val_idx] = m_aux.predict_proba(X_aux.iloc[val_idx])[:, 1]
    train_aux_preds += m_aux.predict_proba(train_df[aux_feat_cols])[:, 1] / 5.0
    test_aux_preds += m_aux.predict_proba(test_df[aux_feat_cols])[:, 1] / 5.0

print(f"  ✓ Stage-1 Aux Model 5-Fold ROC-AUC: {roc_auc_score(y_aux, oof_aux_preds):.5f}")

# Step 3: Feature Engineering
print("\n[Step 3/5] Engineering Feature Matrix (191 Base + Repayment Signals)...")

BAL_COLS = [f'Balance {i} Months Ago' if i > 1 else 'Balance 1 Month Ago' for i in range(1, 7)]
BA_COLS = [f'Additional Borrowing Amount (Past {i} Months)' if i > 1 else 'Additional Borrowing Amount (Past 1 Month)' for i in range(1, 7)]
BC_COLS = [f'Additional Borrowing Count (Past {i} Months)' if i > 1 else 'Additional Borrowing Count (Past 1 Month)' for i in range(1, 7)]
RA_COLS = [f'Repayment Amount (Past {i} Months)' if i > 1 else 'Repayment Amount (Past 1 Month)' for i in range(1, 7)]
RC_COLS = [f'Repayment Count (Past {i} Months)' if i > 1 else 'Repayment Count (Past 1 Month)' for i in range(1, 7)]

def monthly(df, cols):
    c = df[cols].to_numpy(float)
    return np.column_stack([c[:, 0], c[:, 1:] - c[:, :-1]])

def min_pay(b):
    edges = [0, 100000, 200000, 400000, 500000, 700000, 1000000, 2000000, np.inf]
    pays = [4000, 8000, 11000, 13000, 18000, 26000, 30000, 40000]
    return np.select([(b > edges[i]) & (b <= edges[i + 1]) for i in range(8)], pays, default=0)

def build_features(df):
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

    # Deepak Repayment Deterioration Features
    repay_std = np.std(ra, axis=1)
    repay_mean = np.mean(ra, axis=1)
    F['repay_volatility_cv'] = repay_std / np.where(repay_mean > 0, repay_mean, 1.0)
    F['repay_ratio_m1_to_hist'] = ra[:, 0] / np.where(repay_mean > 0, repay_mean, 1.0)
    F['repay_dropped_to_zero'] = ((ra[:, 0] == 0) & (repay_mean > 0)).astype(int)

    # Month 13 Features
    m13_bal = df['Outstanding Loan Balance'].to_numpy(float)
    F['m13_bal'] = m13_bal
    F['m13_diff_to_m1'] = m13_bal - bal[:, 0]
    F['m13_ratio_to_m1'] = m13_bal / np.where(bal[:, 0] > 0, bal[:, 0], np.nan)
    F['m13_to_inc'] = m13_bal / np.where(df['Total Annual Income'] > 0, df['Total Annual Income'], np.nan)

    # Income and Limit Ratios
    F['dti_m1'] = bal[:, 0] / np.where(df['Total Annual Income'] > 0, df['Total Annual Income'], np.nan)
    lim = np.nanmax(np.column_stack([bal, m13_bal[:, None]]), axis=1)
    F['limit_inferred'] = lim
    F['utilization_m1'] = bal[:, 0] / np.where(lim > 0, lim, np.nan)
    F['utilization_m13'] = m13_bal / np.where(lim > 0, lim, np.nan)

    for c in aux_num:
        F[c] = df[c].values
    for c in aux_cat:
        F[c] = df[c].values

    return pd.DataFrame(F, index=df.index)

X = build_features(train_df)
Xt = build_features(test_df)

X['aux_def12_v2'] = train_aux_preds
Xt['aux_def12_v2'] = test_aux_preds

CAT_COLS = [c for c in aux_cat if c in X.columns]
for c in CAT_COLS:
    X[c] = X[c].fillna(-1).astype(int)
    Xt[c] = Xt[c].fillna(-1).astype(int)

print(f"  ✓ Base Feature Matrix: {X.shape[1]} Columns | Test: {Xt.shape[1]} Columns")

# Step 4: Wide Target Encoding Generator (Keys)
PAIRS = [
    ('Occupation Category', 'Industry Category'),
    ('Application Channel', 'Employment Type Category'),
    ('Residence Type', 'Residence Ownership Status'),
    ('Company Size Category', 'Industry Category'),
    ('Employment Type Category', 'Company Size Category'),
    ('Occupation Category', 'Employment Type Category')
]
SINGLES = [c for c in CAT_COLS if c not in ('Auto-Debit Flag', 'Income Proof Submitted')]

def band(s, q=5):
    return pd.qcut(s.rank(method='first'), q, labels=False).astype(int).astype(str)

def _keys_wide(df):
    k = {f'te_{a}__{b}': df[a].astype(str) + '|' + df[b].astype(str) for a, b in PAIRS}
    k.update({f'te_{c}': df[c].astype(str) for c in SINGLES})
    k['te_occ_ind_emp'] = df['Occupation Category'].astype(str) + '|' + df['Industry Category'].astype(str) + '|' + df['Employment Type Category'].astype(str)
    k['te_limit_channel'] = (df['limit_inferred'] // 100000).astype(str) + '|' + df['Application Channel'].astype(str)
    k['te_limit_emp'] = (df['limit_inferred'] // 100000).astype(str) + '|' + df['Employment Type Category'].astype(str)
    k['te_ageband_occ'] = (df['Age (in months)'] // 120).astype(str) + '|' + df['Occupation Category'].astype(str)
    k['te_incband_emp'] = band(df['Total Annual Income']) + '|' + df['Employment Type Category'].astype(str)
    k['te_dom_autodebit'] = df['orig_dom'].astype(int).astype(str) + '|' + df['Auto-Debit Flag'].astype(str)
    return pd.DataFrame(k, index=df.index)

def target_encode_wide(Ka, ya, Kb, Kt, m_smooth=30.0, inner=5, seed=0):
    prior = float(ya.mean())
    ea = pd.DataFrame(index=Ka.index, columns=Ka.columns, dtype=np.float32)
    skf_inner = StratifiedKFold(n_splits=inner, shuffle=True, random_state=seed)

    for ia, ib in skf_inner.split(Ka, ya):
        for col in Ka.columns:
            g = pd.DataFrame({'k': Ka[col].iloc[ia].values, 'y': ya[ia]}).groupby('k')['y'].agg(['sum', 'count'])
            s = (g['sum'] + m_smooth * prior) / (g['count'] + m_smooth)
            ea.iloc[ib, ea.columns.get_loc(col)] = Ka[col].iloc[ib].map(s).fillna(prior).values

    eb = pd.DataFrame(index=Kb.index, columns=Kb.columns, dtype=np.float32)
    et = pd.DataFrame(index=Kt.index, columns=Kt.columns, dtype=np.float32)

    for col in Ka.columns:
        g = pd.DataFrame({'k': Ka[col].values, 'y': ya}).groupby('k')['y'].agg(['sum', 'count'])
        s = (g['sum'] + m_smooth * prior) / (g['count'] + m_smooth)
        eb[col] = Kb[col].map(s).fillna(prior).values
        et[col] = Kt[col].map(s).fillna(prior).values

    return ea.astype(np.float32), eb.astype(np.float32), et.astype(np.float32)

# Step 5: Training 50 GOSS + Wide-TE LightGBM Models
print("\n[Step 5/5] Training 50 GOSS + Wide-TE LightGBM Models (10 Folds x 5 Seeds)...")

oof_all_seeds = np.zeros(N_TRAIN, dtype=np.float32)
test_all_seeds = np.zeros(N_TEST, dtype=np.float32)
seed_aucs = []
seed_praucs = []

lgb_params = dict(
    data_sample_strategy='goss',
    top_rate=0.2,
    other_rate=0.1,
    learning_rate=0.025,
    num_leaves=40,
    max_depth=7,
    min_child_samples=80,
    colsample_bytree=0.5,
    reg_lambda=2.0,
    n_estimators=3500,
    verbose=-1,
    n_jobs=CPU
)

Kt = _keys_wide(Xt)

for seed_idx, seed in enumerate(SEEDS):
    t_seed = time.time()
    oof_seed = np.zeros(N_TRAIN, dtype=np.float32)
    test_seed = np.zeros(N_TEST, dtype=np.float32)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
        Xa = X.iloc[trn_idx]
        ya = y[trn_idx]
        Xb = X.iloc[val_idx]
        yb = y[val_idx]

        Ka = _keys_wide(Xa)
        Kb = _keys_wide(Xb)

        ea, eb, et = target_encode_wide(Ka, ya, Kb, Kt, seed=seed)

        Xa_fit = pd.concat([Xa, ea.set_index(Xa.index)], axis=1)
        Xb_fit = pd.concat([Xb, eb.set_index(Xb.index)], axis=1)
        Xt_fit = pd.concat([Xt, et.set_index(Xt.index)], axis=1)

        model = lgb.LGBMClassifier(**lgb_params, random_state=seed + fold)
        model.fit(
            Xa_fit, ya,
            eval_set=[(Xb_fit, yb)],
            eval_metric='auc',
            categorical_feature=CAT_COLS,
            callbacks=[lgb.early_stopping(150, verbose=False)]
        )

        val_p = model.predict_proba(Xb_fit)[:, 1]
        oof_seed[val_idx] = val_p
        test_seed += model.predict_proba(Xt_fit)[:, 1] / N_FOLDS

    s_auc = roc_auc_score(y, oof_seed)
    s_prauc = average_precision_score(y, oof_seed)
    seed_aucs.append(s_auc)
    seed_praucs.append(s_prauc)

    oof_all_seeds += oof_seed / N_SEEDS
    test_all_seeds += test_seed / N_SEEDS
    print(f"  * Seed {seed_idx+1}/{N_SEEDS} (Seed={seed:<3}) | GOSS Wide-TE OOF ROC-AUC: {s_auc:.5f} | PR-AUC: {s_prauc:.5f} | Time: {time.time()-t_seed:.1f}s")

final_oof_auc = roc_auc_score(y, oof_all_seeds)
final_oof_prauc = average_precision_score(y, oof_all_seeds)

print("\n" + "=" * 90)
print(f"★ GOSS + WIDE-TE OVERALL 50-MODEL OOF ROC-AUC: {final_oof_auc:.5f} (Seed Mean: {np.mean(seed_aucs):.5f} ± {np.std(seed_aucs):.5f})")
print(f"★ GOSS + WIDE-TE OVERALL PR-AUC:               {final_oof_prauc:.5f}")
print("=" * 90)

# Calibration & Export
ranks = rankdata(test_all_seeds) / N_TEST
ref_sorted = np.sort(oof_all_seeds)
calibrated_test_preds = np.interp(ranks, np.linspace(0, 1, len(ref_sorted)), ref_sorted)

oof_df = pd.DataFrame({
    'ID': train_ids,
    'true_target': y,
    'oof_pred_raw': oof_all_seeds,
    'oof_pred_calibrated': np.interp(rankdata(oof_all_seeds) / N_TRAIN, np.linspace(0, 1, len(ref_sorted)), ref_sorted)
})
oof_path = os.path.join(RUNS_DIR, f"oof_goss_wide_te_10f5s_auc_{final_oof_auc:.5f}.csv")
oof_df.to_csv(oof_path, index=False)
print(f"✓ Saved OOF Predictions: {oof_path}")

sub_path = os.path.join(SUBS_DIR, f"sub_goss_wide_te_10f5s_auc_{final_oof_auc:.5f}.csv")
sub_df = pd.DataFrame({'ID': test_ids, TARGET: calibrated_test_preds})
sub_df.to_csv(sub_path, index=False)
print(f"✓ Saved Submission: {sub_path}")

total_elapsed = time.time() - t_start
print(f"\n★ GOSS WIDE-TE CHAMPION COMPLETED IN {total_elapsed/60:.2f} MINUTES!")
