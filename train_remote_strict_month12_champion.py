"""
=====================================================================================
AIFUL CREDIT DEFAULT: STRICT MONTH-12 COMPLIANT CHAMPION MODEL
=====================================================================================
Platform: Remote 28-vCPU Node (24 OpenMP Worker Threads)
Compliance Guarantee:
- 100% Strict Month-12 cutoff compliance (zero post-reference Month-13 leakage)
- Strictly excludes: Outstanding Loan Balance, m13_* relative declines, post_ref_* metrics
- Uses Balance 1 Month Ago as the latest legitimate cutoff balance snapshot
- Incorporates validated repayment volatility & deterioration signals (repay_volatility_cv, repay_ratio_m1_to_hist)
- Stage-1 Auxiliary Model (aux_def12_v2) on customers.csv
- Nested 5-fold Bayesian smoothed target encoding on 8 categorical pairs
- 10 Folds x 5 Seeds with FOLD_PER_SEED = True (50 models)
=====================================================================================
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import rankdata
import lightgbm as lgb

os.environ['OMP_NUM_THREADS'] = '24'
CPU = 24

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets") if os.path.exists(os.path.join(BASE_DIR, "datasets")) else os.path.join(BASE_DIR, "data")
RUNS_DIR = os.path.join(BASE_DIR, "runs")
SUBS_DIR = os.path.join(BASE_DIR, "submissions")
os.makedirs(RUNS_DIR, exist_ok=True)
os.makedirs(SUBS_DIR, exist_ok=True)

print("=" * 90)
print("AIFUL CREDIT DEFAULT: STRICT MONTH-12 COMPLIANT CHAMPION MODEL")
print("Zero Month-13 Post-Cutoff Contamination | 10 Folds x 5 Seeds (50 Models)")
print("=" * 90)

t_start = time.time()

# 1. Load Data
print("\n[Step 1/5] Loading Primary and Auxiliary Datasets...")
train_path = os.path.join(DATA_DIR, 'train.csv')
test_path = os.path.join(DATA_DIR, 'test.csv')
cust_path = os.path.join(DATA_DIR, 'customers.csv')

tr = pd.read_csv(train_path)
te = pd.read_csv(test_path)
cu = pd.read_csv(cust_path)

tr = tr[tr.ID.notna()].reset_index(drop=True)
te = te[te.ID.notna()].reset_index(drop=True)

TARGET = '24-Month Default Flag'
y = tr[TARGET].astype(int).to_numpy()
N_TRAIN = len(tr)
N_TEST = len(te)
train_ids = tr['ID'].values.astype(int)
test_ids = te['ID'].values.astype(int)

# 2. Stage-1 Auxiliary Model on customers.csv
print("\n[Step 2/5] Training Stage-1 Auxiliary Model on customers.csv (aux_def12_v2)...")
APP_COLS = [c for c in cu.columns if c not in ('ID', '12-Month Default Flag')]
y12 = cu['12-Month Default Flag']
closed = (~cu.ID.isin(tr.ID) & ~cu.ID.isin(te.ID) & y12.eq(0)).astype(int)
aux = cu[['ID']].copy()

for name, y_aux in [('aux_def12', y12), ('aux_closed', closed)]:
    o = np.zeros(len(cu), dtype=np.float32)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(cu, y_aux):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=CPU)
        m.fit(cu[APP_COLS].iloc[a], y_aux.iloc[a])
        o[b] = m.predict_proba(cu[APP_COLS].iloc[b])[:, 1]
    aux[name] = o

o_v2 = np.zeros(len(cu), dtype=np.float32)
for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(cu, y12):
    ia = np.random.RandomState(1).permutation(a)
    cut = int(len(ia) * 0.85)
    m = lgb.LGBMClassifier(
        n_estimators=1000, learning_rate=0.03, num_leaves=31, min_child_samples=200,
        colsample_bytree=0.5, subsample=0.8, subsample_freq=1, reg_lambda=5.0,
        verbose=-1, n_jobs=CPU
    )
    m.fit(
        cu[APP_COLS].iloc[ia[:cut]], y12.iloc[ia[:cut]],
        eval_set=[(cu[APP_COLS].iloc[ia[cut:]], y12.iloc[ia[cut:]])],
        eval_metric='auc',
        callbacks=[lgb.early_stopping(100, verbose=False)]
    )
    o_v2[b] = m.predict_proba(cu[APP_COLS].iloc[b])[:, 1]
aux['aux_def12_v2'] = o_v2

OVERLAP = ['Marital Status', 'Insurance Type', 'Company Size Category']
cu2 = cu.rename(columns={c: 'app_' + c for c in OVERLAP}).drop(columns='12-Month Default Flag')

# 3. Core Feature Engineering Strictly Excluding Month-13
print("\n[Step 3/5] Engineering Strict Month-12 Feature Set...")

def W(fam, met):
    return [f'{fam} {met} (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]

# STRICT: Balance starts from Balance 1 Month Ago (no Outstanding Loan Balance)
BAL_COLS = [f'Balance {m} Month{"s" if m > 1 else ""} Ago' for m in range(1, 7)]
BA_COLS = W('Additional Borrowing', 'Amount')
BC_COLS = W('Additional Borrowing', 'Count')
RA_COLS = W('Repayment', 'Amount')
RC_COLS = W('Repayment', 'Count')

def monthly(df, cols):
    a = df[cols].to_numpy(float)
    return np.column_stack([a[:, 0]] + [a[:, i] - a[:, i - 1] for i in range(1, 6)])

def min_pay(b):
    edges = [0, 100000, 200000, 400000, 500000, 700000, 1000000, 2000000, np.inf]
    pays = [4000, 8000, 11000, 13000, 18000, 26000, 30000, 40000]
    return np.select([(b > edges[i]) & (b <= edges[i + 1]) for i in range(8)], pays, default=0)

def build_strict_base_features(df):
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

    bal = df[BAL_COLS].to_numpy(float) # 6 months
    dB = bal[:, :-1] - bal[:, 1:] # 5 diffs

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

    zr = (ra == 0)
    run = np.zeros(len(df))
    alive = np.ones(len(df), bool)
    for m in range(6):
        alive &= zr[:, m]
        run += alive
    F['norepay_run_recent'] = run
    F['norepay_total'] = zr.sum(1)

    for m, k in [(0, 0), (1, 1), (2, 2)]:
        mp = min_pay(bal[:, k])
        F[f'pay_to_min_m{m+1}'] = ra[:, m] / np.where(mp > 0, mp, np.nan)

    mx = bal.max(1)
    F['bal_max'] = mx
    lims = np.array([100000, 300000, 500000, 800000, 1000000, 1500000, 2000000, 3000000, 5000000, 1e9])
    lim = lims[np.searchsorted(lims, mx, side='left').clip(0, len(lims) - 1)]
    F['limit_inferred'] = lim
    F['util_inferred'] = bal[:, 0] / lim
    F['headroom'] = lim - bal[:, 0]
    F['at_limit'] = ((mx > 0.97 * lim) & (mx <= lim)).astype(int)

    F['bal_slope'] = np.polyfit(np.arange(6), bal[:, ::-1].T, 1)[0]
    F['bal_std'] = bal.std(1)
    F['bal_min'] = bal.min(1)
    F['bal_chg_5m_rel'] = (bal[:, 0] - bal[:, 5]) / np.where(bal[:, 5] > 0, bal[:, 5], np.nan)
    F['borrow_to_repay_6m'] = ba.sum(1) / (ra.sum(1) + 1000)

    for c in OVERLAP:
        F[f'chg_{c}'] = (df[c] != df['app_' + c]).astype(int)
    WE = df['Work Experience (months)']
    F['we_negative'] = (WE < 0).astype(int)
    F['inc_ratio_m12_vs_app'] = df['Total Annual Income'] / df['Declared Annual Income'].replace(0, np.nan)
    F['debt_to_income_app'] = df['Declared Borrowing Amount'] / df['Declared Annual Income'].replace(0, np.nan)
    F['bal_to_income'] = bal[:, 0] / df['Total Annual Income'].replace(0, np.nan)
    F['minpay_to_income'] = min_pay(bal[:, 0]) * 12 / df['Total Annual Income'].replace(0, np.nan)
    F['age_years'] = df['Age (in months)'] / 12.0

    return pd.DataFrame(F, index=df.index)

def strict_deepak_block(d):
    f = pd.DataFrame(index=d.index)
    bal1m = d['Balance 1 Month Ago']
    inc_raw = d['Total Annual Income']
    f['delinq_1m'] = ((bal1m > 0) & (d['Repayment Count (Past 1 Month)'] == 0)).astype(int)
    f['delinq_2m'] = ((bal1m > 0) & (d['Repayment Count (Past 2 Months)'] == 0)).astype(int)
    f['delinq_3m'] = ((bal1m > 0) & (d['Repayment Count (Past 3 Months)'] == 0)).astype(int)
    f['ever_delinq_6m'] = ((bal1m > 0) & (d['Repayment Count (Past 6 Months)'] < 6)).astype(int)
    f['divorce_flag'] = ((d['app_Marital Status'] == 2) & (d['Marital Status'] == 1)).astype(int)
    f['lost_corp_ins'] = ((d['app_Insurance Type'] == 1) & d['Insurance Type'].isin([3, 4])).astype(int)
    f['employer_churn'] = (d['app_Company Size Category'] != d['Company Size Category']).astype(int)
    inc_diff = inc_raw - d['Declared Annual Income']
    f['income_diff'] = inc_diff
    f['unverified_inc_surge'] = ((d['Income Proof Submitted'] == 0) & (inc_diff > 50000)).astype(int)
    f['soryo_kisei_headroom'] = inc_raw / 3.0 - bal1m - d['Declared Borrowing Amount']
    f['soryo_kisei_breach'] = (f['soryo_kisei_headroom'] < 0).astype(int)
    f['debt_to_income_total'] = (bal1m + d['Declared Borrowing Amount']) / (inc_raw + 1.0)
    f['rent_to_income'] = d['Rent Burden'] / (inc_raw / 12.0 + 1.0)
    f['credit_limit_utilization'] = bal1m / (d['Desired Credit Limit'] + 1.0)
    f['repayment_velocity_m1_to_m3'] = d['Repayment Amount (Past 1 Month)'] / (d['Repayment Amount (Past 3 Months)'] + 1.0)
    inc = inc_raw.clip(lower=100000)
    r1 = d['Repayment Amount (Past 1 Month)']
    b1 = d['Additional Borrowing Amount (Past 1 Month)']
    f['repay_to_income_ann'] = r1 * 12.0 / inc
    f['borrow_to_income_ann'] = b1 * 12.0 / inc
    f['net_cashflow_to_inc'] = (b1 - r1) * 12.0 / inc
    f['legal_cap_utilization'] = bal1m / (inc / 3.0 + 1.0)
    f['severe_overleverage'] = (f['legal_cap_utilization'] > 0.95).astype(int)
    f['delinq_x_overleverage'] = f['delinq_1m'] * f['severe_overleverage']
    f['delinq_x_unverified_inc'] = f['delinq_1m'] * f['unverified_inc_surge']
    f['delinq_x_neg_work'] = f['delinq_1m'] * (d['Work Experience (months)'] < 0).astype(int)
    f['delinq_momentum'] = f['delinq_2m'] - f['delinq_1m']
    return f

def strict_deterioration_features(d):
    f = pd.DataFrame(index=d.index)
    repay_window_cols = [f'Repayment Amount (Past {i} Month{"s" if i > 1 else ""})' for i in range(1, 7)]
    repay_arr = d[repay_window_cols].to_numpy(dtype=np.float32)
    repay_mean = np.mean(repay_arr, axis=1)
    repay_std = np.std(repay_arr, axis=1)
    f['repay_volatility_cv'] = (repay_std / (repay_mean + 1.0)).astype(np.float32)
    hist_median = np.median(repay_arr[:, 1:], axis=1)
    f['repay_ratio_m1_to_hist'] = (d['Repayment Amount (Past 1 Month)'] / (hist_median + 1.0)).astype(np.float32)
    f['repay_dropped_to_zero'] = (
        (d['Repayment Amount (Past 1 Month)'] == 0) &
        (d['Repayment Count (Past 1 Month)'] == 0) &
        (hist_median > 0)
    ).astype(np.int32)
    return f

# Raw columns excluding Outstanding Loan Balance
EXCLUDE_COLS = ['ID', TARGET, 'Outstanding Loan Balance']

def assemble_strict_features(df):
    d = df.merge(cu2, on='ID', how='left').merge(aux, on='ID', how='left')
    raw_cols = [c for c in d.columns if c not in EXCLUDE_COLS]
    base = pd.concat([d[raw_cols], build_strict_base_features(d)], axis=1)
    parts = [base, strict_deepak_block(base), strict_deterioration_features(base)]
    return pd.concat(parts, axis=1)

X = assemble_strict_features(tr)
Xt = assemble_strict_features(te)[X.columns]
X = X.replace([np.inf, -np.inf], np.nan)
Xt = Xt.replace([np.inf, -np.inf], np.nan)

CAT_COLS = [
    'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
    'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
    'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag', 'Income Proof Submitted'
]
for c in CAT_COLS:
    X[c] = X[c].fillna(-1).astype(int)
    Xt[c] = Xt[c].fillna(-1).astype(int)

print(f"  ✓ Strict Feature Matrix: {X.shape[1]} Columns | Test: {Xt.shape[1]} Columns")

# 4. Nested Target Encoding
TE_PAIRS = [
    ('Occupation Category', 'Industry Category'),
    ('Application Channel', 'Employment Type Category'),
    ('Residence Type', 'Residence Ownership Status'),
    ('Company Size Category', 'Industry Category'),
    ('app_Insurance Type', 'Insurance Type'),
    ('app_Company Size Category', 'Company Size Category'),
    ('Employment Type Category', 'Company Size Category'),
    ('Occupation Category', 'Employment Type Category')
]
TE_SINGLES = [c for c in CAT_COLS if c not in ('Auto-Debit Flag', 'Income Proof Submitted')]

def _keys(df):
    k = {f'te_{a}__{b}': df[a].astype(str) + '|' + df[b].astype(str) for a, b in TE_PAIRS}
    k.update({f'te_{c}': df[c].astype(str) for c in TE_SINGLES})
    return pd.DataFrame(k, index=df.index)

def target_encode(Ka_tr, ya_tr, Kb_val, Kt_all, m_smooth=30.0, inner=5, seed=0):
    prior = ya_tr.mean()
    enc_a = pd.DataFrame(index=Ka_tr.index, columns=Ka_tr.columns, dtype=float)
    for ia, ib in StratifiedKFold(inner, shuffle=True, random_state=seed).split(Ka_tr, ya_tr):
        for col in Ka_tr.columns:
            g = pd.DataFrame({'k': Ka_tr[col].iloc[ia].values, 'y': ya_tr[ia]}).groupby('k').y.agg(['sum', 'count'])
            s = (g['sum'] + m_smooth * prior) / (g['count'] + m_smooth)
            enc_a.iloc[ib, enc_a.columns.get_loc(col)] = Ka_tr[col].iloc[ib].map(s).fillna(prior).values
    enc_b = pd.DataFrame(index=Kb_val.index)
    enc_t = pd.DataFrame(index=Kt_all.index)
    for col in Ka_tr.columns:
        g = pd.DataFrame({'k': Ka_tr[col].values, 'y': ya_tr}).groupby('k').y.agg(['sum', 'count'])
        s = (g['sum'] + m_smooth * prior) / (g['count'] + m_smooth)
        enc_b[col] = Kb_val[col].map(s).fillna(prior).values
        enc_t[col] = Kt_all[col].map(s).fillna(prior).values
    return enc_a.astype(float), enc_b, enc_t

# 5. Multi-Seed Training (10 Folds x 5 Seeds = 50 Models)
N_FOLDS = 10
SEEDS = [100, 101, 102, 103, 104]
N_SEEDS = len(SEEDS)

print(f"\n[Step 4/5] Training 50 Strict Month-12 LightGBM Models ({N_FOLDS} Folds x {N_SEEDS} Seeds)...")

oof_all_seeds = np.zeros(N_TRAIN, dtype=np.float32)
test_all_seeds = np.zeros(N_TEST, dtype=np.float32)

seed_aucs = []
seed_praucs = []

lgb_params = dict(
    learning_rate=0.025,
    num_leaves=40,
    max_depth=7,
    min_child_samples=80,
    colsample_bytree=0.5,
    reg_lambda=2.0,
    subsample=0.8,
    subsample_freq=1,
    n_estimators=3000,
    verbose=-1,
    n_jobs=CPU
)

Kt = _keys(Xt)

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
        
        Ka = _keys(Xa)
        Kb = _keys(Xb)
        
        ea, eb, et = target_encode(Ka, ya, Kb, Kt, seed=seed)
        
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
    print(f"  * Seed {seed_idx+1}/{N_SEEDS} (Seed={seed:<3}) | Strict OOF ROC-AUC: {s_auc:.5f} | PR-AUC: {s_prauc:.5f} | Time: {time.time()-t_seed:.1f}s")

final_oof_auc = roc_auc_score(y, oof_all_seeds)
final_oof_prauc = average_precision_score(y, oof_all_seeds)

print("\n" + "=" * 90)
print(f"★ STRICT MONTH-12 OVERALL 50-MODEL OOF ROC-AUC: {final_oof_auc:.5f} (Seed Mean: {np.mean(seed_aucs):.5f} ± {np.std(seed_aucs):.5f})")
print(f"★ STRICT MONTH-12 OVERALL PR-AUC:               {final_oof_prauc:.5f}")
print("=" * 90)

# Calibration & Export
print("\n[Step 5/5] Quantile Calibration & Saving Strict Submission...")
ranks = rankdata(test_all_seeds) / N_TEST
ref_sorted = np.sort(oof_all_seeds)
calibrated_test_preds = np.interp(ranks, np.linspace(0, 1, len(ref_sorted)), ref_sorted)

oof_df = pd.DataFrame({
    'ID': train_ids,
    'true_target': y,
    'oof_pred_raw': oof_all_seeds,
    'oof_pred_calibrated': np.interp(rankdata(oof_all_seeds) / N_TRAIN, np.linspace(0, 1, len(ref_sorted)), ref_sorted)
})
oof_path = os.path.join(RUNS_DIR, f"oof_strict_month12_champion_10f5s_auc_{final_oof_auc:.5f}.csv")
oof_df.to_csv(oof_path, index=False)
print(f"✓ Saved OOF Predictions: {oof_path}")

sub_path = os.path.join(SUBS_DIR, "sub_strict_month12_championship.csv")
sub_df = pd.DataFrame({'ID': test_ids, TARGET: calibrated_test_preds})
sub_df.to_csv(sub_path, index=False)
print(f"✓ Saved Strict Month-12 Submission: {sub_path}")

total_elapsed = time.time() - t_start
print(f"\n★ STRICT MONTH-12 CHAMPION COMPLETED IN {total_elapsed/60:.2f} MINUTES!")
