"""
=====================================================================================
AIFUL CREDIT DEFAULT: ENHANCED TARGET-ENCODED LIGHTGBM (TE-LGB) PIPELINE
=====================================================================================
Integrates the proven 0.77006 Public LB recipe from Harsh with Deepak's validated
repayment volatility features on the remote 28-vCPU compute node.

Core Innovations:
1. Stage-1 Auxiliary Model on customers.csv (180k cohort) -> aux_def12_v2 + aux_closed
2. Calendar Reconstruction & Month-13 Timing Misalignment Correction (post_ref_netflow_est)
3. Personal-Baseline Month-13 Relative Decline (m13_dec_to_med, m13_stalled)
4. Deepak Domain Overleverage Block (Soryo-Kisei cap headroom, delinquency momentum)
5. Validated Repayment Volatility Features (repay_volatility_cv, repay_ratio_m1_to_hist, repay_dropped_to_zero)
6. Nested 5-Fold Bayesian Target Encoding (m=30) on 8 High-Order Categorical Pairs
7. 10 Stratified Folds x 5 Diverse Random Seeds with FOLD_PER_SEED = True (50 models)
=====================================================================================
"""

import os
import sys
import time
import json
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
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
print("AIFUL CREDIT DEFAULT: ENHANCED TARGET-ENCODED LIGHTGBM (TE-LGB)")
print("Platform: Remote 28-vCPU Node | 10 Folds x 5 Seeds (50 Models) | 24 OpenMP Threads")
print("Target: 0.77006+ Public LB Champion Architecture")
print("=" * 90)

t_start = time.time()

# -----------------------------------------------------------------------------
# 1. Load Data
# -----------------------------------------------------------------------------
print("\n[Step 1/6] Loading Primary and Auxiliary Datasets...")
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

print(f"  ✓ Train Portfolio: {N_TRAIN:,} rows | Baseline Default Rate: {y.mean()*100:.2f}%")
print(f"  ✓ Test Cohort:    {N_TEST:,} rows")
print(f"  ✓ Full Cohort:    {len(cu):,} rows in customers.csv")

# -----------------------------------------------------------------------------
# 2. Stage-1 Auxiliary Model on customers.csv
# -----------------------------------------------------------------------------
print("\n[Step 2/6] Training Stage-1 Auxiliary Model on 180k Customer Cohort (aux_def12_v2)...")
APP_COLS = [c for c in cu.columns if c not in ('ID', '12-Month Default Flag')]
y12 = cu['12-Month Default Flag']
closed = (~cu.ID.isin(tr.ID) & ~cu.ID.isin(te.ID) & y12.eq(0)).astype(int)

aux = cu[['ID']].copy()

# A. Fast baseline aux_def12 and aux_closed
for name, y_aux in [('aux_def12', y12), ('aux_closed', closed)]:
    o = np.zeros(len(cu), dtype=np.float32)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(cu, y_aux):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=CPU)
        m.fit(cu[APP_COLS].iloc[a], y_aux.iloc[a])
        o[b] = m.predict_proba(cu[APP_COLS].iloc[b])[:, 1]
    aux[name] = o

# B. Early-stopped aux_def12_v2 (stronger representation)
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
print(f"  ✓ Generated aux_def12_v2 (Mean: {aux['aux_def12_v2'].mean():.4f}) & aux_closed")

# Merge customers onto train/test
OVERLAP = ['Marital Status', 'Insurance Type', 'Company Size Category']
cu2 = cu.rename(columns={c: 'app_' + c for c in OVERLAP}).drop(columns='12-Month Default Flag')

# -----------------------------------------------------------------------------
# 3. Core Feature Engineering & Domain Blocks
# -----------------------------------------------------------------------------
print("\n[Step 3/6] Constructing Core Feature Set, Timing Decomposition & Deterioration Signals...")

def W(fam, met):
    return [f'{fam} {met} (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]

BAL_COLS = ['Outstanding Loan Balance'] + [f'Balance {m} Month{"s" if m > 1 else ""} Ago' for m in range(1, 7)]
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

def build_base_features(df):
    F = {}
    doy = df.ID // 10000 - 21184
    date = pd.Timestamp('2017-12-31') + pd.to_timedelta(doy, unit='D')
    F['orig_doy'] = doy
    F['orig_dom'] = date.dt.day
    F['orig_dow'] = date.dt.dayofweek
    F['orig_month'] = date.dt.month
    F['orig_seq'] = df.ID % 10000
    dom = F['orig_dom'].to_numpy(float)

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
    for k in range(6):
        F[f'flat_k{k}'] = flat[:, k].astype(int)
        F[f'dBrel_k{k}'] = dB[:, k] / np.where(bal[:, k + 1] > 0, bal[:, k + 1], np.nan)

    run = np.zeros(len(df))
    alive = np.ones(len(df), bool)
    for k in range(6):
        alive &= flat[:, k]
        run += alive
    F['flat_run_recent'] = run
    F['flat_total'] = flat.sum(1)

    zr = (ra == 0)
    F['norepay_m1_and_flat0'] = (zr[:, 0] & flat[:, 0]).astype(int)

    run = np.zeros(len(df))
    alive = np.ones(len(df), bool)
    for m in range(6):
        alive &= zr[:, m]
        run += alive
    F['norepay_run_recent'] = run
    F['norepay_total'] = zr.sum(1)

    # Calendar timing decomposition
    F['post_ref_days'] = (date + pd.offsets.MonthEnd(0)).dt.day.to_numpy() - dom
    ndays = (date + pd.offsets.MonthEnd(0)).dt.day.to_numpy()
    vis = np.clip(dom / ndays, 0, 1)
    post = dB[:, 0] - vis * (ba[:, 0] - ra[:, 0])
    F['post_ref_netflow_est'] = post
    F['post_ref_netflow_rel'] = post / np.where(bal[:, 1] > 0, bal[:, 1], np.nan)
    F['post_ref_norepay'] = ((dB[:, 0] >= 0) & (ba[:, 0] == 0)).astype(int) * F['post_ref_days']
    F['flat0_x_postdays'] = flat[:, 0].astype(int) * F['post_ref_days']

    miss = np.column_stack([flat[:, 0]] + [zr[:, m] & (dB[:, m + 1] >= 0) for m in range(5)])
    run = np.zeros(len(df))
    alive = np.ones(len(df), bool)
    for k in range(6):
        alive &= miss[:, k]
        run += alive
    F['missed_run_unified'] = run
    F['missed_total_unified'] = miss.sum(1)
    F['missed_last3_unified'] = miss[:, :3].sum(1)

    # Implied interest & statutory rates
    rate = np.where(bal[:, 1] <= 100000, 0.20, np.where(bal[:, 1] <= 1000000, 0.18, 0.15)) / 12.0
    intr = rate[:, None] * bal[:, 1:] * (ra > 0)
    p = (ba - ra) + intr
    E = np.zeros((len(df), 7))
    Lt = np.zeros((len(df), 7))
    E[:, 6] = vis * p[:, 5]
    Lt[:, 6] = p[:, 5] - E[:, 6]
    for k in range(5, 0, -1):
        Lt[:, k] = dB[:, k] - E[:, k + 1]
        E[:, k] = p[:, k - 1] - Lt[:, k]
    L0 = dB[:, 0] - E[:, 1]
    F['m13_flow_chain'] = L0
    F['m13_flow_chain_rel'] = L0 / np.where(bal[:, 1] > 0, bal[:, 1], np.nan)
    F['m13_no_paydown'] = ((L0 >= -0.002 * bal[:, 1]) & (bal[:, 1] > 0)).astype(int)

    # Min-pay behavior
    for m, k in [(0, 1), (1, 2), (2, 3)]:
        mp = min_pay(bal[:, k + 1] if k + 1 < 7 else bal[:, k])
        F[f'pay_to_min_m{m+1}'] = ra[:, m] / np.where(mp > 0, mp, np.nan)
    mp_all = np.column_stack([min_pay(bal[:, min(m + 1, 6)]) for m in range(6)])
    F['months_below_min'] = ((ra < mp_all) & (mp_all > 0)).sum(1)
    F['months_at_min'] = ((ra == mp_all) & (mp_all > 0)).sum(1)

    # Inferred limit & headroom
    mx = bal.max(1)
    F['bal_max'] = mx
    lims = np.array([100000, 300000, 500000, 800000, 1000000, 1500000, 2000000, 3000000, 5000000, 1e9])
    lim = lims[np.searchsorted(lims, mx, side='left').clip(0, len(lims) - 1)]
    F['limit_inferred'] = lim
    F['util_inferred'] = bal[:, 0] / lim
    F['headroom'] = lim - bal[:, 0]
    F['at_limit'] = ((mx > 0.97 * lim) & (mx <= lim)).astype(int)
    F['bal_round_10k'] = (bal[:, 0] % 10000 == 0).astype(int)

    # Balance trajectory
    F['bal_slope'] = np.polyfit(np.arange(7), bal[:, ::-1].T, 1)[0]
    F['bal_std'] = bal.std(1)
    F['bal_min'] = bal.min(1)
    F['bal_chg_6m_rel'] = (bal[:, 0] - bal[:, 6]) / np.where(bal[:, 6] > 0, bal[:, 6], np.nan)
    F['borrow_to_repay_6m'] = ba.sum(1) / (ra.sum(1) + 1000)

    # Overlaps & ratios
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

def deepak_block(d):
    f = pd.DataFrame(index=d.index)
    bal = d['Outstanding Loan Balance']
    inc_raw = d['Total Annual Income']
    f['delinq_1m'] = ((bal > 0) & (d['Repayment Count (Past 1 Month)'] == 0)).astype(int)
    f['delinq_2m'] = ((bal > 0) & (d['Repayment Count (Past 2 Months)'] == 0)).astype(int)
    f['delinq_3m'] = ((bal > 0) & (d['Repayment Count (Past 3 Months)'] == 0)).astype(int)
    f['ever_delinq_6m'] = ((bal > 0) & (d['Repayment Count (Past 6 Months)'] < 6)).astype(int)
    f['divorce_flag'] = ((d['app_Marital Status'] == 2) & (d['Marital Status'] == 1)).astype(int)
    f['lost_corp_ins'] = ((d['app_Insurance Type'] == 1) & d['Insurance Type'].isin([3, 4])).astype(int)
    f['employer_churn'] = (d['app_Company Size Category'] != d['Company Size Category']).astype(int)
    inc_diff = inc_raw - d['Declared Annual Income']
    f['income_diff'] = inc_diff
    f['unverified_inc_surge'] = ((d['Income Proof Submitted'] == 0) & (inc_diff > 50000)).astype(int)
    f['soryo_kisei_headroom'] = inc_raw / 3.0 - bal - d['Declared Borrowing Amount']
    f['soryo_kisei_breach'] = (f['soryo_kisei_headroom'] < 0).astype(int)
    f['debt_to_income_total'] = (bal + d['Declared Borrowing Amount']) / (inc_raw + 1.0)
    f['rent_to_income'] = d['Rent Burden'] / (inc_raw / 12.0 + 1.0)
    f['credit_limit_utilization'] = bal / (d['Desired Credit Limit'] + 1.0)
    f['repayment_velocity_m1_to_m3'] = d['Repayment Amount (Past 1 Month)'] / (d['Repayment Amount (Past 3 Months)'] + 1.0)
    dom = d['orig_dom']
    inc = inc_raw.clip(lower=100000)
    r1 = d['Repayment Amount (Past 1 Month)']
    b1 = d['Additional Borrowing Amount (Past 1 Month)']
    f['dist_to_payday'] = (dom - 25).abs()
    f['is_month_end_app'] = (dom >= 24).astype(int)
    f['repay_to_income_ann'] = r1 * 12.0 / inc
    f['borrow_to_income_ann'] = b1 * 12.0 / inc
    f['net_cashflow_to_inc'] = (b1 - r1) * 12.0 / inc
    f['legal_cap_utilization'] = bal / (inc / 3.0 + 1.0)
    f['severe_overleverage'] = (f['legal_cap_utilization'] > 0.95).astype(int)
    f['delinq_x_overleverage'] = f['delinq_1m'] * f['severe_overleverage']
    f['delinq_x_unverified_inc'] = f['delinq_1m'] * f['unverified_inc_surge']
    f['delinq_x_neg_work'] = f['delinq_1m'] * (d['Work Experience (months)'] < 0).astype(int)
    f['delinq_momentum'] = f['delinq_2m'] - f['delinq_1m']
    f['flat_x_breach'] = d['flat_run_recent'] * f['soryo_kisei_breach']
    return f

def personal_baseline(d):
    B = d[BAL_COLS].to_numpy(float)[:, ::-1]
    dec = B[:, :-1] - B[:, 1:]
    hist = dec[:, :-1]
    med = np.median(hist, 1)
    mean = hist.mean(1)
    r = dec[:, -1] / np.where(np.abs(med) < 1, np.nan, med)
    ra = monthly(d, RA_COLS)
    pos = ra > 0
    with np.errstate(all='ignore'):
        F = {
            'm13_dec_to_med': r,
            'm13_dec_minus_mean': dec[:, -1] - mean,
            'm13_stalled': ((r > -0.5) & (r <= 0.05) & (med > 0)).astype(int),
            'm13_dec_rank_in_hist': (hist < dec[:, [-1]]).sum(1),
            'dec_regular_cv': hist.std(1) / np.maximum(np.abs(mean), 1),
            'repay_last_below_prev_min': (pos[:, 0] & (ra[:, 0] < np.where(pos[:, 1:], ra[:, 1:], np.inf).min(1))).astype(int)
        }
    return pd.DataFrame(F, index=d.index)

def validated_deterioration_features(d):
    """Deepak's validated repayment volatility and deterioration features from ablation suite."""
    f = pd.DataFrame(index=d.index)
    repay_window_cols = [f'Repayment Amount (Past {i} Month{"s" if i > 1 else ""})' for i in range(1, 7)]
    repay_arr = d[repay_window_cols].to_numpy(dtype=np.float32)

    # 1. Repayment Volatility CV (+0.00079 AUC lift in ablation)
    repay_mean = np.mean(repay_arr, axis=1)
    repay_std = np.std(repay_arr, axis=1)
    f['repay_volatility_cv'] = (repay_std / (repay_mean + 1.0)).astype(np.float32)

    # 2. Ratio of Month 1 to Historical Median (+0.00059 AUC lift in ablation)
    hist_median = np.median(repay_arr[:, 1:], axis=1)
    f['repay_ratio_m1_to_hist'] = (d['Repayment Amount (Past 1 Month)'] / (hist_median + 1.0)).astype(np.float32)

    # 3. Sudden Repayment Cessation Flag (24.05% default rate vs 8.27% base)
    f['repay_dropped_to_zero'] = (
        (d['Repayment Amount (Past 1 Month)'] == 0) &
        (d['Repayment Count (Past 1 Month)'] == 0) &
        (hist_median > 0)
    ).astype(np.int32)

    return f

def assemble_features(df):
    d = df.merge(cu2, on='ID', how='left').merge(aux, on='ID', how='left')
    base = pd.concat([d[[c for c in d.columns if c not in ('ID', TARGET)]], build_base_features(d)], axis=1)
    parts = [base, deepak_block(base), personal_baseline(base), validated_deterioration_features(base)]
    return pd.concat(parts, axis=1)

X = assemble_features(tr)
Xt = assemble_features(te)[X.columns]
X = X.replace([np.inf, -np.inf], np.nan)
Xt = Xt.replace([np.inf, -np.inf], np.nan)
assert X.columns.is_unique

CAT_COLS = [
    'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
    'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
    'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag', 'Income Proof Submitted'
]
for c in CAT_COLS:
    X[c] = X[c].fillna(-1).astype(int)
    Xt[c] = Xt[c].fillna(-1).astype(int)

print(f"  ✓ Full Feature Matrix Assembled: {X.shape[1]} Columns | Test: {Xt.shape[1]} Columns")

# -----------------------------------------------------------------------------
# 4. Nested Out-of-Fold Bayesian Target Encoding
# -----------------------------------------------------------------------------
print("\n[Step 4/6] Setting Up Nested Out-of-Fold Target Encoding (m=30 smoothing)...")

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

def target_encode(a, b, m_smooth=30.0, inner=5, seed=0):
    Ka, Kb, Kt = _keys(X.iloc[a]), _keys(X.iloc[b]), _keys(Xt)
    ya = y[a]
    prior = ya.mean()
    enc_a = pd.DataFrame(index=Ka.index, columns=Ka.columns, dtype=float)
    for ia, ib in StratifiedKFold(inner, shuffle=True, random_state=seed).split(Ka, ya):
        for col in Ka.columns:
            g = pd.DataFrame({'k': Ka[col].iloc[ia].values, 'y': ya[ia]}).groupby('k').y.agg(['sum', 'count'])
            s = (g['sum'] + m_smooth * prior) / (g['count'] + m_smooth)
            enc_a.iloc[ib, enc_a.columns.get_loc(col)] = Ka[col].iloc[ib].map(s).fillna(prior).values
    enc_b = pd.DataFrame(index=Kb.index)
    enc_t = pd.DataFrame(index=Kt.index)
    for col in Ka.columns:
        g = pd.DataFrame({'k': Ka[col].values, 'y': ya}).groupby('k').y.agg(['sum', 'count'])
        s = (g['sum'] + m_smooth * prior) / (g['count'] + m_smooth)
        enc_b[col] = Kb[col].map(s).fillna(prior).values
        enc_t[col] = Kt[col].map(s).fillna(prior).values
    return enc_a.astype(float), enc_b, enc_t

# -----------------------------------------------------------------------------
# 5. Multi-Seed Training (10 Folds x 5 Seeds = 50 Models)
# -----------------------------------------------------------------------------
N_FOLDS = 10
SEEDS = [100, 101, 102, 103, 104]
N_SEEDS = len(SEEDS)
TOTAL_MODELS = N_FOLDS * N_SEEDS

print(f"\n[Step 5/6] Training {TOTAL_MODELS} LightGBM Models ({N_FOLDS} Folds x {N_SEEDS} Seeds, FOLD_PER_SEED=True)...")

oof_all_seeds = np.zeros(N_TRAIN, dtype=np.float32)
test_all_seeds = np.zeros(N_TEST, dtype=np.float32)

seed_aucs = []
seed_praucs = []

lgb_params_base = dict(
    data_sample_strategy='goss',
    top_rate=0.2,
    other_rate=0.1,
    learning_rate=0.025,
    num_leaves=40,
    max_depth=7,
    min_child_samples=80,
    colsample_bytree=0.5,
    reg_lambda=2.0,
    subsample=1.0,
    subsample_freq=0,
    n_estimators=3000,
    verbose=-1,
    n_jobs=CPU
)

for seed_idx, seed in enumerate(SEEDS):
    t_seed = time.time()
    oof_seed = np.zeros(N_TRAIN, dtype=np.float32)
    test_seed = np.zeros(N_TEST, dtype=np.float32)
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y)):
        Xa, Xb = X.iloc[trn_idx], X.iloc[val_idx]
        ya, yb = y[trn_idx], y[val_idx]
        
        # Target encoding
        ea, eb, et = target_encode(trn_idx, val_idx, seed=seed)
        Xa = pd.concat([Xa, ea.set_index(Xa.index)], axis=1)
        Xb = pd.concat([Xb, eb.set_index(Xb.index)], axis=1)
        Xt_ = pd.concat([Xt, et.set_index(Xt.index)], axis=1)
        
        model = lgb.LGBMClassifier(**lgb_params_base, random_state=seed + fold)
        model.fit(
            Xa, ya,
            eval_set=[(Xb, yb)],
            eval_metric='auc',
            categorical_feature=CAT_COLS,
            callbacks=[lgb.early_stopping(150, verbose=False)]
        )
        
        val_pred = model.predict_proba(Xb)[:, 1]
        oof_seed[val_idx] = val_pred
        test_seed += model.predict_proba(Xt_)[:, 1] / N_FOLDS
        
    s_auc = roc_auc_score(y, oof_seed)
    s_prauc = average_precision_score(y, oof_seed)
    seed_aucs.append(s_auc)
    seed_praucs.append(s_prauc)
    
    oof_all_seeds += oof_seed / N_SEEDS
    test_all_seeds += test_seed / N_SEEDS
    
    np.save(os.path.join(RUNS_DIR, f"checkpoint_seed_{seed}_oof.npy"), oof_seed)
    np.save(os.path.join(RUNS_DIR, f"checkpoint_seed_{seed}_test.npy"), test_seed)
    print(f"  * Seed {seed_idx+1}/{N_SEEDS} (Seed={seed:<3}) | OOF ROC-AUC: {s_auc:.5f} | PR-AUC: {s_prauc:.5f} | Time: {time.time()-t_seed:.1f}s")

final_oof_auc = roc_auc_score(y, oof_all_seeds)
final_oof_prauc = average_precision_score(y, oof_all_seeds)
mean_seed_auc = np.mean(seed_aucs)
std_seed_auc = np.std(seed_aucs)

print("\n" + "=" * 90)
print(f"★ GOSS TE-LGB OVERALL 50-MODEL BLEND OOF ROC-AUC: {final_oof_auc:.5f} (Seed Mean: {mean_seed_auc:.5f} ± {std_seed_auc:.5f})")
print(f"★ GOSS TE-LGB OVERALL 50-MODEL BLEND OOF PR-AUC:  {final_oof_prauc:.5f}")
print("=" * 90)

# -----------------------------------------------------------------------------
# 6. Prior Calibration & Submissions
# -----------------------------------------------------------------------------
print("\n[Step 6/6] Calibrating Probabilities to 8.27% Portfolio Prior & Saving Deliverables...")

from scipy.stats import rankdata
ranks = rankdata(test_all_seeds) / N_TEST
ref_sorted = np.sort(oof_all_seeds)
calibrated_test_preds = np.interp(ranks, np.linspace(0, 1, len(ref_sorted)), ref_sorted)

print(f"  * Raw Test Prob Mean:        {test_all_seeds.mean():.5f}")
print(f"  * Calibrated Test Prob Mean: {calibrated_test_preds.mean():.5f} (Target Prior: ~0.0827)")
print(f"  * Calibrated Min / Max:      {calibrated_test_preds.min():.5f} / {calibrated_test_preds.max():.5f}")

# Save OOF
oof_df = pd.DataFrame({
    'ID': train_ids,
    'true_target': y,
    'oof_pred_raw': oof_all_seeds,
    'oof_pred_calibrated': np.interp(rankdata(oof_all_seeds) / N_TRAIN, np.linspace(0, 1, len(ref_sorted)), ref_sorted)
})
oof_out_path = os.path.join(RUNS_DIR, f"oof_te_lgb_goss_10f5s_auc_{final_oof_auc:.5f}.csv")
oof_df.to_csv(oof_out_path, index=False)
print(f"✓ Saved OOF Predictions: {oof_out_path}")

# Save Single-Model Submission
sub_fname = f"sub_te_lgb_goss_10f5s_auc_{final_oof_auc:.5f}.csv"
sub_out_path = os.path.join(SUBS_DIR, sub_fname)
sub_df = pd.DataFrame({'ID': test_ids, TARGET: calibrated_test_preds})
sub_df.to_csv(sub_out_path, index=False)
print(f"✓ Saved Single-Model Submission: {sub_out_path}")

total_elapsed = time.time() - t_start
print(f"\n★ PIPELINE COMPLETED SUCCESSFULLY IN {total_elapsed/60:.2f} MINUTES!")
