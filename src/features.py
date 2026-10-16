"""
Unified Feature Engineering Module.
Combines:
  1. Decoded origination date from ID (doy, dom, dow, month, seq)
  2. Window vs balance timing misalignment & post-reference activity
  3. De-cumulation of cumulative borrowing & repayment series (M1-M6)
  4. Flat-balance arrears (zero principal repaid/drawn while balance > 0)
  5. Delinquency run metrics & unified missed timeline
  6. Empirical minimum-payment tiers & underpayment flags
  7. Inferred credit limits, headroom, and limit saturation
  8. Balance trajectories, slopes, and volatility
  9. Interest rate reconciliation & implied APR
  10. Life transitions (divorce, insurance loss, employer size churn)
  11. Income verification dynamics & Sōryō Kisei statutory headroom
"""

import time
import numpy as np
import pandas as pd

OVERLAP_COLS = ['Marital Status', 'Insurance Type', 'Company Size Category']
T_COL = '24-Month Default Flag'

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

def calc_min_payment_tier(b: np.ndarray) -> np.ndarray:
    """Empirical Japanese moneylending minimum-payment tiers based on balance."""
    edges = [0, 100000, 200000, 400000, 500000, 700000, 1000000, 2000000, np.inf]
    pays = [4000, 8000, 11000, 13000, 18000, 26000, 30000, 40000]
    return np.select([(b > edges[i]) & (b <= edges[i + 1]) for i in range(8)], pays, default=0)

def extract_harsh_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts features derived from date decoding, flat-balance arrears, and tiers."""
    F = {}

    # 1. Date decoded from ID
    doy = df['ID'] // 10000 - 21184
    date = pd.Timestamp('2017-12-31') + pd.to_timedelta(doy, unit='D')
    F['orig_doy'] = doy.astype(np.float32)
    F['orig_dom'] = date.dt.day.astype(np.float32)
    F['orig_dow'] = date.dt.dayofweek.astype(np.float32)
    F['orig_month'] = date.dt.month.astype(np.float32)
    F['orig_seq'] = (df['ID'] % 10000).astype(np.float32)
    dom = F['orig_dom'].to_numpy(float)

    # 2. Monthly increments
    ba = calc_monthly_increments(df, BA_COLS)
    bc = calc_monthly_increments(df, BC_COLS)
    ra = calc_monthly_increments(df, RA_COLS)
    rc = calc_monthly_increments(df, RC_COLS)

    for m in range(6):
        F[f'borrow_amt_m{m+1}'] = ba[:, m].astype(np.float32)
        F[f'borrow_cnt_m{m+1}'] = bc[:, m].astype(np.float32)
        F[f'repay_amt_m{m+1}'] = ra[:, m].astype(np.float32)
        F[f'repay_cnt_m{m+1}'] = rc[:, m].astype(np.float32)

    bal = df[BAL_COLS].to_numpy(float)
    dB = bal[:, :-1] - bal[:, 1:]

    # 3. Flat balance arrears (balance = principal only; unchanged => zero repaid, zero drawn)
    flat = (dB == 0) & (bal[:, 1:] > 0)
    for k in range(6):
        F[f'flat_k{k}'] = flat[:, k].astype(np.int32)
        F[f'dBrel_k{k}'] = (dB[:, k] / np.where(bal[:, k + 1] > 0, bal[:, k + 1], np.nan)).astype(np.float32)

    run = np.zeros(len(df))
    alive = np.ones(len(df), bool)
    for k in range(6):
        alive &= flat[:, k]
        run += alive
    F['flat_run_recent'] = run.astype(np.float32)
    F['flat_total'] = flat.sum(1).astype(np.float32)

    zr = (ra == 0)
    F['norepay_m1_and_flat0'] = (zr[:, 0] & flat[:, 0]).astype(np.int32)
    run = np.zeros(len(df))
    alive = np.ones(len(df), bool)
    for m in range(6):
        alive &= zr[:, m]
        run += alive
    F['norepay_run_recent'] = run.astype(np.float32)
    F['norepay_total'] = zr.sum(1).astype(np.float32)

    longest = np.zeros(len(df))
    cur = np.zeros(len(df))
    for m in range(6):
        cur = np.where(zr[:, m], cur + 1, 0)
        longest = np.maximum(longest, cur)
    F['norepay_longest'] = longest.astype(np.float32)

    # 4. Post-reference days and timing misalignment
    month_end_days = (date + pd.offsets.MonthEnd(0)).dt.day.to_numpy()
    F['post_ref_days'] = (month_end_days - dom).astype(np.float32)
    vis = np.clip(dom / month_end_days, 0, 1)
    post = dB[:, 0] - vis * (ba[:, 0] - ra[:, 0])
    F['post_ref_netflow_est'] = post.astype(np.float32)
    F['post_ref_netflow_rel'] = (post / np.where(bal[:, 1] > 0, bal[:, 1], np.nan)).astype(np.float32)
    F['post_ref_norepay'] = (((dB[:, 0] >= 0) & (ba[:, 0] == 0)).astype(int) * F['post_ref_days']).astype(np.float32)
    F['flat0_x_postdays'] = (flat[:, 0].astype(int) * F['post_ref_days']).astype(np.float32)

    # Unified missed timeline
    miss = np.column_stack([flat[:, 0]] + [zr[:, m] & (dB[:, m + 1] >= 0) for m in range(5)])
    run = np.zeros(len(df))
    alive = np.ones(len(df), bool)
    for k in range(6):
        alive &= miss[:, k]
        run += alive
    F['missed_run_unified'] = run.astype(np.float32)
    F['missed_total_unified'] = miss.sum(1).astype(np.float32)
    F['missed_last3_unified'] = miss[:, :3].sum(1).astype(np.float32)

    # 5. Interest reconciliation
    a_weight = np.clip(1 - (dom - 1) / 30, 0, 1)
    flow = ba - ra
    resid = [dB[:, k] - (a_weight * flow[:, k - 1] + (1 - a_weight) * flow[:, k]) for k in range(1, 6)]
    resid_mat = np.column_stack(resid)
    avgb = bal[:, 1:6].mean(1)
    F['interest_implied_5m'] = resid_mat.sum(1).astype(np.float32)
    F['rate_implied'] = (resid_mat.sum(1) / np.where(avgb > 0, avgb * 5 / 12, np.nan)).astype(np.float32)
    F['interest_6m_naive'] = (dB[:, :6].sum(1) - (ba.sum(1) - ra.sum(1))).astype(np.float32)

    # 6. Minimum payment behavior
    for m, k in [(0, 1), (1, 2), (2, 3)]:
        mp = calc_min_payment_tier(bal[:, k + 1] if k + 1 < 7 else bal[:, k])
        F[f'pay_to_min_m{m+1}'] = (ra[:, m] / np.where(mp > 0, mp, np.nan)).astype(np.float32)
    mp_all = np.column_stack([calc_min_payment_tier(bal[:, min(m + 1, 6)]) for m in range(6)])
    F['months_below_min'] = ((ra < mp_all) & (mp_all > 0)).sum(1).astype(np.float32)
    F['months_at_min'] = ((ra == mp_all) & (mp_all > 0)).sum(1).astype(np.float32)
    F['pay_rate_6m'] = (ra.sum(1) / np.where(avgb > 0, avgb, np.nan)).astype(np.float32)

    # 7. Inferred credit limits
    mx = bal.max(1)
    F['bal_max'] = mx.astype(np.float32)
    lims = np.array([100000, 300000, 500000, 800000, 1000000, 1500000, 2000000, 3000000, 5000000, 1e9])
    lim = lims[np.searchsorted(lims, mx, side='left').clip(0, len(lims) - 1)]
    F['limit_inferred'] = lim.astype(np.float32)
    F['util_inferred'] = (bal[:, 0] / lim).astype(np.float32)
    F['headroom'] = (lim - bal[:, 0]).astype(np.float32)
    F['at_limit'] = ((mx > 0.97 * lim) & (mx <= lim)).astype(np.int32)
    F['bal_round_10k'] = (bal[:, 0] % 10000 == 0).astype(np.int32)

    # 8. Trajectory
    F['bal_slope'] = np.polyfit(np.arange(7), bal[:, ::-1].T, 1)[0].astype(np.float32)
    F['bal_std'] = bal.std(1).astype(np.float32)
    F['bal_min'] = bal.min(1).astype(np.float32)
    F['bal_chg_6m_rel'] = ((bal[:, 0] - bal[:, 6]) / np.where(bal[:, 6] > 0, bal[:, 6], np.nan)).astype(np.float32)
    F['borrow_to_repay_6m'] = (ba.sum(1) / (ra.sum(1) + 1000)).astype(np.float32)

    return pd.DataFrame(F, index=df.index)

def extract_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extracts domain-specific features (delinquency flags, transitions, Sōryō Kisei)."""
    F = {}
    has_bal = (df['Outstanding Loan Balance'] > 0).astype(int)

    # Delinquency flags
    F['delinq_1m'] = ((has_bal == 1) & (df['Repayment Count (Past 1 Month)'] == 0)).astype(np.int32)
    F['delinq_2m'] = ((has_bal == 1) & (df['Repayment Count (Past 2 Months)'] == 0)).astype(np.int32)
    F['delinq_3m'] = ((has_bal == 1) & (df['Repayment Count (Past 3 Months)'] == 0)).astype(np.int32)
    F['ever_delinq_6m'] = ((has_bal == 1) & (df['Repayment Count (Past 6 Months)'] < 6)).astype(np.int32)

    # Negative work experience
    we = df['Work Experience (months)']
    F['is_negative_work_experience'] = (we < 0).astype(np.int32)
    F['work_experience_non_negative'] = we.clip(lower=0).astype(np.float32)

    # Transitions (using app_ prefix for t0 attributes)
    F['divorce_flag'] = ((df['app_Marital Status'] == 2) & (df['Marital Status'] == 1)).astype(np.int32)
    F['got_married_flag'] = ((df['app_Marital Status'] == 1) & (df['Marital Status'] == 2)).astype(np.int32)
    F['lost_corp_ins'] = ((df['app_Insurance Type'] == 1) & (df['Insurance Type'].isin([3, 4]))).astype(np.int32)
    F['gained_corp_ins'] = ((df['app_Insurance Type'] != 1) & (df['Insurance Type'] == 1)).astype(np.int32)
    F['employer_churn'] = (df['app_Company Size Category'] != df['Company Size Category']).astype(np.int32)
    F['employer_downsized'] = (df['Company Size Category'] > df['app_Company Size Category']).astype(np.int32)

    # Income verification dynamics
    inc_diff = df['Total Annual Income'] - df['Declared Annual Income']
    F['income_diff'] = inc_diff.astype(np.float32)
    F['unverified_inc_surge'] = ((df['Income Proof Submitted'] == 0) & (inc_diff > 50000)).astype(np.int32)
    F['unverified_inc_drop'] = ((df['Income Proof Submitted'] == 0) & (inc_diff < -50000)).astype(np.int32)

    # Sōryō Kisei statutory debt headroom & burden ratios
    F['soryo_kisei_headroom'] = (df['Total Annual Income'] / 3.0 - df['Outstanding Loan Balance'] - df['Declared Borrowing Amount']).astype(np.float32)
    F['soryo_kisei_breach'] = (F['soryo_kisei_headroom'] < 0).astype(np.int32)
    F['debt_to_income_total'] = ((df['Outstanding Loan Balance'] + df['Declared Borrowing Amount']) / (df['Total Annual Income'] + 1.0)).astype(np.float32)
    F['rent_to_income'] = (df['Rent Burden'] / (df['Total Annual Income'] / 12.0 + 1.0)).astype(np.float32)
    F['credit_limit_utilization'] = (df['Outstanding Loan Balance'] / (df['Desired Credit Limit'] + 1.0)).astype(np.float32)

    # Cashflow velocity
    F['repayment_velocity_m1_to_m3'] = (df['Repayment Amount (Past 1 Month)'] / (df['Repayment Amount (Past 3 Months)'] + 1.0)).astype(np.float32)
    F['net_cash_flow_m1'] = (df['Additional Borrowing Amount (Past 1 Month)'] - df['Repayment Amount (Past 1 Month)']).astype(np.float32)
    F['net_cash_flow_6m'] = (df['Additional Borrowing Amount (Past 6 Months)'] - df['Repayment Amount (Past 6 Months)']).astype(np.float32)

    return pd.DataFrame(F, index=df.index)

def build_unified_features(df_snapshot: pd.DataFrame, cust: pd.DataFrame, aux_df: pd.DataFrame = None) -> tuple:
    """
    Merges df_snapshot (train or test at t=12) with customers.csv (t=0) and optional aux_df.
    Computes all engineered feature suites and returns clean (X, ids).
    """
    cust_prefixed = cust.rename(columns={c: 'app_' + c for c in OVERLAP_COLS}).drop(columns=['12-Month Default Flag'], errors='ignore')
    
    d = df_snapshot.merge(cust_prefixed, on='ID', how='left')
    if aux_df is not None:
        d = d.merge(aux_df, on='ID', how='left')

    E = extract_harsh_features(d)
    D = extract_domain_features(d)

    raw_cols = [c for c in d.columns if c not in ('ID', T_COL) and c not in E.columns and c not in D.columns]
    X = pd.concat([d[raw_cols], E, D], axis=1)

    return X, d['ID']
