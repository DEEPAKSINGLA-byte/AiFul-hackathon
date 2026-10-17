"""
Feature engineering.

Feature groups (combined into named feature sets in config.FEATURE_SETS):
  unified                -> raw month-12 + application columns, plus
                            * decoded origination date from ID (doy, dom, dow, month, seq)
                            * de-cumulated monthly borrowing / repayment series (M1-M6)
                            * flat-balance arrears (unchanged balance => nothing repaid, nothing drawn)
                            * delinquency runs, post-reference (month-13) activity, unified missed timeline
                            * interest reconciliation, minimum-payment tiers, inferred credit limits
                            * balance trajectory, life/job transitions, income verification, Sōryō Kisei headroom
  interactions           -> payday distance, income ratios, delinquency multipliers (12 features)
  interactions_calendar  -> interactions + cyclical calendar + Japanese seasonality (25 features)
  post_eda               -> forensic features validated in the advanced EDA (sentinels, treadmill, implied interest)
"""

import time
import numpy as np
import pandas as pd

from .config import CAT_COLS, FEATURE_SETS, TARGET
from .data import merge_customers

BAL_COLS = ['Outstanding Loan Balance'] + [f'Balance {m} Month{"s" if m > 1 else ""} Ago' for m in range(1, 7)]


def window_cols(family: str, metric: str) -> list:
    return [f'{family} {metric} (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]


BA_COLS = window_cols('Additional Borrowing', 'Amount')
BC_COLS = window_cols('Additional Borrowing', 'Count')
RA_COLS = window_cols('Repayment', 'Amount')
RC_COLS = window_cols('Repayment', 'Count')


def monthly_increments(df: pd.DataFrame, cols: list) -> np.ndarray:
    """De-cumulates nested 'Past k Months' windows into single-month amounts M1..M6."""
    a = df[cols].to_numpy(float)
    return np.column_stack([a[:, 0]] + [a[:, i] - a[:, i - 1] for i in range(1, 6)])


def min_payment_tier(b: np.ndarray) -> np.ndarray:
    """Empirical Japanese consumer-lending minimum-payment tiers by balance."""
    edges = [0, 100000, 200000, 400000, 500000, 700000, 1000000, 2000000, np.inf]
    pays = [4000, 8000, 11000, 13000, 18000, 26000, 30000, 40000]
    return np.select([(b > edges[i]) & (b <= edges[i + 1]) for i in range(8)], pays, default=0)


def decode_dates(ids) -> pd.DatetimeIndex:
    """ID // 10000 - 21184 is the day of year of origination in 2018."""
    doy = np.asarray(ids) // 10000 - 21184
    return pd.DatetimeIndex(pd.Timestamp('2017-12-31') + pd.to_timedelta(doy, unit='D'))


# -----------------------------------------------------------------------------
# Group: unified
# -----------------------------------------------------------------------------
def behavioural_features(df: pd.DataFrame) -> pd.DataFrame:
    """Date decoding, flat-balance arrears, timing misalignment, interest, minimum payment, limits, trajectory."""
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
    ba = monthly_increments(df, BA_COLS)
    bc = monthly_increments(df, BC_COLS)
    ra = monthly_increments(df, RA_COLS)
    rc = monthly_increments(df, RC_COLS)
    for m in range(6):
        F[f'borrow_amt_m{m+1}'] = ba[:, m].astype(np.float32)
        F[f'borrow_cnt_m{m+1}'] = bc[:, m].astype(np.float32)
        F[f'repay_amt_m{m+1}'] = ra[:, m].astype(np.float32)
        F[f'repay_cnt_m{m+1}'] = rc[:, m].astype(np.float32)

    bal = df[BAL_COLS].to_numpy(float)
    dB = bal[:, :-1] - bal[:, 1:]

    # 3. Flat-balance arrears (balance is principal only; unchanged => zero repaid, zero drawn)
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

    # Unified missed-payment timeline
    miss = np.column_stack([flat[:, 0]] + [zr[:, m] & (dB[:, m + 1] >= 0) for m in range(5)])
    run = np.zeros(len(df))
    alive = np.ones(len(df), bool)
    for k in range(6):
        alive &= miss[:, k]
        run += alive
    F['missed_run_unified'] = run.astype(np.float32)
    F['missed_total_unified'] = miss.sum(1).astype(np.float32)
    F['missed_last3_unified'] = miss[:, :3].sum(1).astype(np.float32)

    # 5. Interest reconciliation (day-of-month weighted cash-flow windows)
    a_weight = np.clip(1 - (dom - 1) / 30, 0, 1)
    flow = ba - ra
    resid_mat = np.column_stack([dB[:, k] - (a_weight * flow[:, k - 1] + (1 - a_weight) * flow[:, k])
                                 for k in range(1, 6)])
    avgb = bal[:, 1:6].mean(1)
    F['interest_implied_5m'] = resid_mat.sum(1).astype(np.float32)
    F['rate_implied'] = (resid_mat.sum(1) / np.where(avgb > 0, avgb * 5 / 12, np.nan)).astype(np.float32)
    F['interest_6m_naive'] = (dB[:, :6].sum(1) - (ba.sum(1) - ra.sum(1))).astype(np.float32)

    # 6. Minimum-payment behaviour
    for m, k in [(0, 1), (1, 2), (2, 3)]:
        mp = min_payment_tier(bal[:, k + 1] if k + 1 < 7 else bal[:, k])
        F[f'pay_to_min_m{m+1}'] = (ra[:, m] / np.where(mp > 0, mp, np.nan)).astype(np.float32)
    mp_all = np.column_stack([min_payment_tier(bal[:, min(m + 1, 6)]) for m in range(6)])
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


def domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Delinquency flags, negative work experience, life transitions, income verification, Sōryō Kisei."""
    F = {}
    has_bal = (df['Outstanding Loan Balance'] > 0).astype(int)

    F['delinq_1m'] = ((has_bal == 1) & (df['Repayment Count (Past 1 Month)'] == 0)).astype(np.int32)
    F['delinq_2m'] = ((has_bal == 1) & (df['Repayment Count (Past 2 Months)'] == 0)).astype(np.int32)
    F['delinq_3m'] = ((has_bal == 1) & (df['Repayment Count (Past 3 Months)'] == 0)).astype(np.int32)
    F['ever_delinq_6m'] = ((has_bal == 1) & (df['Repayment Count (Past 6 Months)'] < 6)).astype(np.int32)

    we = df['Work Experience (months)']
    F['is_negative_work_experience'] = (we < 0).astype(np.int32)
    F['work_experience_non_negative'] = we.clip(lower=0).astype(np.float32)

    F['divorce_flag'] = ((df['app_Marital Status'] == 2) & (df['Marital Status'] == 1)).astype(np.int32)
    F['got_married_flag'] = ((df['app_Marital Status'] == 1) & (df['Marital Status'] == 2)).astype(np.int32)
    F['lost_corp_ins'] = ((df['app_Insurance Type'] == 1) & (df['Insurance Type'].isin([3, 4]))).astype(np.int32)
    F['gained_corp_ins'] = ((df['app_Insurance Type'] != 1) & (df['Insurance Type'] == 1)).astype(np.int32)
    F['employer_churn'] = (df['app_Company Size Category'] != df['Company Size Category']).astype(np.int32)
    F['employer_downsized'] = (df['Company Size Category'] > df['app_Company Size Category']).astype(np.int32)

    inc_diff = df['Total Annual Income'] - df['Declared Annual Income']
    F['income_diff'] = inc_diff.astype(np.float32)
    F['unverified_inc_surge'] = ((df['Income Proof Submitted'] == 0) & (inc_diff > 50000)).astype(np.int32)
    F['unverified_inc_drop'] = ((df['Income Proof Submitted'] == 0) & (inc_diff < -50000)).astype(np.int32)

    F['soryo_kisei_headroom'] = (df['Total Annual Income'] / 3.0 - df['Outstanding Loan Balance']
                                 - df['Declared Borrowing Amount']).astype(np.float32)
    F['soryo_kisei_breach'] = (F['soryo_kisei_headroom'] < 0).astype(np.int32)
    F['debt_to_income_total'] = ((df['Outstanding Loan Balance'] + df['Declared Borrowing Amount'])
                                 / (df['Total Annual Income'] + 1.0)).astype(np.float32)
    F['rent_to_income'] = (df['Rent Burden'] / (df['Total Annual Income'] / 12.0 + 1.0)).astype(np.float32)
    F['credit_limit_utilization'] = (df['Outstanding Loan Balance'] / (df['Desired Credit Limit'] + 1.0)).astype(np.float32)

    F['repayment_velocity_m1_to_m3'] = (df['Repayment Amount (Past 1 Month)']
                                        / (df['Repayment Amount (Past 3 Months)'] + 1.0)).astype(np.float32)
    F['net_cash_flow_m1'] = (df['Additional Borrowing Amount (Past 1 Month)']
                             - df['Repayment Amount (Past 1 Month)']).astype(np.float32)
    F['net_cash_flow_6m'] = (df['Additional Borrowing Amount (Past 6 Months)']
                             - df['Repayment Amount (Past 6 Months)']).astype(np.float32)

    return pd.DataFrame(F, index=df.index)


def unified_features(d: pd.DataFrame) -> pd.DataFrame:
    """Raw columns of the merged frame + behavioural + domain features."""
    E = behavioural_features(d)
    D = domain_features(d)
    raw_cols = [c for c in d.columns if c not in ('ID', TARGET) and c not in E.columns and c not in D.columns]
    return pd.concat([d[raw_cols], E, D], axis=1)


# -----------------------------------------------------------------------------
# Group: interactions / interactions_calendar
# -----------------------------------------------------------------------------
def interaction_features(X: pd.DataFrame, ids: pd.Series, calendar: bool = False) -> pd.DataFrame:
    """
    Ratio and delinquency-multiplier features on top of the unified matrix.
    With calendar=True also adds cyclical calendar encodings and Japanese seasonality
    (fiscal year-end, bonus months, Golden Week, pre-payday window).
    """
    f = pd.DataFrame(index=X.index)
    day = X['orig_dom'].to_numpy(float)

    if calendar:
        date = decode_dates(ids)
        month = date.month.to_numpy(float)
        dow = date.dayofweek.to_numpy(float)
        doy = date.dayofyear.to_numpy(float)
        f['sin_month'] = np.sin(2.0 * np.pi * month / 12.0).astype(np.float32)
        f['cos_month'] = np.cos(2.0 * np.pi * month / 12.0).astype(np.float32)
        f['sin_dow'] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
        f['cos_dow'] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
        f['sin_doy'] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
        f['cos_doy'] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
        f['is_fiscal_yearend'] = ((month == 3) & (day >= 15)).astype(np.int32)
        f['is_summer_bonus_window'] = ((month == 6) | (month == 7)).astype(np.int32)
        f['is_winter_bonus_window'] = (month == 12).astype(np.int32)
        f['is_golden_week_distress'] = (((month == 4) & (day >= 25)) | ((month == 5) & (day <= 6))).astype(np.int32)

    # Payday proximity (Japanese standard payday: the 25th)
    f['dist_to_payday'] = np.abs(day - 25.0).astype(np.float32)
    if calendar:
        f['is_pre_payday_distress'] = ((day >= 18) & (day <= 24)).astype(np.int32)
    f['is_month_end_app'] = (day >= 24).astype(np.int32)

    # Financial capacity ratios
    inc = X['Total Annual Income'].clip(lower=100000)
    bal = X['Outstanding Loan Balance']
    repay1 = X['Repayment Amount (Past 1 Month)']
    borrow1 = X['Additional Borrowing Amount (Past 1 Month)']
    f['repay_to_income_ann'] = (repay1 * 12.0 / inc).astype(np.float32)
    f['borrow_to_income_ann'] = (borrow1 * 12.0 / inc).astype(np.float32)
    f['net_cashflow_to_inc'] = ((borrow1 - repay1) * 12.0 / inc).astype(np.float32)
    f['legal_cap_utilization'] = (bal / (inc / 3.0 + 1.0)).astype(np.float32)
    f['severe_overleverage'] = (f['legal_cap_utilization'] > 0.95).astype(np.int32)

    # Delinquency multipliers
    f['delinq_x_overleverage'] = (X['delinq_1m'] * f['severe_overleverage']).astype(np.int32)
    f['delinq_x_unverified_inc'] = (X['delinq_1m'] * X['unverified_inc_surge']).astype(np.int32)
    f['delinq_x_neg_work'] = (X['delinq_1m'] * X['is_negative_work_experience']).astype(np.int32)
    f['delinq_momentum'] = (X['delinq_2m'] - X['delinq_1m']).astype(np.int32)
    f['flat_x_breach'] = (X['flat_run_recent'] * X['soryo_kisei_breach']).astype(np.float32)

    if calendar:
        f['fiscal_yearend_x_overleverage'] = (f['is_fiscal_yearend'] * f['severe_overleverage']).astype(np.int32)
        f['pre_payday_x_delinq'] = (f['is_pre_payday_distress'] * X['delinq_1m']).astype(np.int32)
    return f


# -----------------------------------------------------------------------------
# Group: trajectory (repayment-drop interactions + unclipped implied-APR boundary flags)
# -----------------------------------------------------------------------------
def trajectory_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    EDA follow-ups: a >20% month-on-month repayment drop defaults at ~16% vs ~6% otherwise and compounds with
    balance and debt-to-cap burden; implied APR is kept raw with explicit out-of-range flags instead of clipping.
    """
    f = pd.DataFrame(index=X.index)
    r1, r2 = X['repay_amt_m1'], X['repay_amt_m2']
    bal0, bal1 = X['Outstanding Loan Balance'], X['Balance 1 Month Ago']
    debt_cap = (bal0 + X['Declared Borrowing Amount']) / (X['Total Annual Income'] / 3.0 + 1.0)

    f['repay_ratio_m1_m2'] = (r1 / (r2 + 1.0)).astype(np.float32)
    f['repay_drop'] = (f['repay_ratio_m1_m2'] < 0.8).astype(np.int32)
    f['debt_cap_ratio'] = debt_cap.astype(np.float32)
    f['repay_drop_x_debt_cap'] = (f['repay_drop'] * debt_cap).astype(np.float32)
    f['repay_drop_x_balance'] = (f['repay_drop'] * bal0).astype(np.float32)
    f['repay_drop_x_flat0'] = (f['repay_drop'] * X['flat_k0']).astype(np.int32)

    interest = bal0 - bal1 + r1 - X['borrow_amt_m1']
    apr = np.where(bal1 > 10000, interest / bal1.where(bal1 > 0, np.nan) * 12.0, np.nan)
    f['implied_interest_m1'] = interest.astype(np.float32)
    f['implied_apr_raw'] = apr.astype(np.float32)
    f['apr_negative'] = (apr < 0).astype(np.int32)
    f['apr_over_cap'] = (apr > 0.20).astype(np.int32)
    f['apr_over_50'] = (apr > 0.50).astype(np.int32)
    return f


# -----------------------------------------------------------------------------
# Group: post_eda
# -----------------------------------------------------------------------------
def post_eda_features(d: pd.DataFrame, ids: pd.Series) -> pd.DataFrame:
    """Forensic features validated in the advanced EDA (see reports/Advanced_EDA_Report.md)."""
    f = pd.DataFrame(index=d.index)

    date = decode_dates(ids)
    month = date.month.to_numpy(float)
    day = date.day.to_numpy(float)
    dow = date.dayofweek.to_numpy(float)
    doy = date.dayofyear.to_numpy(float)
    f['sin_month'] = np.sin(2.0 * np.pi * month / 12.0).astype(np.float32)
    f['cos_month'] = np.cos(2.0 * np.pi * month / 12.0).astype(np.float32)
    f['sin_dow'] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    f['cos_dow'] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    f['sin_doy'] = np.sin(2.0 * np.pi * doy / 365.25).astype(np.float32)
    f['cos_doy'] = np.cos(2.0 * np.pi * doy / 365.25).astype(np.float32)
    f['is_fiscal_yearend'] = ((month == 3) & (day >= 15)).astype(np.int32)
    f['is_summer_bonus'] = ((month == 6) | (month == 7)).astype(np.int32)
    f['is_winter_bonus'] = (month == 12).astype(np.int32)
    f['is_golden_week'] = (((month == 4) & (day >= 25)) | ((month == 5) & (day <= 6))).astype(np.int32)
    f['dist_to_payday25'] = np.abs(day - 25.0).astype(np.float32)
    f['is_pre_payday_strain'] = ((day >= 18) & (day <= 24)).astype(np.int32)

    # Sōryō Kisei statutory ceiling (Money Lending Business Act, Art. 13-2): 1/3 of annual income
    inc = d['Total Annual Income'].clip(lower=100000)
    bal = d['Outstanding Loan Balance']
    total_unsec_debt = bal + d['Declared Borrowing Amount']
    stat_limit = inc / 3.0
    f['soryo_kisei_headroom'] = (stat_limit - total_unsec_debt).astype(np.float32)
    f['soryo_kisei_ratio'] = (total_unsec_debt / (stat_limit + 1.0)).astype(np.float32)
    f['soryo_kisei_breach'] = (f['soryo_kisei_headroom'] < 0).astype(np.int32)

    we = d['Work Experience (months)']
    f['is_negative_work_experience'] = (we < 0).astype(np.int32)
    f['work_experience_abs'] = np.abs(we).astype(np.float32)
    f['is_probationary_worker'] = ((we >= -6) & (we < 0)).astype(np.int32)

    # Implicit sentinel missingness
    f['is_residence_ownership_unknown'] = (d['Residence Ownership Status'] == 0).astype(np.int32)
    f['is_autodebit_enrolled'] = (d['Auto-Debit Flag'] == 1).astype(np.int32)
    f['is_income_proof_missing'] = (d['Income Proof Submitted'] == 0).astype(np.int32)
    f['has_zero_repayments_m1'] = (d['Repayment Amount (Past 1 Month)'] == 0).astype(np.int32)
    f['has_zero_draws_6m'] = (d['Additional Borrowing Amount (Past 6 Months)'] == 0).astype(np.int32)

    # Treadmill: paying, but the balance is not falling
    repay1 = d['Repayment Amount (Past 1 Month)']
    delta_bal = bal - d['Balance 1 Month Ago']
    f['treadmill_repay_strain'] = ((repay1 > 0) & (delta_bal >= 0)).astype(np.int32)
    f['repay_to_balance_ratio'] = (repay1 / (bal + 1.0)).astype(np.float32)

    # Implied interest = ΔBalance + Repayment - Borrowing
    corrected_interest = delta_bal + repay1 - d['Additional Borrowing Amount (Past 1 Month)']
    f['corrected_implied_interest_m1'] = corrected_interest.astype(np.float32)
    f['interest_to_repay_strain'] = (corrected_interest / (repay1 + 1.0)).clip(-2.0, 5.0).astype(np.float32)

    # Reman Round-3: Month 13 relative to own historical median reduction
    B = d[BAL_COLS].to_numpy(float)  # B[:, 0]=Outstanding, B[:, 1]=Balance 1M Ago, ..., B[:, 6]=Balance 6M Ago
    hist_decs = np.column_stack([B[:, i] - B[:, i - 1] for i in range(2, 7)])
    med_dec = np.nanmedian(hist_decs, axis=1)
    mean_dec = np.nanmean(hist_decs, axis=1)
    m13_dec = B[:, 1] - B[:, 0]  # Reduction from Balance 1M Ago to Outstanding
    safe_med = np.where(np.abs(med_dec) < 1.0, np.nan, med_dec)
    r_dec = m13_dec / safe_med
    f['m13_dec_to_med'] = r_dec.astype(np.float32)
    f['m13_dec_minus_mean'] = (m13_dec - mean_dec).astype(np.float32)
    f['m13_stalled'] = ((r_dec > -0.5) & (r_dec <= 0.05) & (med_dec > 0)).astype(np.int32)
    f['m13_on_track'] = ((r_dec > 0.9) & (r_dec <= 1.1)).astype(np.int32)
    f['m13_x_dom'] = (r_dec * day).astype(np.float32)

    # Reman Round-3: Multi-month statutory APR tier & excess strain
    ba_m1 = d['Additional Borrowing Amount (Past 1 Month)']
    prev_b1 = d['Balance 1 Month Ago']
    clean_m1 = (ba_m1 == 0) & (repay1 > 0) & (prev_b1 > 20000)
    implied_apr = np.where(clean_m1, (repay1 - (prev_b1 - bal)) / np.maximum(prev_b1, 1.0) * 12.0, np.nan)
    f['implied_apr_m1'] = implied_apr.astype(np.float32)
    f['apr_statutory_tier'] = np.select([implied_apr < 0.165, implied_apr < 0.19, implied_apr < 0.21], [15, 18, 20], default=-1).astype(np.int32)
    f['apr_excess_m1'] = (implied_apr > 0.30).astype(np.int32)

    # Reman Round-3: Minimum-payment ratio per balance tier
    edges = [0, 1e5, 2e5, 4e5, 5e5, 7e5, 1e6, 2e6, np.inf]
    pays = [4000, 8000, 11000, 13000, 18000, 26000, 30000, 40000]
    expected_minpay = np.select([(bal > edges[i]) & (bal <= edges[i + 1]) for i in range(8)], pays, default=4000)
    f['minpay_ratio_m1'] = (repay1 / expected_minpay).astype(np.float32)
    f['minpay_below_tier'] = (repay1 < 0.95 * expected_minpay).astype(np.int32)
    f['minpay_exact_tier'] = ((repay1 >= 0.95 * expected_minpay) & (repay1 <= 1.05 * expected_minpay)).astype(np.int32)

    # Repayment Deterioration & Volatility (Exp 2)
    ra_inc = monthly_increments(d, window_cols('Repayment', 'Amount'))
    m1_inc = ra_inc[:, 0]
    hist_ra = ra_inc[:, 1:]
    mean_hist_ra = np.mean(hist_ra, axis=1)
    f['repay_to_outstanding_balance'] = (m1_inc / (bal + 1.0)).astype(np.float32)
    std_ra = np.std(ra_inc, axis=1)
    f['repay_volatility_cv'] = (std_ra / (np.mean(ra_inc, axis=1) + 1.0)).astype(np.float32)
    f['repay_ratio_m1_to_hist'] = (m1_inc / (mean_hist_ra + 1.0)).astype(np.float32)
    f['repay_dropped_to_zero'] = ((m1_inc == 0) & (mean_hist_ra > 5000)).astype(np.int32)

    return f


# -----------------------------------------------------------------------------
# Matrix assembly
# -----------------------------------------------------------------------------
def _build_one(d: pd.DataFrame, groups: list) -> pd.DataFrame:
    ids = d['ID']
    X = None
    for g in groups:
        if g == 'unified':
            block = unified_features(d)
        elif g == 'interactions':
            block = interaction_features(X, ids, calendar=False)
        elif g == 'interactions_calendar':
            block = interaction_features(X, ids, calendar=True)
        elif g == 'post_eda':
            block = post_eda_features(d, ids)
        elif g == 'trajectory':
            block = trajectory_features(X)
        else:
            raise ValueError(f"Unknown feature group '{g}'")
        if X is None:
            X = block
        else:
            # Keep the first definition of any duplicated column name
            X = pd.concat([X, block[[c for c in block.columns if c not in X.columns]]], axis=1)
    return X


def build_features(train: pd.DataFrame, test: pd.DataFrame, cust: pd.DataFrame,
                   feature_set: str = 'full', n_jobs: int = None, verbose: bool = True):
    """
    Builds the train/test matrices for a named feature set.
    Returns (X, Xt, y, train_ids, test_ids). Categorical code columns are filled with -1 and cast to int.
    """
    from .auxiliary import get_aux_scores

    spec = FEATURE_SETS[feature_set]
    t0 = time.time()
    aux_df = get_aux_scores(cust, train, test, n_jobs=n_jobs, verbose=verbose) if spec['aux'] else None

    d_tr = merge_customers(train, cust, aux_df)
    d_te = merge_customers(test, cust, aux_df)
    X = _build_one(d_tr, spec['groups'])
    Xt = _build_one(d_te, spec['groups'])

    for c in [c for c in CAT_COLS if c in X.columns]:
        X[c] = X[c].fillna(-1).astype(int)
        Xt[c] = Xt[c].fillna(-1).astype(int)

    assert list(X.columns) == list(Xt.columns), "Train/test feature columns differ!"
    y = d_tr[TARGET].astype(int).values
    if verbose:
        print(f"✓ Feature set '{feature_set}' ({' + '.join(spec['groups'])}, aux={spec['aux']}): "
              f"train {X.shape} | test {Xt.shape} ({time.time() - t0:.1f}s)")
    return X, Xt, y, d_tr['ID'], d_te['ID']
