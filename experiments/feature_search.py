"""
Progressive feature-addition studies (reports/Advanced_EDA_Report.md §18 and the stepwise curve).

  run_stepwise : adds 25 curated features one at a time and records the out-of-fold AUC after each step
  run_matrix   : adds 12 domain feature blocks one at a time (192 candidate features) to find where the
                 score saturates, then tries the remaining features one by one against the peak set

Both use one LightGBM seed on fixed 5-fold splits. Differences below ~0.001 AUC are within noise
(fold-to-fold std is ~0.008), so read the curves for their shape, not for individual small steps.
"""

import time
import numpy as np
import pandas as pd

from aiful.config import ADV_ARTIFACTS_DIR, ADV_PLOTS_DIR, DEFAULT_N_JOBS
from aiful.data import load_and_clean_data, merge_customers
from aiful.features import build_features
from aiful.models import make_folds, run_cv
from aiful.io import save_run

from .common import evaluate

STEPWISE_PARAMS = dict(objective='binary', metric='auc', learning_rate=0.05, num_leaves=31, max_depth=6,
                       min_child_samples=50, colsample_bytree=0.8, subsample=0.8, n_estimators=800, verbose=-1,
                       early_stopping=50)
MATRIX_PARAMS = dict(objective='binary', metric='auc', learning_rate=0.04, num_leaves=35, max_depth=7,
                     min_child_samples=60, colsample_bytree=0.75, subsample=0.75, n_estimators=1200, verbose=-1,
                     early_stopping=60)

STEPWISE_FEATURES = [
    ("Outstanding Loan Balance", "Core outstanding credit exposure"),
    ("Repayment Amount (Past 1 Month)", "Recent repayment liquidity"),
    ("corrected_implied_interest_m1", "Reconciled financing charge"),
    ("soryo_kisei_headroom", "Sōryō Kisei 1/3-income statutory headroom"),
    ("Total Annual Income", "Updated annual income"),
    ("Age (in months)", "Age"),
    ("Work Experience (months)", "Tenure at current employer"),
    ("is_negative_work_experience", "Negative work experience flag"),
    ("aux_def12", "Stage-1 auxiliary 12-month default score"),
    ("Balance 6 Months Ago", "Balance six months earlier"),
    ("Additional Borrowing Amount (Past 1 Month)", "Recent draw"),
    ("soryo_kisei_breach", "Statutory ceiling breach flag"),
    ("Residence Period (in months)", "Address stability"),
    ("Repayment Amount (Past 6 Months)", "Six-month repayment volume"),
    ("aux_closed", "Stage-1 auxiliary early-closure score"),
    ("Declared Borrowing Amount", "External borrowing from other lenders"),
    ("is_residence_ownership_unknown", "Unknown ownership sentinel"),
    ("Desired Credit Limit", "Requested credit limit"),
    ("treadmill_repay_strain", "Paying but balance not falling"),
    ("Rent Burden", "Monthly rent"),
    ("Application Channel", "Application channel"),
    ("Employment Type Category", "Employment type"),
    ("dist_to_payday25", "Distance to the 25th (payday)"),
    ("is_autodebit_enrolled", "Auto-debit enrolment"),
    ("is_fiscal_yearend", "Fiscal year-end origination"),
]


def _plot_progression(df: pd.DataFrame, label_col: str, title: str, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    ax1.plot(df['step'], df['oof_roc_auc'], marker='o', color='#2b5c8f', linewidth=2.5)
    peak = df['oof_roc_auc'].idxmax()
    ax1.scatter([df.loc[peak, 'step']], [df.loc[peak, 'oof_roc_auc']], color='#c23b22', s=120, zorder=5,
                label=f"Peak {df.loc[peak, 'oof_roc_auc']:.5f} (step {df.loc[peak, 'step']})")
    ax1.set_title(title, fontsize=12, fontweight='bold')
    ax1.set_ylabel('5-fold OOF ROC-AUC')
    ax1.grid(True, alpha=0.4)
    ax1.legend(loc='lower right')
    d = df['delta_vs_prev'].fillna(0) * 1e4
    ax2.bar(df['step'], d, color=['#2ecc71' if v >= 0 else '#e74c3c' for v in d], edgecolor='#333', width=0.6)
    ax2.axhline(0, color='gray', linestyle='--')
    ax2.set_title('Change vs previous step (basis points, 1 bp = 0.0001 AUC)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('ΔAUC (bp)')
    ax2.set_xticks(df['step'])
    ax2.set_xticklabels([f"{s}: {str(n)[:24]}" for s, n in zip(df['step'], df[label_col])], rotation=45, ha='right', fontsize=8)
    ax2.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def _finalise(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df['delta_vs_prev'] = df['oof_roc_auc'].diff()
    df['delta_vs_best_so_far'] = df['oof_roc_auc'] - df['oof_roc_auc'].cummax().shift(1)
    return df


def run_stepwise(n_jobs: int = DEFAULT_N_JOBS):
    cust, train, test = load_and_clean_data()
    X, _, y, ids, _ = build_features(train, test, cust, 'post_eda', n_jobs=n_jobs)
    folds = make_folds(y, 5, 42)
    rows, cols = [], []
    for step, (feat, desc) in enumerate(STEPWISE_FEATURES, start=1):
        cols.append(feat)
        row, _ = evaluate(f"step {step:2d}: +{feat}", 'lgb', STEPWISE_PARAMS, X[cols], y, folds, use_cats=False,
                          n_jobs=n_jobs)
        rows.append(dict(step=step, feature_added=feat, feature_description=desc, cumulative_feature_count=len(cols),
                         oof_roc_auc=row['oof_roc_auc'], oof_pr_auc=row['oof_pr_auc'], step_runtime_seconds=row['runtime_sec']))
    df = _finalise(rows)
    ADV_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ADV_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ADV_ARTIFACTS_DIR / 'stepwise_feature_ablation_results.csv', index=False)
    _plot_progression(df, 'feature_added', 'Forward stepwise feature addition',
                      ADV_PLOTS_DIR / 'stepwise_feature_addition_curve.png')
    print(f"✓ Saved stepwise results and curve to {ADV_ARTIFACTS_DIR.name}/ and {ADV_PLOTS_DIR.name}/")


def construct_matrix_blocks(raw_df, base_df, ids, peer_source=None):
    """Twelve domain feature blocks (192 candidate features); see reports/Advanced_EDA_Report.md §18."""
    blocks = {}
    
    # --------------------------------------------------------------------------
    # Block 01: Core Application & Demographic Snapshot Matrix
    # --------------------------------------------------------------------------
    m01 = pd.DataFrame(index=raw_df.index)
    core_cols = [
        'Outstanding Loan Balance', 'Total Annual Income', 'Age (in months)',
        'Work Experience (months)', 'Residence Period (in months)', 'Rent Burden',
        'Declared Borrowing Amount', 'Desired Credit Limit', 'Payday',
        'Application Channel', 'Employment Type Category', 'Company Size Category',
        'Insurance Type', 'Marital Status', 'Residence Ownership Status',
        'Income Proof Submitted', 'Auto-Debit Flag', 'Number of Loan Settlements'
    ]
    for c in core_cols:
        if c in raw_df.columns:
            m01[f'core_{c}'] = raw_df[c].astype(np.float32)
    m01['is_negative_work_experience'] = (raw_df['Work Experience (months)'] < 0).astype(np.int32)
    m01['is_residence_ownership_unknown'] = (raw_df['Residence Ownership Status'] == 0).astype(np.int32)
    blocks['Block_01_Core_Demographic'] = m01
    
    # --------------------------------------------------------------------------
    # Block 02: Pairwise Temporal Balance Differential Matrix (Lags 0 to 6)
    # --------------------------------------------------------------------------
    m02 = pd.DataFrame(index=raw_df.index)
    bal_cols = ['Outstanding Loan Balance'] + [f'Balance {m} Month{"s" if m>1 else ""} Ago' for m in range(1, 7)]
    bal_mat = raw_df[bal_cols].to_numpy(float)
    
    for i in range(7):
        for j in range(i + 1, 7):
            diff = bal_mat[:, i] - bal_mat[:, j]
            m02[f'bal_diff_m{i}_m{j}'] = diff.astype(np.float32)
            m02[f'bal_ratio_m{i}_m{j}'] = (bal_mat[:, i] / (bal_mat[:, j] + 1.0)).clip(0.0, 10.0).astype(np.float32)
            
    m02['bal_accel_recent'] = (bal_mat[:, 0] - 2 * bal_mat[:, 1] + bal_mat[:, 2]).astype(np.float32)
    m02['bal_accel_mid'] = (bal_mat[:, 2] - 2 * bal_mat[:, 4] + bal_mat[:, 6]).astype(np.float32)
    m02['bal_mean_6m'] = np.mean(bal_mat, axis=1).astype(np.float32)
    m02['bal_std_6m'] = np.std(bal_mat, axis=1).astype(np.float32)
    m02['bal_cv_6m'] = (m02['bal_std_6m'] / (m02['bal_mean_6m'] + 1.0)).astype(np.float32)
    blocks['Block_02_Temporal_Balance'] = m02
    
    # --------------------------------------------------------------------------
    # Block 03: Cashflow Expansion & De-cumulated Repayment Matrix (M1-M6)
    # --------------------------------------------------------------------------
    m03 = pd.DataFrame(index=raw_df.index)
    ba_cols = [f'Additional Borrowing Amount (Past {m} Month{"s" if m>1 else ""})' for m in range(1, 7)]
    ra_cols = [f'Repayment Amount (Past {m} Month{"s" if m>1 else ""})' for m in range(1, 7)]
    
    ba_cum = raw_df[ba_cols].to_numpy(float)
    ra_cum = raw_df[ra_cols].to_numpy(float)
    
    ba_m = np.column_stack([ba_cum[:, 0]] + [ba_cum[:, k] - ba_cum[:, k-1] for k in range(1, 6)])
    ra_m = np.column_stack([ra_cum[:, 0]] + [ra_cum[:, k] - ra_cum[:, k-1] for k in range(1, 6)])
    
    for m in range(6):
        m03[f'borrow_amt_m{m+1}'] = ba_m[:, m].astype(np.float32)
        m03[f'repay_amt_m{m+1}'] = ra_m[:, m].astype(np.float32)
        netflow = ba_m[:, m] - ra_m[:, m]
        m03[f'netflow_m{m+1}'] = netflow.astype(np.float32)
        m03[f'repay_rate_m{m+1}'] = (ra_m[:, m] / (bal_mat[:, m] + 1.0)).clip(0.0, 5.0).astype(np.float32)
        m03[f'draw_rate_m{m+1}'] = (ba_m[:, m] / (bal_mat[:, m] + 1.0)).clip(0.0, 5.0).astype(np.float32)
        
    m03['netflow_sum_6m'] = np.sum(ba_m - ra_m, axis=1).astype(np.float32)
    m03['repay_sum_6m'] = np.sum(ra_m, axis=1).astype(np.float32)
    m03['borrow_sum_6m'] = np.sum(ba_m, axis=1).astype(np.float32)
    m03['repay_decline_m1_m2'] = (ra_m[:, 0] / (ra_m[:, 1] + 1.0)).clip(0.0, 10.0).astype(np.float32)
    m03['repay_decline_m1_m3'] = (ra_m[:, 0] / (ra_m[:, 2] + 1.0)).clip(0.0, 10.0).astype(np.float32)
    m03['borrow_surge_m1_m3'] = (ba_m[:, 0] / (ba_m[:, 2] + 1.0)).clip(0.0, 10.0).astype(np.float32)
    blocks['Block_03_Cashflow_Repayment'] = m03
    
    # --------------------------------------------------------------------------
    # Block 04: Sōryō Kisei Statutory Ceiling & Headroom Matrix
    # --------------------------------------------------------------------------
    m04 = pd.DataFrame(index=raw_df.index)
    inc = raw_df['Total Annual Income'].clip(lower=100000)
    bal0 = raw_df['Outstanding Loan Balance']
    ext_debt = raw_df.get('Declared Borrowing Amount', pd.Series(0, index=raw_df.index))
    stat_limit = inc / 3.0
    total_debt = bal0 + ext_debt
    
    m04['soryo_kisei_headroom'] = (stat_limit - total_debt).astype(np.float32)
    m04['soryo_kisei_ratio'] = (total_debt / (stat_limit + 1.0)).astype(np.float32)
    m04['soryo_kisei_breach'] = (m04['soryo_kisei_headroom'] < 0).astype(np.int32)
    m04['internal_balance_to_limit'] = (bal0 / (stat_limit + 1.0)).astype(np.float32)
    m04['external_debt_to_income'] = (ext_debt / inc).astype(np.float32)
    m04['dti_total'] = (total_debt / inc).astype(np.float32)
    m04['rent_to_income'] = ((raw_df['Rent Burden'] * 12.0) / inc).astype(np.float32)
    m04['repay_m1_to_monthly_inc'] = ((raw_df['Repayment Amount (Past 1 Month)'] * 12.0) / inc).astype(np.float32)
    m04['disposable_income_proxy'] = ((inc / 12.0) - raw_df['Rent Burden'] - raw_df['Repayment Amount (Past 1 Month)']).astype(np.float32)
    blocks['Block_04_Statutory_Headroom'] = m04
    
    # --------------------------------------------------------------------------
    # Block 05: Behavioral Arrears, Delinquency & Minimum Payment Matrix
    # --------------------------------------------------------------------------
    m05 = pd.DataFrame(index=raw_df.index)
    repay1 = raw_df['Repayment Amount (Past 1 Month)']
    prev_bal = raw_df['Balance 1 Month Ago']
    delta_bal = bal0 - prev_bal
    
    m05['treadmill_repay_strain'] = ((repay1 > 0) & (delta_bal >= 0)).astype(np.int32)
    m05['zero_repay_with_debt'] = ((repay1 == 0) & (bal0 > 0)).astype(np.int32)
    
    for k in range(6):
        if f'flat_k{k}' in base_df.columns:
            m05[f'flat_k{k}'] = base_df[f'flat_k{k}'].astype(np.int32)
    if 'flat_run_recent' in base_df.columns:
        m05['flat_run_recent'] = base_df['flat_run_recent'].astype(np.float32)
        m05['flat_total'] = base_df['flat_total'].astype(np.float32)
        m05['norepay_run_recent'] = base_df['norepay_run_recent'].astype(np.float32)
        m05['norepay_total'] = base_df['norepay_total'].astype(np.float32)
        m05['norepay_longest'] = base_df['norepay_longest'].astype(np.float32)
    if 'months_below_min' in base_df.columns:
        m05['months_below_min'] = base_df['months_below_min'].astype(np.float32)
        m05['months_at_min'] = base_df['months_at_min'].astype(np.float32)
        m05['pay_rate_6m'] = base_df['pay_rate_6m'].astype(np.float32)
    blocks['Block_05_Behavioral_Arrears'] = m05
    
    # --------------------------------------------------------------------------
    # Block 06: Multi-Horizon Temporal APR & Implied Interest Roll-Forward Matrix
    # --------------------------------------------------------------------------
    m06 = pd.DataFrame(index=raw_df.index)
    # Lags 1 to 5 monthly interest roll-forward
    cum_interest_5m = np.zeros(len(raw_df), dtype=np.float32)
    for m in range(5):
        # delta balance for month m+1: B_m - B_{m+1}
        d_bal_m = bal_mat[:, m] - bal_mat[:, m + 1]
        borrow_m = ba_m[:, m]
        repay_m = ra_m[:, m]
        # Implied finance charge = delta_balance + repayment - borrowing
        int_m = d_bal_m + repay_m - borrow_m
        m06[f'implied_interest_m{m+1}'] = int_m.astype(np.float32)
        
        # Implied monthly rate & annualized APR (clipped to [0, 40%])
        rate_m = (int_m / (bal_mat[:, m + 1] + 1.0)).clip(-0.1, 0.5)
        apr_m = (rate_m * 12.0 * 100.0).clip(0.0, 40.0)
        m06[f'implied_apr_m{m+1}'] = apr_m.astype(np.float32)
        
        # Interest burden on repayment
        m06[f'interest_to_repay_m{m+1}'] = (int_m / (repay_m + 1.0)).clip(-2.0, 5.0).astype(np.float32)
        cum_interest_5m += np.maximum(0, int_m).astype(np.float32)
        
    m06['cum_implied_interest_5m'] = cum_interest_5m
    m06['interest_to_bal_ratio'] = (cum_interest_5m / (bal0 + 1.0)).clip(0.0, 2.0).astype(np.float32)
    m06['interest_surge_m1_m3'] = (m06['implied_interest_m1'] / (m06['implied_interest_m3'] + 1.0)).clip(-5.0, 10.0).astype(np.float32)
    blocks['Block_06_Implied_Interest_Matrix'] = m06
    
    # --------------------------------------------------------------------------
    # Block 07: Multi-Period Trend Slopes & Volatility Matrix
    # --------------------------------------------------------------------------
    m07 = pd.DataFrame(index=raw_df.index)
    # Orthogonal contrast weights for 7-point slope: [-3, -2, -1, 0, 1, 2, 3] reversed for lag [0..6]
    # Balances: lag0 (t=6) down to lag6 (t=0)
    w7 = np.array([3, 2, 1, 0, -1, -2, -3], dtype=float)
    bal_slope = np.dot(bal_mat, w7) / 28.0
    m07['bal_linear_slope_6m'] = bal_slope.astype(np.float32)
    
    w6 = np.array([2.5, 1.5, 0.5, -0.5, -1.5, -2.5], dtype=float)
    borrow_slope = np.dot(ba_m, w6) / 17.5
    repay_slope = np.dot(ra_m, w6) / 17.5
    netflow_slope = np.dot(ba_m - ra_m, w6) / 17.5
    
    m07['borrow_linear_slope_6m'] = borrow_slope.astype(np.float32)
    m07['repay_linear_slope_6m'] = repay_slope.astype(np.float32)
    m07['netflow_linear_slope_6m'] = netflow_slope.astype(np.float32)
    
    bal_max = np.max(bal_mat, axis=1)
    bal_min = np.min(bal_mat, axis=1)
    m07['bal_normalized_range'] = ((bal_max - bal_min) / (m02['bal_mean_6m'] + 1.0)).astype(np.float32)
    
    # Monotonic increases in balance: count of months where B_t > B_{t+1}
    m07['bal_increasing_month_count'] = np.sum(bal_mat[:, :-1] > bal_mat[:, 1:], axis=1).astype(np.float32)
    
    repay_std = np.std(ra_m, axis=1)
    repay_mean = np.mean(ra_m, axis=1)
    m07['repay_volatility_cv'] = (repay_std / (repay_mean + 1.0)).astype(np.float32)
    m07['repay_to_borrow_elasticity'] = (np.sum(ra_m, axis=1) / (np.sum(ba_m, axis=1) + 1.0)).clip(0.0, 10.0).astype(np.float32)
    blocks['Block_07_Trend_Slopes_Volatility'] = m07
    
    # --------------------------------------------------------------------------
    # Block 08: Living Capacity & Financial Solvency Ratios
    # --------------------------------------------------------------------------
    m08 = pd.DataFrame(index=raw_df.index)
    monthly_inc = inc / 12.0
    rent = raw_df['Rent Burden'].clip(lower=0)
    residual_cash = monthly_inc - rent - repay1
    
    m08['residual_disposable_cash'] = residual_cash.astype(np.float32)
    m08['solvency_deficit_flag'] = (residual_cash < 0).astype(np.int32)
    m08['severe_rent_burden_flag'] = ((rent * 12.0 / inc) > 0.35).astype(np.int32)
    
    age_m = raw_df['Age (in months)'].clip(lower=216) # min 18 years
    work_m = raw_df['Work Experience (months)'].clip(lower=0)
    res_m = raw_df['Residence Period (in months)'].clip(lower=0)
    settle = raw_df['Number of Loan Settlements'].clip(lower=0)
    
    m08['career_stability_ratio'] = (work_m / age_m).clip(0.0, 1.0).astype(np.float32)
    m08['residence_stability_ratio'] = (res_m / age_m).clip(0.0, 1.0).astype(np.float32)
    m08['settlement_velocity'] = (settle / (age_m / 12.0)).astype(np.float32)
    m08['declared_vs_income_ratio'] = (ext_debt / inc).astype(np.float32)
    blocks['Block_08_Living_Capacity_Solvency'] = m08
    
    # --------------------------------------------------------------------------
    # Block 09: Stage-1 Twin Auxiliary Origination Matrix
    # --------------------------------------------------------------------------
    m09 = pd.DataFrame(index=raw_df.index)
    if 'aux_def12' in base_df.columns:
        m09['aux_def12'] = base_df['aux_def12'].astype(np.float32)
        m09['aux_closed'] = base_df['aux_closed'].astype(np.float32)
        m09['aux_risk_ratio'] = (base_df['aux_def12'] / (base_df['aux_closed'] + 1e-4)).clip(0.0, 20.0).astype(np.float32)
        m09['aux_high_fragility'] = (base_df['aux_def12'] > 0.20).astype(np.int32)
    blocks['Block_09_Auxiliary_Origination'] = m09
    
    # --------------------------------------------------------------------------
    # Block 10: Calendar Seasonality & Payday Proximity Matrix
    # --------------------------------------------------------------------------
    m10 = pd.DataFrame(index=raw_df.index)
    doy = ids.values // 10000 - 21184
    date = pd.DatetimeIndex(pd.Timestamp('2017-12-31') + pd.to_timedelta(doy, unit='D'))
    month = date.month.to_numpy(float)
    day = date.day.to_numpy(float)
    dow = date.dayofweek.to_numpy(float)
    doy_val = date.dayofyear.to_numpy(float)
    
    m10['sin_month'] = np.sin(2.0 * np.pi * month / 12.0).astype(np.float32)
    m10['cos_month'] = np.cos(2.0 * np.pi * month / 12.0).astype(np.float32)
    m10['sin_dow'] = np.sin(2.0 * np.pi * dow / 7.0).astype(np.float32)
    m10['cos_dow'] = np.cos(2.0 * np.pi * dow / 7.0).astype(np.float32)
    m10['sin_doy'] = np.sin(2.0 * np.pi * doy_val / 365.25).astype(np.float32)
    m10['cos_doy'] = np.cos(2.0 * np.pi * doy_val / 365.25).astype(np.float32)
    
    m10['is_fiscal_yearend'] = ((month == 3) & (day >= 15)).astype(np.int32)
    m10['is_summer_bonus'] = ((month == 6) | (month == 7)).astype(np.int32)
    m10['is_winter_bonus'] = (month == 12).astype(np.int32)
    m10['is_golden_week'] = (((month == 4) & (day >= 25)) | ((month == 5) & (day <= 6))).astype(np.int32)
    m10['dist_to_payday25'] = np.abs(day - 25.0).astype(np.float32)
    m10['is_pre_payday_strain'] = ((day >= 18) & (day <= 24)).astype(np.int32)
    blocks['Block_10_Calendar_Seasonality'] = m10
    
    # --------------------------------------------------------------------------
    # Block 11: High-Order Non-Linear Risk Multiplier Cross-Matrix
    # --------------------------------------------------------------------------
    m11 = pd.DataFrame(index=raw_df.index)
    m11['high_risk_trifecta'] = (m04['soryo_kisei_breach'] * m05['treadmill_repay_strain'] * (m03['repay_decline_m1_m2'] < 0.8).astype(int)).astype(np.int32)
    m11['spiral_acceleration'] = ((m06['implied_interest_m1'] > m06['implied_interest_m2']).astype(int) * (m03['repay_decline_m1_m2'] < 0.9).astype(int)).astype(np.int32)
    if 'aux_def12' in m09.columns:
        m11['fragile_origination_breach'] = ((m09['aux_def12'] > 0.15).astype(int) * m04['soryo_kisei_breach']).astype(np.int32)
    m11['neg_work_low_income'] = (m01['is_negative_work_experience'] * (inc < 2500000).astype(int)).astype(np.int32)
    m11['zero_repay_high_balance'] = (m05['zero_repay_with_debt'] * (bal0 > 500000).astype(int)).astype(np.int32)
    m11['interest_eating_income'] = ((m06['implied_interest_m1'] * 12.0) / inc).astype(np.float32)
    m11['statutory_breach_and_drawing'] = (m04['soryo_kisei_breach'] * (m03['borrow_amt_m1'] > 0).astype(int)).astype(np.int32)
    m11['desperation_marker'] = ((m03['borrow_amt_m1'] > 0).astype(int) * (rent > monthly_inc * 0.4).astype(int)).astype(np.int32)
    m11['unverified_own_x_overleverage'] = (m01['is_residence_ownership_unknown'] * m04['soryo_kisei_breach']).astype(np.int32)
    m11['pre_payday_x_treadmill'] = (m10['is_pre_payday_strain'] * m05['treadmill_repay_strain']).astype(np.int32)
    blocks['Block_11_HighOrder_Risk_Multipliers'] = m11
    
    # --------------------------------------------------------------------------
    # Block 12: Leak-Free Target & Group Aggregations Matrix
    # --------------------------------------------------------------------------
    m12 = pd.DataFrame(index=raw_df.index)
    # Group aggregations (statistics always come from the training rows, then mapped onto train/test alike)
    stats_df = raw_df if peer_source is None else peer_source
    peer = lambda key, col: raw_df[key].map(stats_df.groupby(key)[col].mean()).astype(float)
    emp_bal_mean = peer('Employment Type Category', 'Outstanding Loan Balance')
    m12['emp_type_mean_balance'] = emp_bal_mean.astype(np.float32)
    comp_inc_mean = peer('Company Size Category', 'Total Annual Income')
    m12['comp_size_mean_income'] = comp_inc_mean.astype(np.float32)
    chan_repay_mean = peer('Application Channel', 'Repayment Amount (Past 1 Month)')
    m12['channel_mean_repay'] = chan_repay_mean.astype(np.float32)
    
    # Relative positioning within peer group
    m12['balance_relative_to_peer_emp'] = (bal0 / (emp_bal_mean + 1.0)).astype(np.float32)
    m12['income_relative_to_peer_comp'] = (inc / (comp_inc_mean + 1.0)).astype(np.float32)
    blocks['Block_12_Peer_Group_Aggregations'] = m12
    
    return blocks


def run_matrix(n_jobs: int = DEFAULT_N_JOBS, min_gain: float = 0.0001, patience: int = 12):
    """
    Blocks are added cumulatively in order (a block that lowers the score is still kept, so later blocks can
    interact with it). The peak set is the cumulative set at the best-scoring step. Remaining features are then
    tried one at a time against the peak set; a feature is accepted if it adds more than 1.5x min_gain.
    """
    t0 = time.time()
    cust, train, test = load_and_clean_data()
    X_base, Xt_base, y, tr_ids, te_ids = build_features(train, test, cust, 'unified', n_jobs=n_jobs)
    d_tr, d_te = merge_customers(train, cust), merge_customers(test, cust)
    blocks_tr = construct_matrix_blocks(d_tr, X_base, tr_ids)
    blocks_te = construct_matrix_blocks(d_te, Xt_base, te_ids, peer_source=d_tr)
    folds = make_folds(y, 5, 42)

    rows, current, best_auc, peak_cols = [], pd.DataFrame(index=X_base.index), -1.0, None
    for step, (name, block) in enumerate(blocks_tr.items(), start=1):
        current = pd.concat([current, block[[c for c in block.columns if c not in current.columns]]], axis=1)
        row, _ = evaluate(f"step {step:2d}: +{name}", 'lgb', MATRIX_PARAMS, current, y, folds, use_cats=False,
                          n_jobs=n_jobs)
        improved = row['oof_roc_auc'] > best_auc + min_gain
        if improved:
            best_auc, peak_cols = row['oof_roc_auc'], list(current.columns)
        rows.append(dict(step=step, matrix_block_name=name, block_features=block.shape[1],
                         cumulative_features=current.shape[1], oof_roc_auc=row['oof_roc_auc'],
                         oof_pr_auc=row['oof_pr_auc'], new_best=bool(improved), runtime_seconds=row['runtime_sec']))
    df = _finalise(rows)

    print(f"\nPeak: {len(peak_cols)} features, OOF AUC {best_auc:.5f}. Trying the remaining features one by one...")
    selected, streak, fine_rows = list(peak_cols), 0, []
    for feat in [c for c in current.columns if c not in peak_cols]:
        row, _ = evaluate(f"  + {feat}", 'lgb', MATRIX_PARAMS, current[selected + [feat]], y, folds, use_cats=False,
                          n_jobs=n_jobs, verbose=False)
        gain = row['oof_roc_auc'] - best_auc
        accepted = gain > 1.5 * min_gain
        fine_rows.append(dict(feature=feat, oof_roc_auc=row['oof_roc_auc'], delta_vs_peak=gain, accepted=accepted))
        print(f"    {feat:<40} ΔAUC {gain:+.5f} {'ACCEPTED' if accepted else ''}")
        if accepted:
            selected.append(feat)
            best_auc, streak = row['oof_roc_auc'], 0
        else:
            streak += 1
            if streak >= patience:
                print(f"    stopping: {patience} consecutive features without gain")
                break

    ADV_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ADV_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(ADV_ARTIFACTS_DIR / 'matrix_combination_saturation_curve.csv', index=False)
    pd.DataFrame(fine_rows).to_csv(ADV_ARTIFACTS_DIR / 'matrix_fine_grained_candidates.csv', index=False)
    _plot_progression(df, 'matrix_block_name', 'Progressive block addition (cumulative)',
                      ADV_PLOTS_DIR / 'matrix_combination_saturation_curve.png')

    # Final model on the selected set; saved as a run so it can be blended (python run.py blend ...)
    test_blocks = pd.concat(list(blocks_te.values()), axis=1)
    test_blocks = test_blocks.loc[:, ~test_blocks.columns.duplicated()]
    res = run_cv('lgb', MATRIX_PARAMS, current[selected], y, test_blocks[selected], n_splits=5, seeds=[42],
                 use_cats=False, n_jobs=n_jobs)
    save_run('matrix-saturated', res.oof, res.test, tr_ids, te_ids, y,
             dict(kind='train', recipe='experiment:matrix', params=MATRIX_PARAMS, n_features=len(selected),
                  features=selected, folds=5, seeds=[42], cv_auc=res.auc, cv_pr_auc=res.pr_auc))
    print(f"\n✓ Matrix study finished in {(time.time() - t0) / 60:.1f} min; results in {ADV_ARTIFACTS_DIR.name}/")
