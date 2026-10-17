"""
Feature-family ablation suite (the 23 experiments in reports/Comprehensive_Experimentation_Report.md),
the paired A/B test of the Stage-1 auxiliary scores, and the ablation figures (fig15-fig17).

Every experiment uses the same 5 stratified folds (seed 42) and the same LightGBM settings,
so differences between rows are attributable to the feature groups only.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from aiful.config import DEFAULT_N_JOBS, PARAMS, PLOTS_DIR, REPORTS_DIR
from aiful.data import load_and_clean_data, merge_customers, target
from aiful.ensemble import platt_calibrate, rank_normalize
from aiful.features import BA_COLS, BAL_COLS, BC_COLS, RA_COLS, RC_COLS, build_features, monthly_increments
from aiful.models import make_folds

from .common import EXPERIMENT_OUT, evaluate

RESULTS_CSV = REPORTS_DIR / 'experiment_results.csv'
OOF_CSV = EXPERIMENT_OUT / 'ablation_oof.csv'

LGB_ABLATION = dict(n_estimators=3000, learning_rate=0.03, num_leaves=35, max_depth=7, min_child_samples=80,
                    colsample_bytree=0.50, reg_lambda=2.0, subsample=0.8, subsample_freq=1, verbose=-1,
                    early_stopping=150)


def build_feature_suites(df: pd.DataFrame) -> dict:
    """Independent feature groups for experiments 1-8, computed on the train+customers merged frame."""
    suites = {}
    ba, bc = monthly_increments(df, BA_COLS), monthly_increments(df, BC_COLS)
    ra, rc = monthly_increments(df, RA_COLS), monthly_increments(df, RC_COLS)
    assert (ba >= 0).all() and (ra >= 0).all(), "Cumulative windows are not monotone!"
    bal = df[BAL_COLS].to_numpy(float)

    # Exp 1: recent delinquency
    f1 = {}
    has_bal = (df['Outstanding Loan Balance'] > 0).astype(int)
    f1['delinq_1m'] = ((has_bal == 1) & (df['Repayment Count (Past 1 Month)'] == 0)).astype(np.int32)
    f1['delinq_2m'] = ((has_bal == 1) & (df['Repayment Count (Past 2 Months)'] == 0)).astype(np.int32)
    f1['delinq_3m'] = ((has_bal == 1) & (df['Repayment Count (Past 3 Months)'] == 0)).astype(np.int32)
    f1['ever_delinq_6m'] = ((has_bal == 1) & (df['Repayment Count (Past 6 Months)'] < 6)).astype(np.int32)
    for k in (2, 3, 4, 6):
        f1[f'repay_count_is_zero_{k}m'] = (df[f'Repayment Count (Past {k} Months)'] == 0).astype(np.int32)
    f1['delinq_1m_x_logbal'] = (f1['delinq_1m'] * np.log1p(df['Outstanding Loan Balance'])).astype(np.float32)
    suites['exp1_delinquency'] = pd.DataFrame(f1, index=df.index)

    # Exp 2: de-cumulated monthly borrowing and repayment
    f2 = {}
    for m in range(6):
        f2[f'borrow_amt_m{m+1}'] = ba[:, m].astype(np.float32)
        f2[f'borrow_cnt_m{m+1}'] = bc[:, m].astype(np.float32)
        f2[f'repay_amt_m{m+1}'] = ra[:, m].astype(np.float32)
        f2[f'repay_cnt_m{m+1}'] = rc[:, m].astype(np.float32)
    f2['repay_m1_vs_prev_avg'] = (ra[:, 0] / (ra[:, 1:].mean(axis=1) + 1.0)).astype(np.float32)
    f2['repay_m1_minus_m2'] = (ra[:, 0] - ra[:, 1]).astype(np.float32)
    f2['borrow_m1_minus_m2'] = (ba[:, 0] - ba[:, 1]).astype(np.float32)
    f2['net_borrow_minus_repay_m1'] = (ba[:, 0] - ra[:, 0]).astype(np.float32)
    f2['repay_m1_to_repay_6m'] = (ra[:, 0] / (ra.sum(axis=1) + 1.0)).astype(np.float32)
    f2['repay_volatility_6m'] = ra.std(axis=1).astype(np.float32)
    suites['exp2_decumulated'] = pd.DataFrame(f2, index=df.index)

    # Exp 3: balance trajectory
    f3 = {}
    f3['bal_chg_6m_abs'] = (bal[:, 0] - bal[:, -1]).astype(np.float32)
    f3['bal_chg_6m_rel'] = np.nan_to_num((bal[:, 0] - bal[:, -1]) / np.where(bal[:, -1] > 0, bal[:, -1], np.nan),
                                         nan=0.0).astype(np.float32)
    f3['bal_mean_6m'] = bal.mean(axis=1).astype(np.float32)
    f3['bal_max_6m'] = bal.max(axis=1).astype(np.float32)
    f3['bal_min_6m'] = bal.min(axis=1).astype(np.float32)
    f3['bal_std_6m'] = bal.std(axis=1).astype(np.float32)
    x_dev = np.arange(7) - 3.0
    f3['bal_slope_6m'] = (((bal - bal.mean(axis=1, keepdims=True)) * x_dev).sum(axis=1) / (x_dev ** 2).sum()).astype(np.float32)
    f3['bal_recent_inc'] = np.maximum(0, bal[:, 0] - bal[:, 1]).astype(np.float32)
    f3['bal_to_max'] = (bal[:, 0] / (f3['bal_max_6m'] + 1.0)).astype(np.float32)
    f3['bal_to_declared_borrow'] = (bal[:, 0] / (df['Declared Borrowing Amount'] + 1.0)).astype(np.float32)
    f3['bal_to_desired_limit'] = (bal[:, 0] / (df['Desired Credit Limit'] + 1.0)).astype(np.float32)
    suites['exp3_balance_trajectory'] = pd.DataFrame(f3, index=df.index)

    # Exp 4: work-experience anomalies
    f4 = {}
    we = df['Work Experience (months)']
    f4['is_neg_work_exp'] = (we < 0).astype(np.int32)
    f4['work_exp_clipped'] = we.clip(lower=0).astype(np.float32)
    f4['work_exp_bins'] = np.select([we < 0, we <= 12, we <= 36, we <= 120], [0, 1, 2, 3], default=4).astype(np.int32)
    f4['neg_work_x_delinq1m'] = (f4['is_neg_work_exp'] * f1['delinq_1m']).astype(np.int32)
    suites['exp4_work_exp'] = pd.DataFrame(f4, index=df.index)

    # Exp 5: life and employment transitions (application t=0 -> month 12)
    f5 = {}
    f5['trans_married_to_single'] = ((df['app_Marital Status'] == 2) & (df['Marital Status'] == 1)).astype(np.int32)
    f5['trans_single_to_married'] = ((df['app_Marital Status'] == 1) & (df['Marital Status'] == 2)).astype(np.int32)
    f5['trans_ins_corp_to_other'] = ((df['app_Insurance Type'] == 1) & (df['Insurance Type'] != 1)).astype(np.int32)
    f5['trans_ins_other_to_corp'] = ((df['app_Insurance Type'] != 1) & (df['Insurance Type'] == 1)).astype(np.int32)
    f5['trans_comp_size_churn'] = (df['app_Company Size Category'] != df['Company Size Category']).astype(np.int32)
    f5['trans_comp_size_downsize'] = (df['Company Size Category'] > df['app_Company Size Category']).astype(np.int32)
    f5['trans_comp_size_upsize'] = (df['Company Size Category'] < df['app_Company Size Category']).astype(np.int32)
    suites['exp5_transitions'] = pd.DataFrame(f5, index=df.index)

    # Exp 6: income dynamics and verification
    f6 = {}
    inc_diff = df['Total Annual Income'] - df['Declared Annual Income']
    f6['income_diff_jpy'] = inc_diff.astype(np.float32)
    f6['income_ratio'] = (df['Total Annual Income'] / (df['Declared Annual Income'] + 1.0)).astype(np.float32)
    f6['income_increased_flag'] = (inc_diff > 50000).astype(np.int32)
    f6['income_decreased_flag'] = (inc_diff < -50000).astype(np.int32)
    f6['income_stable_flag'] = (inc_diff.abs() <= 50000).astype(np.int32)
    f6['income_proof_submitted'] = df['Income Proof Submitted'].fillna(0).astype(np.int32)
    f6['unverified_income_surge'] = ((f6['income_proof_submitted'] == 0) & (f6['income_increased_flag'] == 1)).astype(np.int32)
    f6['unverified_income_drop'] = ((f6['income_proof_submitted'] == 0) & (f6['income_decreased_flag'] == 1)).astype(np.int32)
    suites['exp6_income_dynamics'] = pd.DataFrame(f6, index=df.index)

    # Exp 7: debt burden, Sōryō Kisei headroom, round-number limits
    f7 = {}
    bal0 = df['Outstanding Loan Balance']
    f7['external_dti'] = (df['Declared Borrowing Amount'] / (df['Declared Annual Income'] + 1.0)).astype(np.float32)
    f7['internal_dti'] = (bal0 / (df['Total Annual Income'] + 1.0)).astype(np.float32)
    f7['total_dti'] = ((bal0 + df['Declared Borrowing Amount']) / (df['Total Annual Income'] + 1.0)).astype(np.float32)
    f7['rent_to_income'] = (df['Rent Burden'] / (df['Total Annual Income'] / 12.0 + 1.0)).astype(np.float32)
    f7['util_desired_limit'] = (bal0 / (df['Desired Credit Limit'] + 1.0)).astype(np.float32)
    f7['declared_borrow_facilities'] = df['Declared Number of Borrowings'].astype(np.float32)
    headroom = df['Total Annual Income'] / 3.0 - bal0 - df['Declared Borrowing Amount']
    f7['soryo_kisei_headroom'] = headroom.astype(np.float32)
    f7['soryo_kisei_breach'] = (headroom < 0).astype(np.int32)
    for lim, tag in ((100000, '100k'), (300000, '300k'), (500000, '500k'), (1000000, '1M')):
        f7[f'dist_to_{tag}'] = (bal0 - lim).abs().astype(np.float32)
    suites['exp7_debt_burden'] = pd.DataFrame(f7, index=df.index)

    # Exp 8: implied interest = Balance_t - Balance_{t-1} + Repay_t - Borrow_t
    f8 = {}
    prev_bal = df['Balance 1 Month Ago'].to_numpy(float)
    interest = df['Outstanding Loan Balance'].to_numpy(float) - prev_bal + ra[:, 0] - ba[:, 0]
    f8['implied_interest_m1'] = interest.astype(np.float32)
    apr = np.where(prev_bal > 10000, (interest / prev_bal) * 12.0 * 100.0, np.nan)
    f8['implied_apr_m1'] = np.clip(apr, -50.0, 100.0).astype(np.float32)
    f8['interest_strain_ratio'] = np.clip(interest / (ra[:, 0] + 1.0), -2.0, 5.0).astype(np.float32)
    suites['exp8_implied_interest'] = pd.DataFrame(f8, index=df.index)
    return suites


def build_stage1_scores(cust: pd.DataFrame, train_ids: set, test_ids: set, n_jobs: int, seed: int = 42) -> pd.DataFrame:
    """Simpler Stage-1 scores used by experiments 10A-10D (all numeric application columns + date parts)."""
    date = pd.Timestamp('2017-12-31') + pd.to_timedelta(cust['ID'] // 10000 - 21184, unit='D')
    cust_d = cust.copy()
    cust_d['orig_dom'], cust_d['orig_dow'], cust_d['orig_month'] = date.dt.day, date.dt.dayofweek, date.dt.month
    closed = (~cust['ID'].isin(train_ids) & ~cust['ID'].isin(test_ids) & (cust['12-Month Default Flag'] == 0))
    feats = [c for c in cust_d.select_dtypes(include=[np.number]).columns if c not in ('ID', '12-Month Default Flag')]
    out = cust[['ID']].copy()
    for name, yy in (('stage1_risk_score', cust['12-Month Default Flag'].values), ('aux_closed', closed.astype(int).values)):
        oof = np.zeros(len(cust), dtype=np.float32)
        for trn, val in StratifiedKFold(5, shuffle=True, random_state=seed).split(cust_d, yy):
            m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=63, verbose=-1, n_jobs=n_jobs,
                                   random_state=seed).fit(cust_d.iloc[trn][feats], yy[trn])
            oof[val] = m.predict_proba(cust_d.iloc[val][feats])[:, 1]
        out[name] = oof
        print(f"  ✓ Stage-1 '{name}' OOF AUC {roc_auc_score(yy, oof):.5f}")
    return out


def run_ablation(n_jobs: int = DEFAULT_N_JOBS):
    cust, train, test = load_and_clean_data()
    y = target(train)
    d = merge_customers(train, cust)
    X_base = d.drop(columns=['ID', '24-Month Default Flag'])
    suites = build_feature_suites(d)
    aux = d[['ID']].merge(build_stage1_scores(cust, set(train['ID']), set(test['ID']), n_jobs), on='ID').drop(columns='ID')
    folds = make_folds(y, 5, 42)
    kw = dict(y=y, folds=folds, n_jobs=n_jobs)
    lgb_eval = lambda name, X: evaluate(name, 'lgb', LGB_ABLATION, X, **kw)

    results = []
    print("\n" + "=" * 100 + "\nFEATURE-FAMILY ABLATIONS (identical 5 folds, seed 42)\n" + "=" * 100)
    base_row, _ = lgb_eval("Exp 0: Baseline (RAW + Application)", X_base)
    results.append(base_row)

    all_fe = ['exp1_delinquency', 'exp2_decumulated', 'exp3_balance_trajectory', 'exp4_work_exp',
              'exp5_transitions', 'exp6_income_dynamics', 'exp7_debt_burden']
    experiments = [
        ("Exp 1: + Delinquency Features", ['exp1_delinquency']),
        ("Exp 2: + De-Cumulated Monthly Series", ['exp2_decumulated']),
        ("Exp 3: + Balance Trajectories", ['exp3_balance_trajectory']),
        ("Exp 4: + Work Experience Anomalies", ['exp4_work_exp']),
        ("Exp 5: + Life & Job Transitions", ['exp5_transitions']),
        ("Exp 6: + Income Dynamics & Proof", ['exp6_income_dynamics']),
        ("Exp 7: + Debt Burden & Statutory Headroom", ['exp7_debt_burden']),
        ("Exp 8: + Implied Interest Rate", ['exp8_implied_interest']),
        ("Exp 9D: Baseline + Work Exp & Transitions", ['exp4_work_exp', 'exp5_transitions']),
        ("Exp 9E: Baseline + Income & Debt Burden", ['exp6_income_dynamics', 'exp7_debt_burden']),
        ("Exp 9F: Baseline + Core Triad (1, 2, 3)", ['exp1_delinquency', 'exp2_decumulated', 'exp3_balance_trajectory']),
        ("Exp 9G: Baseline + All Validated Domain FE", all_fe),
    ]
    for name, keys in experiments:
        results.append(lgb_eval(name, pd.concat([X_base] + [suites[k] for k in keys], axis=1))[0])

    for name, cols in (("Exp 10A: Baseline + stage1_risk_score", ['stage1_risk_score']),
                       ("Exp 10B: Baseline + aux_closed", ['aux_closed']),
                       ("Exp 10C: Baseline + Both Twin Aux Scores", ['stage1_risk_score', 'aux_closed'])):
        results.append(lgb_eval(name, pd.concat([X_base, aux[cols]], axis=1))[0])

    X_full = pd.concat([X_base] + [suites[k] for k in all_fe] + [aux[['stage1_risk_score', 'aux_closed']]], axis=1)
    row, oof_lgb = lgb_eval("Exp 10D: All Validated FE + Twin Aux", X_full)
    results.append(row)

    print("\n" + "=" * 100 + "\nMODEL COMPARISON ON THE EXP 10D FEATURE SET\n" + "=" * 100)
    row_cat, oof_cat = evaluate("Model Comp: CatBoost", 'cat', PARAMS['cat'], X_full, **kw)
    row_xgb, oof_xgb = evaluate("Model Comp: XGBoost CPU Hist", 'xgb', PARAMS['xgb'], X_full, **kw)
    results += [row_cat, row_xgb]

    ranks = [rank_normalize(o) for o in (oof_lgb, oof_cat, oof_xgb)]
    best_auc, best_w = 0.0, None
    for w_lgb in np.linspace(0.4, 0.9, 11):
        for w_cat in np.linspace(0.0, 1.0 - w_lgb, 11):
            w = (w_lgb, w_cat, max(0.0, 1.0 - w_lgb - w_cat))
            s = roc_auc_score(y, sum(wi * r for wi, r in zip(w, ranks)))
            if s > best_auc:
                best_auc, best_w = s, w
    blend = sum(wi * r for wi, r in zip(best_w, ranks))
    results.append(dict(experiment_name=f"Model Comp: Simplex Rank Blend (LGB:{best_w[0]:.2f}, CAT:{best_w[1]:.2f}, "
                                        f"XGB:{best_w[2]:.2f})", num_features=X_full.shape[1], oof_roc_auc=best_auc,
                        oof_pr_auc=average_precision_score(y, blend)))
    print(f"★ Rank blend {best_w}: OOF AUC {best_auc:.5f}")

    df = pd.DataFrame(results)
    df['delta_auc_vs_base'] = (df['oof_roc_auc'] - base_row['oof_roc_auc']).round(5)
    df['delta_prauc_vs_base'] = (df['oof_pr_auc'] - base_row['oof_pr_auc']).round(5)
    df.to_csv(RESULTS_CSV, index=False)
    EXPERIMENT_OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'ID': train['ID'], 'true_target': y, 'oof_lgb_full': oof_lgb, 'oof_cat': oof_cat,
                  'oof_xgb': oof_xgb, 'oof_ensemble_blend': blend}).to_csv(OOF_CSV, index=False)
    print(f"\n✓ Results: {RESULTS_CSV}\n✓ OOF predictions: {OOF_CSV}\n  (figures: python run.py experiment ablation-plots)")


def run_aux_ab_test(n_jobs: int = DEFAULT_N_JOBS):
    """Paired 5-fold A/B test: unified features with vs without the Stage-1 auxiliary scores."""
    cust, train, test = load_and_clean_data()
    X, _, y, _, _ = build_features(train, test, cust, 'unified', n_jobs=n_jobs)
    params = dict(n_estimators=4000, learning_rate=0.02, num_leaves=63, max_depth=8, min_child_samples=300,
                  colsample_bytree=0.30, reg_lambda=10.0, subsample=0.8, subsample_freq=1, verbose=-1,
                  early_stopping=200)
    folds = make_folds(y, 5, 42)
    no_aux = [c for c in X.columns if c not in ('aux_def12', 'aux_closed')]
    row_a, _ = evaluate("A: without auxiliary scores", 'lgb', params, X[no_aux], y, folds, n_jobs=n_jobs)
    row_b, _ = evaluate("B: with auxiliary scores", 'lgb', params, X, y, folds, n_jobs=n_jobs)
    a = [row_a[f'fold{i}_auc'] for i in range(5)]
    b = [row_b[f'fold{i}_auc'] for i in range(5)]
    t, p = stats.ttest_rel(b, a)
    print(f"\n★ Paired t-test over folds: mean ΔAUC (B - A) = {np.mean(np.subtract(b, a)):+.5f} "
          f"(t = {t:.3f}, p = {p:.4f}); OOF ΔAUC = {row_b['oof_roc_auc'] - row_a['oof_roc_auc']:+.5f}")


def make_ablation_plots():
    """fig15 (ablation bars), fig16 (OOF ROC/PR curves), fig17 (calibration + score densities)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import precision_recall_curve, roc_curve

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RESULTS_CSV)
    keep = ~df['experiment_name'].str.startswith('Exp 9') | df['experiment_name'].str.contains('9F|9G')
    df = df[keep]
    fig, ax = plt.subplots(figsize=(14, 8), dpi=150)
    colors = ['#10b981' if d > 0.005 else '#3b82f6' if d > 0 else '#64748b' if d == 0 else '#ef4444'
              for d in df['delta_auc_vs_base']]
    bars = ax.barh(np.arange(len(df)), df['oof_roc_auc'], color=colors, height=0.65, edgecolor='black', linewidth=0.5)
    base = df.iloc[0]['oof_roc_auc']
    ax.axvline(base, color='#ef4444', linestyle='--', linewidth=1.5, label=f'Baseline AUC ({base:.5f})')
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df['experiment_name'].str.replace('Exp ', 'E').str.replace('Model Comp: ', ''), fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0.725, 0.748)
    ax.set_xlabel('5-Fold Out-of-Fold ROC-AUC (fold-to-fold std ≈ ±0.008)', fontsize=12, fontweight='bold')
    ax.set_title('Feature-Family Ablation & Model Comparison (identical folds)', fontsize=14, fontweight='bold')
    for bar, (_, r) in zip(bars, df.iterrows()):
        ax.text(r['oof_roc_auc'] + 0.0003, bar.get_y() + bar.get_height() / 2,
                f" {r['oof_roc_auc']:.5f} ({r['delta_auc_vs_base']:+.4f}) | PR: {r['oof_pr_auc']:.4f}",
                va='center', fontsize=9)
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'fig15_experiment_ablation_comparison.png', bbox_inches='tight')
    plt.close()

    if not OOF_CSV.exists():
        print(f"Saved fig15 only; run the ablation first to create {OOF_CSV}")
        return
    oof = pd.read_csv(OOF_CSV)
    y = oof['true_target'].values
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
    for name, col, color in (('LightGBM (Exp 10D)', 'oof_lgb_full', '#2563eb'), ('CatBoost', 'oof_cat', '#8b5cf6'),
                             ('XGBoost', 'oof_xgb', '#f59e0b'), ('Rank blend', 'oof_ensemble_blend', '#10b981')):
        p = oof[col].values
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        ax_roc.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC = {roc_auc_score(y, p):.5f})")
        ax_pr.plot(rec, prec, color=color, linewidth=2, label=f"{name} (PR-AUC = {average_precision_score(y, p):.5f})")
    ax_roc.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax_pr.axhline(y.mean(), color='k', linestyle='--', alpha=0.5, label=f'Base rate ({y.mean():.2%})')
    for a, title, xl, yl in ((ax_roc, 'Out-of-fold ROC', 'False positive rate', 'True positive rate'),
                             (ax_pr, 'Out-of-fold precision-recall', 'Recall', 'Precision')):
        a.set_title(title, fontsize=12, fontweight='bold')
        a.set_xlabel(xl)
        a.set_ylabel(yl)
        a.legend()
        a.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'fig16_roc_and_pr_curves_ablation.png', bbox_inches='tight')
    plt.close()

    # The blend is a rank score, so it is Platt-calibrated before the reliability diagram
    p_cal, _ = platt_calibrate(oof['oof_ensemble_blend'].values, oof['oof_ensemble_blend'].values[:1], y)
    fig, (ax_cal, ax_dist) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
    prob_true, prob_pred = calibration_curve(y, p_cal, n_bins=10, strategy='quantile')
    ax_cal.plot(prob_pred, prob_true, marker='o', linewidth=2, color='#10b981', label='Platt-calibrated rank blend')
    lim = max(prob_pred.max(), prob_true.max()) * 1.05
    ax_cal.plot([0, lim], [0, lim], 'k--', alpha=0.5, label='Perfect calibration')
    ax_cal.set_title('Reliability diagram (10 quantile bins)', fontsize=12, fontweight='bold')
    ax_cal.set_xlabel('Mean predicted probability')
    ax_cal.set_ylabel('Observed default rate')
    ax_cal.legend(loc='upper left')
    sns.kdeplot(p_cal[y == 0], ax=ax_dist, label='Non-defaulters', color='#3b82f6', fill=True, alpha=0.3, clip=(0, 1))
    sns.kdeplot(p_cal[y == 1], ax=ax_dist, label='Defaulters', color='#ef4444', fill=True, alpha=0.3, clip=(0, 1))
    ax_dist.set_title('Calibrated probability density by class', fontsize=12, fontweight='bold')
    ax_dist.set_xlabel('Predicted default probability')
    ax_dist.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / 'fig17_calibration_and_risk_distributions.png', bbox_inches='tight')
    plt.close()
    print(f"✓ Saved fig15-fig17 to {PLOTS_DIR}")
