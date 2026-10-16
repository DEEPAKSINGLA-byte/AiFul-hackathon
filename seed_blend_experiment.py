import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb

from src.data import load_and_clean_data
from src.auxiliary import train_twin_auxiliary
from src.features import build_unified_features

cust, train, test = load_and_clean_data(data_dir='datasets')
train_ids = set(train['ID'])
test_ids = set(test['ID'])
aux_df = train_twin_auxiliary(cust, train_ids, test_ids, n_splits=5, seed=42, n_jobs=24)

X, tr_ids = build_unified_features(train, cust, aux_df)
Xt, te_ids = build_unified_features(test, cust, aux_df)
y = train['24-Month Default Flag'].astype(int).values

def add_advanced_features(df):
    f = pd.DataFrame(index=df.index)
    dom = df['orig_dom']
    f['dist_to_payday'] = (dom - 25).abs().astype(np.float32)
    f['is_month_end_app'] = (dom >= 24).astype(np.int32)
    inc = df['Total Annual Income'].clip(lower=100000)
    bal = df['Outstanding Loan Balance']
    repay1 = df['Repayment Amount (Past 1 Month)']
    borrow1 = df['Additional Borrowing Amount (Past 1 Month)']
    f['repay_to_income_ann'] = (repay1 * 12.0 / inc).astype(np.float32)
    f['borrow_to_income_ann'] = (borrow1 * 12.0 / inc).astype(np.float32)
    f['net_cashflow_to_inc'] = ((borrow1 - repay1) * 12.0 / inc).astype(np.float32)
    f['legal_cap_utilization'] = (bal / (inc / 3.0 + 1.0)).astype(np.float32)
    f['severe_overleverage'] = (f['legal_cap_utilization'] > 0.95).astype(np.int32)
    f['delinq_x_overleverage'] = (df['delinq_1m'] * f['severe_overleverage']).astype(np.int32)
    f['delinq_x_unverified_inc'] = (df['delinq_1m'] * df['unverified_inc_surge']).astype(np.int32)
    f['delinq_x_neg_work'] = (df['delinq_1m'] * df['is_negative_work_experience']).astype(np.int32)
    f['delinq_momentum'] = (df['delinq_2m'] - df['delinq_1m']).astype(np.int32)
    f['flat_x_breach'] = (df['flat_run_recent'] * df['soryo_kisei_breach']).astype(np.float32)
    return f

X_adv = pd.concat([X, add_advanced_features(X)], axis=1)
Xt_adv = pd.concat([Xt, add_advanced_features(Xt)], axis=1)

CAT_COLS = [
    'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
    'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
    'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag',
    'Income Proof Submitted'
]
valid_cats = [c for c in CAT_COLS if c in X_adv.columns]
for c in valid_cats:
    X_adv[c] = X_adv[c].fillna(-1).astype(int)
    Xt_adv[c] = Xt_adv[c].fillna(-1).astype(int)

SEEDS = [42, 100, 2026]
oof_total = np.zeros(len(y), dtype=np.float32)
test_total = np.zeros(len(Xt_adv), dtype=np.float32)

t0 = time.time()
for s_idx, s in enumerate(SEEDS):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
    oof_s = np.zeros(len(y), dtype=np.float32)
    test_s = np.zeros(len(Xt_adv), dtype=np.float32)
    
    lgb_params = dict(
        n_estimators=4500, learning_rate=0.025, num_leaves=40, max_depth=7,
        min_child_samples=80, colsample_bytree=0.50, reg_lambda=2.0, subsample=0.8,
        subsample_freq=1, verbose=-1, n_jobs=24, random_state=s
    )
    
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_adv, y)):
        m = lgb.LGBMClassifier(**lgb_params)
        m.fit(
            X_adv.iloc[trn_idx], y[trn_idx],
            eval_set=[(X_adv.iloc[val_idx], y[val_idx])],
            categorical_feature=valid_cats,
            callbacks=[lgb.early_stopping(200, verbose=False)]
        )
        oof_s[val_idx] = m.predict_proba(X_adv.iloc[val_idx])[:, 1]
        test_s += m.predict_proba(Xt_adv)[:, 1] / 5.0
        
    auc_s = roc_auc_score(y, oof_s)
    oof_total += oof_s / len(SEEDS)
    test_total += test_s / len(SEEDS)
    running_auc = roc_auc_score(y, oof_total * len(SEEDS) / (s_idx + 1))
    print(f'Seed {s} ({s_idx+1}/{len(SEEDS)}): OOF AUC = {auc_s:.5f} | Running Multi-Seed Blend AUC = {running_auc:.5f}')

final_auc = roc_auc_score(y, oof_total)
final_prauc = average_precision_score(y, oof_total)
print('='*70)
print(f'★ 3-SEED LIGHTGBM ENSEMBLE OOF ROC-AUC: {final_auc:.5f} | PR-AUC: {final_prauc:.5f} ({time.time()-t0:.1f}s)')
print('='*70)

# Save distinct submission
sub = pd.DataFrame({'ID': te_ids.values, '24-Month Default Flag': test_total})
out_path = Path(f'submissions/sub_3seed_lgb_auc_{final_auc:.5f}.csv')
sub.to_csv(out_path, index=False)
print(f'Saved distinct submission to: {out_path}')
