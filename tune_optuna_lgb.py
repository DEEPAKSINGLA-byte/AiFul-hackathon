#!/usr/bin/env python3
"""
AIFUL Credit Default Prediction Hackathon
Optuna Hyperparameter Tuning Pipeline for Grandmaster LightGBM
Executes strictly on Remote 24-Thread Server (Zero Local Compute)
"""

import sys
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb
import optuna

from src.data import load_and_clean_data
from src.auxiliary import train_twin_auxiliary
from src.features import build_unified_features

optuna.logging.set_verbosity(optuna.logging.WARNING)

N_SPLITS = 5
SEED = 42
N_JOBS = 24
N_TRIALS = 35

print("=" * 80)
print("AIFUL CREDIT DEFAULT: OPTUNA HYPERPARAMETER TUNING (REMOTE COMPUTE)")
print(f"Workers: {N_JOBS} Threads | Trials: {N_TRIALS} | Sampler: Multivariate TPE")
print("=" * 80)

# 1. Load Data
cust, train, test = load_and_clean_data(data_dir='datasets')
train_ids = set(train['ID'])
test_ids = set(test['ID'])
aux_df = train_twin_auxiliary(cust, train_ids, test_ids, n_splits=5, seed=42, n_jobs=N_JOBS)

X, tr_ids = build_unified_features(train, cust, aux_df)
Xt, te_ids = build_unified_features(test, cust, aux_df)
y = train['24-Month Default Flag'].astype(int).values

# 2. Add Advanced Interaction Features (0.75456 proven recipe)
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

print(f"✓ Feature Matrix Ready: Train {X_adv.shape} | Test {Xt_adv.shape}")

# Fixed Stratified Folds
folds = list(StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED).split(X_adv, y))

# 3. Define Optuna Objective Function
def objective(trial):
    num_leaves = trial.suggest_int('num_leaves', 28, 56)
    max_depth = trial.suggest_int('max_depth', 5, 8)
    min_child_samples = trial.suggest_int('min_child_samples', 50, 150)
    colsample_bytree = trial.suggest_float('colsample_bytree', 0.35, 0.60, step=0.05)
    subsample = trial.suggest_float('subsample', 0.70, 0.90, step=0.05)
    reg_lambda = trial.suggest_float('reg_lambda', 1.0, 15.0, log=True)
    reg_alpha = trial.suggest_float('reg_alpha', 0.0, 5.0)
    cat_smooth = trial.suggest_float('cat_smooth', 10.0, 80.0)
    cat_l2 = trial.suggest_float('cat_l2', 1.0, 25.0)
    
    oof = np.zeros(len(y), dtype=np.float32)
    
    params = dict(
        n_estimators=3500,
        learning_rate=0.03,
        num_leaves=num_leaves,
        max_depth=max_depth,
        min_child_samples=min_child_samples,
        colsample_bytree=colsample_bytree,
        subsample=subsample,
        subsample_freq=1,
        reg_lambda=reg_lambda,
        reg_alpha=reg_alpha,
        cat_smooth=cat_smooth,
        cat_l2=cat_l2,
        verbose=-1,
        n_jobs=N_JOBS,
        random_state=SEED
    )
    
    for trn_idx, val_idx in folds:
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_adv.iloc[trn_idx], y[trn_idx],
            eval_set=[(X_adv.iloc[val_idx], y[val_idx])],
            categorical_feature=valid_cats,
            callbacks=[lgb.early_stopping(150, verbose=False)]
        )
        oof[val_idx] = m.predict_proba(X_adv.iloc[val_idx])[:, 1]
        
    auc = roc_auc_score(y, oof)
    prauc = average_precision_score(y, oof)
    print(f"  Trial {trial.number:2d}: AUC = {auc:.5f} | PR-AUC = {prauc:.5f} | leaves={num_leaves}, depth={max_depth}, colsample={colsample_bytree:.2f}, reg_lambda={reg_lambda:.2f}")
    return auc

# 4. Execute Optuna Study
sampler = optuna.samplers.TPESampler(seed=SEED, multivariate=True)
study = optuna.create_study(direction="maximize", sampler=sampler)

# Enqueue our proven baseline parameters as Trial 0
study.enqueue_trial({
    'num_leaves': 40,
    'max_depth': 7,
    'min_child_samples': 80,
    'colsample_bytree': 0.50,
    'subsample': 0.80,
    'reg_lambda': 2.0,
    'reg_alpha': 0.0,
    'cat_smooth': 10.0,
    'cat_l2': 10.0
})

print(f"\n--- Starting Optuna Tuning Study ({N_TRIALS} Trials) ---")
study.optimize(objective, n_trials=N_TRIALS)

best_params = study.best_params
best_score = study.best_value
print("\n" + "=" * 60)
print(f"★ OPTUNA TUNING COMPLETE!")
print(f"★ Best Single-Seed 5-Fold ROC-AUC: {best_score:.5f}")
print("★ Optimal Parameters:")
for k, v in best_params.items():
    print(f"    '{k}': {v}")
print("=" * 60)

# Save best parameters
with open('best_optuna_params.json', 'w') as f:
    json.dump(best_params, f, indent=2)

# 5. Train 3-Seed Bagged Ensemble with Best Optuna Parameters
print("\n--- Training Final 3-Seed Ensemble with Tuned Parameters [Seeds: 42, 100, 2026] ---")
t0 = time.time()
SEEDS = [42, 100, 2026]
oof_tuned = np.zeros(len(y), dtype=np.float32)
test_tuned = np.zeros(len(Xt_adv), dtype=np.float32)

tuned_lgb_params = dict(
    n_estimators=4500,
    learning_rate=0.025,
    num_leaves=best_params['num_leaves'],
    max_depth=best_params['max_depth'],
    min_child_samples=best_params['min_child_samples'],
    colsample_bytree=best_params['colsample_bytree'],
    subsample=best_params['subsample'],
    subsample_freq=1,
    reg_lambda=best_params['reg_lambda'],
    reg_alpha=best_params['reg_alpha'],
    cat_smooth=best_params['cat_smooth'],
    cat_l2=best_params['cat_l2'],
    verbose=-1,
    n_jobs=N_JOBS
)

for s_idx, s in enumerate(SEEDS):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
    oof_s = np.zeros(len(y), dtype=np.float32)
    test_s = np.zeros(len(Xt_adv), dtype=np.float32)
    
    tuned_lgb_params['random_state'] = s
    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_adv, y)):
        m = lgb.LGBMClassifier(**tuned_lgb_params)
        m.fit(
            X_adv.iloc[trn_idx], y[trn_idx],
            eval_set=[(X_adv.iloc[val_idx], y[val_idx])],
            categorical_feature=valid_cats,
            callbacks=[lgb.early_stopping(200, verbose=False)]
        )
        oof_s[val_idx] = m.predict_proba(X_adv.iloc[val_idx])[:, 1]
        test_s += m.predict_proba(Xt_adv)[:, 1] / 5.0
        
    auc_s = roc_auc_score(y, oof_s)
    oof_tuned += oof_s / len(SEEDS)
    test_tuned += test_s / len(SEEDS)
    print(f"  Seed {s} ({s_idx+1}/3): OOF AUC = {auc_s:.5f}")

final_tuned_auc = roc_auc_score(y, oof_tuned)
final_tuned_prauc = average_precision_score(y, oof_tuned)

print("\n" + "=" * 70)
print(f"★ TUNED 3-SEED LIGHTGBM OOF ROC-AUC: {final_tuned_auc:.5f} | PR-AUC: {final_tuned_prauc:.5f} ({time.time()-t0:.1f}s)")
print("=" * 70)

# Save Tuned Submission
sub_dir = Path('submissions')
sub_dir.mkdir(parents=True, exist_ok=True)
sub_path = sub_dir / f'sub_optuna_tuned_3seed_lgb_auc_{final_tuned_auc:.5f}.csv'
pd.DataFrame({'ID': te_ids.values, '24-Month Default Flag': test_tuned}).to_csv(sub_path, index=False)
print(f"✓ Saved tuned submission to: {sub_path.resolve()}")
print(f"  Rows: {len(test_tuned):,} | Mean Prob: {test_tuned.mean():.4f} | Range: [{test_tuned.min():.4f}, {test_tuned.max():.4f}]")
