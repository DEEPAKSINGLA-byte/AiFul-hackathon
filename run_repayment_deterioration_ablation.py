"""
=====================================================================================
AIFUL CREDIT DEFAULT: CONTROLLED REPAYMENT DETERIORATION ABLATION SUITE
=====================================================================================
Rigorous 5-fold stratified cross-validation on 93,987 clean training observations:
1. Baseline Reference (Established 199 features)
2. Individual Feature Ablations:
   - Exp B: + repay_to_outstanding_balance
   - Exp C: + repay_volatility_cv
   - Exp D: + repay_ratio_m1_to_hist
   - Exp E: + repay_dropped_to_zero
   - Exp F: + All 4 combined
3. Strict Month-12 Compliance Comparison:
   - Exp G: Strict Month-12 Baseline (Excluding Outstanding Loan Balance & Month-13 features)
   - Exp H: Strict Month-12 + Repayment Deterioration Features
4. Outputs:
   - Per-fold ROC-AUC and PR-AUC with fold mean and std
   - Deltas against baseline
   - Saved OOF predictions CSV with customer IDs and fold indices for reproducibility
=====================================================================================
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

os.environ['OMP_NUM_THREADS'] = '24'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets") if os.path.exists(os.path.join(BASE_DIR, "datasets")) else os.path.join(BASE_DIR, "data")
RUNS_DIR = os.path.join(BASE_DIR, "runs")
os.makedirs(RUNS_DIR, exist_ok=True)

from aiful.data import load_and_clean_data
from aiful.features import build_features, window_cols, monthly_increments, BAL_COLS

print("=" * 90)
print("CONTROLLED ABLATION SUITE: REPAYMENT DETERIORATION & STRICT MONTH-12 BENCHMARK")
print("Protocol: Fixed 5-Fold Stratified Split (Seed 42) on all 93,987 Clean Records")
print("=" * 90)

t_start = time.time()

# 1. Load Data
cust, train, test = load_and_clean_data(verbose=False)
TARGET = '24-Month Default Flag'
y = train[TARGET].astype(int).values
N_TRAIN = len(train)
train_ids = train['ID'].values

# Fixed 5-fold split
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(train, y))

# Build base post_eda features (before deterioration features)
print("\n[Step 1/3] Building Full Feature Matrix...")
X_full, Xt_full, feature_names, _, _ = build_features(train, test, cust, 'post_eda', n_jobs=24, verbose=False)

# Identify the 4 repayment deterioration features
new_fe_cols = ['repay_to_outstanding_balance', 'repay_volatility_cv', 'repay_ratio_m1_to_hist', 'repay_dropped_to_zero']
base_cols = [c for c in X_full.columns if c not in new_fe_cols]

# Identify month-13 / post-reference columns for strict Month-12 experiment
m13_cols = ['Outstanding Loan Balance', 'm13_dec_to_med', 'm13_dec_minus_mean', 'm13_stalled', 'm13_on_track', 'm13_x_dom', 'post_ref_days', 'post_ref_netflow_est']
strict_m12_base_cols = [c for c in base_cols if c not in m13_cols]

print(f"  * Total Feature Columns Available: {X_full.shape[1]}")
print(f"  * Baseline Columns (Pre-Deterioration): {len(base_cols)}")
print(f"  * Strict Month-12 Baseline Columns: {len(strict_m12_base_cols)}")

# Fixed LightGBM parameters for fair comparisons across all configurations
lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'learning_rate': 0.03,
    'num_leaves': 40,
    'max_depth': 7,
    'min_child_samples': 80,
    'subsample': 0.80,
    'colsample_bytree': 0.50,
    'reg_lambda': 2.0,
    'n_estimators': 2000,
    'n_jobs': 24,
    'verbose': -1
}

def evaluate_configuration(feature_subset, config_name):
    t_cfg = time.time()
    X_sub = X_full[feature_subset]
    
    oof_preds = np.zeros(N_TRAIN, dtype=np.float32)
    fold_aucs = []
    fold_praucs = []
    
    for fold, (trn_idx, val_idx) in enumerate(folds):
        X_tr, y_tr = X_sub.iloc[trn_idx], y[trn_idx]
        X_val, y_val = X_sub.iloc[val_idx], y[val_idx]
        
        clf = lgb.LGBMClassifier(**lgb_params, random_state=42 + fold)
        clf.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False)]
        )
        val_p = clf.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = val_p
        
        f_auc = roc_auc_score(y_val, val_p)
        f_prauc = average_precision_score(y_val, val_p)
        fold_aucs.append(f_auc)
        fold_praucs.append(f_prauc)
        
    overall_auc = roc_auc_score(y, oof_preds)
    overall_prauc = average_precision_score(y, oof_preds)
    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)
    mean_prauc = np.mean(fold_praucs)
    std_prauc = np.std(fold_praucs)
    
    elapsed = time.time() - t_cfg
    print(f"  * {config_name:<42} | OOF AUC: {overall_auc:.5f} (Fold Mean: {mean_auc:.5f} ± {std_auc:.5f}) | PR-AUC: {overall_prauc:.5f} | Time: {elapsed:4.1f}s")
    
    return {
        'name': config_name,
        'n_features': len(feature_subset),
        'oof_auc': overall_auc,
        'fold_mean_auc': mean_auc,
        'fold_std_auc': std_auc,
        'oof_prauc': overall_prauc,
        'fold_mean_prauc': mean_prauc,
        'fold_std_prauc': std_prauc,
        'fold_aucs': fold_aucs,
        'fold_praucs': fold_praucs,
        'oof_preds': oof_preds
    }

# -----------------------------------------------------------------------------
# Run Controlled Experiments
# -----------------------------------------------------------------------------
print("\n[Step 2/3] Running Controlled Ablation Suite across Fixed 5-Fold Splits...")

experiments = [
    (base_cols, "Exp A: Baseline Reference"),
    (base_cols + ['repay_to_outstanding_balance'], "Exp B: + repay_to_outstanding_balance"),
    (base_cols + ['repay_volatility_cv'], "Exp C: + repay_volatility_cv"),
    (base_cols + ['repay_ratio_m1_to_hist'], "Exp D: + repay_ratio_m1_to_hist"),
    (base_cols + ['repay_dropped_to_zero'], "Exp E: + repay_dropped_to_zero"),
    (base_cols + new_fe_cols, "Exp F: + All 4 Combined"),
    (strict_m12_base_cols, "Exp G: Strict Month-12 Baseline (No M13)"),
    (strict_m12_base_cols + [c for c in new_fe_cols if c != 'repay_to_outstanding_balance'], "Exp H: Strict Month-12 + Deterioration (No M13)")
]

results = []
oof_dict = {}

for feat_list, name in experiments:
    res = evaluate_configuration(feat_list, name)
    results.append(res)
    oof_dict[name] = res['oof_preds']

# -----------------------------------------------------------------------------
# Formatted Scoreboard & Statistical Deltas
# -----------------------------------------------------------------------------
print("\n[Step 3/3] Compiling Exact Comparison Scoreboard & Deltas...")
base_res = results[0]
strict_base_res = results[6]

scoreboard_rows = []
for r in results:
    if "Strict" in r['name']:
        ref = strict_base_res
    else:
        ref = base_res
    delta_auc = r['oof_auc'] - ref['oof_auc']
    delta_prauc = r['oof_prauc'] - ref['oof_prauc']
    
    scoreboard_rows.append({
        'Experiment': r['name'],
        'Features': r['n_features'],
        'OOF ROC-AUC': f"{r['oof_auc']:.5f}",
        'Fold Mean ± Std': f"{r['fold_mean_auc']:.5f} ± {r['fold_std_auc']:.5f}",
        'Δ ROC-AUC': f"{delta_auc:+.5f}",
        'OOF PR-AUC': f"{r['oof_prauc']:.5f}",
        'Δ PR-AUC': f"{delta_prauc:+.5f}",
        'F1 AUC': f"{r['fold_aucs'][0]:.5f}",
        'F2 AUC': f"{r['fold_aucs'][1]:.5f}",
        'F3 AUC': f"{r['fold_aucs'][2]:.5f}",
        'F4 AUC': f"{r['fold_aucs'][3]:.5f}",
        'F5 AUC': f"{r['fold_aucs'][4]:.5f}"
    })

score_df = pd.DataFrame(scoreboard_rows)
print("\n" + score_df[['Experiment', 'Features', 'OOF ROC-AUC', 'Δ ROC-AUC', 'OOF PR-AUC', 'Δ PR-AUC', 'Fold Mean ± Std']].to_string(index=False))

# Save OOF predictions with Customer IDs and Fold Indices for 100% reproducibility
oof_export = pd.DataFrame({
    'ID': train_ids,
    'true_target': y,
    'fold': np.zeros(N_TRAIN, dtype=int)
})
for fold, (_, val_idx) in enumerate(folds):
    oof_export.loc[val_idx, 'fold'] = fold + 1

for r in results:
    col_clean = r['name'].split(':')[0].replace(' ', '_').lower()
    oof_export[col_clean] = r['oof_preds']

out_oof_path = os.path.join(RUNS_DIR, "oof_repayment_deterioration_ablation.csv")
oof_export.to_csv(out_oof_path, index=False)
print(f"\n✓ Saved Full OOF Predictions with IDs and Fold Indices: {out_oof_path}")

out_score_path = os.path.join(RUNS_DIR, "repayment_deterioration_ablation_scoreboard.csv")
score_df.to_csv(out_score_path, index=False)
print(f"✓ Saved Scoreboard: {out_score_path}")

total_elapsed = time.time() - t_start
print(f"\n★ CONTROLLED ABLATION SUITE COMPLETED IN {total_elapsed/60:.2f} MINUTES!")
