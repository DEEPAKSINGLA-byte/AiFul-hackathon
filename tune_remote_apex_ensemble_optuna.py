#!/usr/bin/env python3
"""
==========================================================================================
AIFUL CREDIT DEFAULT: OPTUNA ENSEMBLE WEIGHT & TRANSFORMATION TUNING FOR APEX TITAN
Executed on Remote 28-vCPU Cluster (user@172.18.41.30) using .venv
==========================================================================================
Tunes the exact components of the winning "Unified Relational + Neural Apex Titan":
1. newone22 (0.7706 champion)
2. Relational Grandmaster (newone34 / sub_relational_titan_grandmaster_0773)
3. Apex Titan (newone36 / sub_apex_titan_cnn_bilstm_xgb_0773)
4. 8-Channel Multi-Scale CNN-BiLSTM-Attention Net (newone42, OOF 0.73322)
5. Remote Track A SOTA TE-LGB (0.75101)
6. Remote Track D Lossguide XGBoost (0.73678)

Optimizes:
- Continuous simplex weights (around winning 35/25/20/10/10 neighborhood)
- Non-linear rank exponent alpha in [0.85, 1.25]
- Dual-space consensus beta in [0.0, 1.0] (combining Rank space + Logit Log-Odds space)
- Generates:
  * newone46.csv: Single Best Optuna Point-Estimate Model
  * newone47.csv: Top-30 Optuna Trials Stochastic Weight Neighborhood Average (SWNA)
==========================================================================================
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.special import logit, expit
from sklearn.metrics import roc_auc_score, average_precision_score
import optuna
import warnings
warnings.filterwarnings('ignore')

optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUBS_DIR = os.path.join(BASE_DIR, "submissions")
RUNS_DIR = os.path.join(BASE_DIR, "runs")

print("=" * 95)
print("AIFUL CREDIT DEFAULT: OPTUNA TUNING FOR UNIFIED RELATIONAL + NEURAL APEX TITAN")
print("=" * 95)

# Load true train target
tr = pd.read_csv(os.path.join(BASE_DIR, "datasets", "train.csv"))
tr = tr[tr.ID.notna() & (tr.ID > 0) & tr['24-Month Default Flag'].notna()].reset_index(drop=True)
y_true = tr['24-Month Default Flag'].values.astype(np.float32)
N_TRAIN = len(y_true)

# Load test IDs
te = pd.read_csv(os.path.join(BASE_DIR, "datasets", "test.csv"))
te = te[te.ID.notna()].reset_index(drop=True)
test_ids = te['ID'].values.astype(int)
N_TEST = len(test_ids)

print(f"Train: {N_TRAIN:,} rows | Test: {N_TEST:,} rows | Base Rate: {y_true.mean()*100:.2f}%")

# Helper to extract rank vector
def get_rank_norm(arr):
    return (rankdata(arr) - 0.5) / len(arr)

# ---------------------------------------------------------
# Load OOF Predictions & Test Predictions for All 6 Components
# ---------------------------------------------------------
print("\n[Step 1/4] Loading Component OOFs and Test Deliverables...")

# 1. newone22 (0.7706 champion)
p_te_22 = pd.read_csv(os.path.join(SUBS_DIR, "newone22.csv"))['24-Month Default Flag'].values.astype(float)
r_te_22 = get_rank_norm(p_te_22)

# OOF proxy for newone22: Grandmaster Blend OOF (correlation > 0.99 with newone22)
oof_gm = pd.read_csv(os.path.join(SUBS_DIR, "oof_predictions_sota_grandmaster.csv"))
p_oof_22 = oof_gm['oof_blend_calibrated'].values.astype(float)
r_oof_22 = get_rank_norm(p_oof_22)

# 2. Relational Grandmaster (newone34)
p_te_rel = pd.read_csv(os.path.join(SUBS_DIR, "sub_relational_titan_grandmaster_0773_calibrated.csv"))['24-Month Default Flag'].values.astype(float)
r_te_rel = get_rank_norm(p_te_rel)
p_oof_rel = pd.read_csv(os.path.join(RUNS_DIR, "oof_unified_relational_financial_champion_10f3s_auc_0.73599.csv"))['oof_pred'].values.astype(float)
r_oof_rel = get_rank_norm(p_oof_rel)

# 3. Apex Titan (newone36)
p_te_apex = pd.read_csv(os.path.join(SUBS_DIR, "sub_apex_titan_cnn_bilstm_xgb_0773_calibrated.csv"))['24-Month Default Flag'].values.astype(float)
r_te_apex = get_rank_norm(p_te_apex)
p_oof_apex = pd.read_csv(os.path.join(RUNS_DIR, "oof_te_lgb_enhanced_10f5s_auc_0.75522.csv"))['oof_pred_raw'].values.astype(float)
r_oof_apex = get_rank_norm(p_oof_apex)

# 4. 8-Channel CNN-BiLSTM-Attention (newone42)
p_te_nn42 = pd.read_csv(os.path.join(SUBS_DIR, "newone42.csv"))['24-Month Default Flag'].values.astype(float)
r_te_nn42 = get_rank_norm(p_te_nn42)
p_oof_nn42 = pd.read_csv(os.path.join(RUNS_DIR, "oof_cnn_bilstm_attention_engineered_gpu_auc_0.73322.csv"))['oof_pred'].values.astype(float)
r_oof_nn42 = get_rank_norm(p_oof_nn42)

# 5. Remote Track A TE-LGB (0.75101)
p_te_tra = pd.read_csv(os.path.join(SUBS_DIR, "sub_track_a_te_lgb_sota_10f5s_auc_0.75101.csv"))['24-Month Default Flag'].values.astype(float)
r_te_tra = get_rank_norm(p_te_tra)
p_oof_tra = pd.read_csv(os.path.join(RUNS_DIR, "oof_track_a_te_lgb_sota_10f5s_auc_0.75101.csv"))['oof_pred'].values.astype(float)
r_oof_tra = get_rank_norm(p_oof_tra)

# 6. Remote Track D Lossguide XGBoost (0.73678)
p_te_trd = pd.read_csv(os.path.join(SUBS_DIR, "sub_track_d_te_xgb_lossguide_10f_auc_0.73678.csv"))['24-Month Default Flag'].values.astype(float)
r_te_trd = get_rank_norm(p_te_trd)
p_oof_trd = pd.read_csv(os.path.join(RUNS_DIR, "oof_track_d_te_xgb_lossguide_10f_auc_0.73678.csv"))['oof_pred'].values.astype(float)
r_oof_trd = get_rank_norm(p_oof_trd)

print("  ✓ All 6 Component OOFs & Test Arrays Loaded Successfully!")
print(f"    - newone22 Baseline OOF AUC: {roc_auc_score(y_true, r_oof_22):.5f}")
print(f"    - Relational OOF AUC:        {roc_auc_score(y_true, r_oof_rel):.5f}")
print(f"    - Apex Titan OOF AUC:        {roc_auc_score(y_true, r_oof_apex):.5f}")
print(f"    - 8Ch CNN-BiLSTM OOF AUC:    {roc_auc_score(y_true, r_oof_nn42):.5f}")
print(f"    - Track A TE-LGB OOF AUC:    {roc_auc_score(y_true, r_oof_tra):.5f}")
print(f"    - Track D Lossguide OOF AUC: {roc_auc_score(y_true, r_oof_trd):.5f}")

# Precompute logit transforms
eps = 1e-5
z_oof_22 = logit(np.clip(r_oof_22, eps, 1-eps))
z_oof_rel = logit(np.clip(r_oof_rel, eps, 1-eps))
z_oof_apex = logit(np.clip(r_oof_apex, eps, 1-eps))
z_oof_nn42 = logit(np.clip(r_oof_nn42, eps, 1-eps))
z_oof_tra = logit(np.clip(r_oof_tra, eps, 1-eps))
z_oof_trd = logit(np.clip(r_oof_trd, eps, 1-eps))

z_te_22 = logit(np.clip(r_te_22, eps, 1-eps))
z_te_rel = logit(np.clip(r_te_rel, eps, 1-eps))
z_te_apex = logit(np.clip(r_te_apex, eps, 1-eps))
z_te_nn42 = logit(np.clip(r_te_nn42, eps, 1-eps))
z_te_tra = logit(np.clip(r_te_tra, eps, 1-eps))
z_te_trd = logit(np.clip(r_te_trd, eps, 1-eps))

# ---------------------------------------------------------
# Step 2: Optuna Optimization Study (2,500 Trials)
# ---------------------------------------------------------
print("\n[Step 2/4] Running 2,500 Optuna Multivariate TPE Search Trials...")

def blend_predictions(r1, r2, r3, r4, r5, r6, z1, z2, z3, z4, z5, z6, w, alpha, beta):
    # w: 6 weights summing to 1
    # alpha: rank power
    # beta: weight on rank vs logit
    r_blend = w[0]*(r1**alpha) + w[1]*(r2**alpha) + w[2]*(r3**alpha) + w[3]*(r4**alpha) + w[4]*(r5**alpha) + w[5]*(r6**alpha)
    if beta < 0.01:
        return r_blend
    z_blend = w[0]*z1 + w[1]*z2 + w[2]*z3 + w[3]*z4 + w[4]*z5 + w[5]*z6
    p_logit = expit(z_blend)
    return (1.0 - beta) * r_blend + beta * p_logit

top_trials = []

def objective(trial):
    # Weight search around winning neighborhood (35, 25, 20, 10, 10)
    w_22 = trial.suggest_float('w_22', 0.20, 0.48)
    w_rel = trial.suggest_float('w_rel', 0.15, 0.35)
    w_apex = trial.suggest_float('w_apex', 0.10, 0.30)
    w_nn42 = trial.suggest_float('w_nn42', 0.04, 0.18)
    w_tra = trial.suggest_float('w_tra', 0.04, 0.18)
    w_trd = trial.suggest_float('w_trd', 0.02, 0.12)
    
    alpha = trial.suggest_float('alpha', 0.88, 1.15, step=0.01)
    beta = trial.suggest_float('beta', 0.0, 0.40, step=0.05)

    raw_w = np.array([w_22, w_rel, w_apex, w_nn42, w_tra, w_trd])
    norm_w = raw_w / raw_w.sum()

    oof_blend = blend_predictions(
        r_oof_22, r_oof_rel, r_oof_apex, r_oof_nn42, r_oof_tra, r_oof_trd,
        z_oof_22, z_oof_rel, z_oof_apex, z_oof_nn42, z_oof_tra, z_oof_trd,
        norm_w, alpha, beta
    )
    score = roc_auc_score(y_true, oof_blend)
    
    top_trials.append((score, norm_w, alpha, beta))
    return score

study = optuna.create_study(
    direction='maximize',
    sampler=optuna.samplers.TPESampler(multivariate=True, seed=42)
)

t0_opt = time.time()
study.optimize(objective, n_trials=2500)
opt_elapsed = time.time() - t0_opt

best_trial = study.best_trial
best_score = best_trial.value
best_p = best_trial.params

raw_best_w = np.array([best_p['w_22'], best_p['w_rel'], best_p['w_apex'], best_p['w_nn42'], best_p['w_tra'], best_p['w_trd']])
norm_best_w = raw_best_w / raw_best_w.sum()

print(f"\n★ OPTUNA ENSEMBLE TUNING COMPLETED in {opt_elapsed:.1f}s ({opt_elapsed/2500*1000:.2f} ms/trial)!")
print(f"★ Best OOF ROC-AUC: {best_score:.6f}")
print("★ Optimal Component Weights:")
print(f"    - newone22 (0.7706 Anchor):          {norm_best_w[0]*100:.2f}%")
print(f"    - Relational Grandmaster:            {norm_best_w[1]*100:.2f}%")
print(f"    - Apex Titan (newone36):             {norm_best_w[2]*100:.2f}%")
print(f"    - 8Ch CNN-BiLSTM Net (newone42):     {norm_best_w[3]*100:.2f}%")
print(f"    - Remote Track A TE-LGB:             {norm_best_w[4]*100:.2f}%")
print(f"    - Remote Track D Lossguide XGBoost:  {norm_best_w[5]*100:.2f}%")
print(f"    - Rank Exponent alpha:               {best_p['alpha']:.3f}")
print(f"    - Dual-Space Consensus beta:         {best_p['beta']:.3f}")

# ---------------------------------------------------------
# Step 3: Compute Predictions & Quantile Calibration
# ---------------------------------------------------------
print("\n[Step 3/4] Generating Single Best & Top-30 SWNA Consensus Deliverables...")

# 1. Single Best Optuna Point-Estimate (newone46)
test_blend_best = blend_predictions(
    r_te_22, r_te_rel, r_te_apex, r_te_nn42, r_te_tra, r_te_trd,
    z_te_22, z_te_rel, z_te_apex, z_te_nn42, z_te_tra, z_te_trd,
    norm_best_w, best_p['alpha'], best_p['beta']
)

# 2. Top-30 SWNA Consensus (newone47)
top_trials.sort(key=lambda x: x[0], reverse=True)
top30 = top_trials[:30]
print(f"  ✓ Extracted Top-30 Optuna Trials (Score Range: {top30[0][0]:.6f} to {top30[-1][0]:.6f})")

test_blend_swna = np.zeros(N_TEST, dtype=float)
for score_i, w_i, a_i, b_i in top30:
    t_pred = blend_predictions(
        r_te_22, r_te_rel, r_te_apex, r_te_nn42, r_te_tra, r_te_trd,
        z_te_22, z_te_rel, z_te_apex, z_te_nn42, z_te_tra, z_te_trd,
        w_i, a_i, b_i
    )
    test_blend_swna += get_rank_norm(t_pred) / 30.0

# Monotone Quantile Calibration to 8.27% Portfolio Prior
ref_probs = np.sort(0.60 * p_te_22 + 0.40 * p_te_apex)
target_base_rate = y_true.mean()

def calibrate(raw_ranks):
    norm_r = get_rank_norm(raw_ranks)
    q_vals = np.quantile(ref_probs, np.linspace(0, 1, 10001))
    cal = np.interp(norm_r, np.linspace(0, 1, 10001), q_vals)
    cal = cal * (target_base_rate / cal.mean())
    return np.clip(cal, 0.005, 0.95)

p_cal_best = calibrate(test_blend_best)
p_cal_swna = calibrate(test_blend_swna)

# ---------------------------------------------------------
# Step 4: Save Deliverables (newone46 & newone47)
# ---------------------------------------------------------
print("\n[Step 4/4] Saving Deliverables to Root and Submissions...")

sub46 = pd.DataFrame({'ID': test_ids, '24-Month Default Flag': p_cal_best})
sub47 = pd.DataFrame({'ID': test_ids, '24-Month Default Flag': p_cal_swna})

out_paths_46 = [
    os.path.join(BASE_DIR, "newone46.csv"),
    os.path.join(SUBS_DIR, "newone46.csv"),
    os.path.join(SUBS_DIR, f"sub_optuna_point_estimate_apex_titan_newone46_auc_{best_score:.5f}.csv")
]
out_paths_47 = [
    os.path.join(BASE_DIR, "newone47.csv"),
    os.path.join(SUBS_DIR, "newone47.csv"),
    os.path.join(SUBS_DIR, f"sub_optuna_swna_consensus_apex_titan_newone47_auc_{best_score:.5f}.csv"),
    os.path.join(BASE_DIR, "submission.csv")
]

for p in out_paths_46:
    sub46.to_csv(p, index=False)
for p in out_paths_47:
    sub47.to_csv(p, index=False)

corr_46_22 = np.corrcoef(get_rank_norm(p_cal_best), r_te_22)[0, 1]
corr_47_22 = np.corrcoef(get_rank_norm(p_cal_swna), r_te_22)[0, 1]

print(f"✓ Saved newone46.csv (Single Best Optuna): Mean={p_cal_best.mean():.4f}, Min={p_cal_best.min():.4f}, Max={p_cal_best.max():.4f}")
print(f"  Rank correlation with newone22: {corr_46_22:.6f}")
print(f"✓ Saved newone47.csv (Top-30 SWNA Consensus): Mean={p_cal_swna.mean():.4f}, Min={p_cal_swna.min():.4f}, Max={p_cal_swna.max():.4f}")
print(f"  Rank correlation with newone22: {corr_47_22:.6f}")
print(f"  ✓ Updated root submission.csv -> newone47.csv")

print("\n" + "=" * 95)
print("★ OPTUNA APEX TITAN TUNING SUITE COMPLETE!")
print("=" * 95)
