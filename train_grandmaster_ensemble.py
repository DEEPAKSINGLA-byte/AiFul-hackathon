"""
AIFUL Credit Default Prediction Hackathon
Grandmaster Unified Pipeline: Merging Our EDA + Harsh's EDA & Modeling Intelligence
Hardware Targets:
  - GPU: NVIDIA GeForce RTX 4060 (8GB VRAM, CUDA 13.2)
  - CPU: Intel Core i7 HX (20 Threads, 16 OpenMP workers)
  - RAM: 24 GB DDR5

Models Trained (5-Fold Stratified CV):
  1. LightGBM (16 OpenMP threads on i7 HX)
  2. CatBoost (RTX 4060 GPU, oblivious trees with GPU cat handling)
  3. XGBoost (RTX 4060 GPU, CUDA hist gradient boosting)
Ensemble:
  - Rank-normalized simplex grid optimization + Platt probability calibration
"""

import os
import gc
import sys
import time
import pickle
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

import lightgbm as lgb
import catboost as cb
import xgboost as xgb

warnings.filterwarnings('ignore')
np.random.seed(42)

# Import Harsh's feature builder from local worktree
sys.path.insert(0, 'harsh')
from features import build as build_harsh, OVERLAP

CPU_THREADS = 16
T = '24-Month Default Flag'

print("=" * 80)
print("AIFUL HACKATHON: UNIFIED GRANDMASTER TRAINING PIPELINE")
print("HARDWARE ACCELERATION:")
print(f"  CPU Cores Allocated: {CPU_THREADS} threads (Intel Core i7 HX)")
print("  GPU Accelerated:     NVIDIA GeForce RTX 4060 (8GB VRAM, CUDA)")
print("=" * 80)

# ==============================================================================
# 1. LOAD DATA & TRAIN TWIN COHORT AUXILIARY MODELS
# ==============================================================================

def prepare_data_and_auxiliary(data_dir: str = 'datasets'):
    print("\n[1/5] Loading datasets and training Twin Cohort Auxiliary Models (205k originations)...")
    t0 = time.time()
    cu = pd.read_csv(os.path.join(data_dir, 'customers.csv'))
    tr = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    te = pd.read_csv(os.path.join(data_dir, 'test.csv'))

    # Drop 3 trailing null rows in train.csv
    tr = tr.dropna(subset=['ID']).copy()
    tr['ID'] = tr['ID'].astype(int)
    te['ID'] = te['ID'].astype(int)
    cu['ID'] = cu['ID'].astype(int)

    # Twin auxiliary targets on full 205,637 cohort:
    # 1. 12-Month Default
    # 2. Early Closed / Voluntary Prepayment before month 12
    APP = [c for c in cu.columns if c not in ('ID', '12-Month Default Flag')]
    closed = (~cu.ID.isin(tr.ID) & ~cu.ID.isin(te.ID) & cu['12-Month Default Flag'].eq(0)).astype(int)
    aux = cu[['ID']].copy()

    for name, y_aux in [('aux_def12', cu['12-Month Default Flag']), ('aux_closed', closed)]:
        oof = np.zeros(len(cu), dtype=np.float32)
        skf = StratifiedKFold(5, shuffle=True, random_state=42)
        for a, b in skf.split(cu, y_aux):
            m = lgb.LGBMClassifier(
                n_estimators=400, learning_rate=0.04, num_leaves=63,
                min_child_samples=50, verbose=-1, n_jobs=CPU_THREADS, random_state=42
            )
            m.fit(cu[APP].iloc[a], y_aux.iloc[a])
            oof[b] = m.predict_proba(cu[APP].iloc[b])[:, 1]
        aux[name] = oof
        print(f"  ✓ Twin Auxiliary '{name}' 5-Fold OOF AUC: {roc_auc_score(y_aux, oof):.5f}")

    print(f"  ✓ Twin auxiliary modeling completed in {time.time() - t0:.2f}s")
    return cu, tr, te, aux

# ==============================================================================
# 2. UNIFIED FEATURE ENGINEERING (Our Discoveries + Harsh's Discoveries)
# ==============================================================================

def assemble_features(df_snapshot: pd.DataFrame, cu: pd.DataFrame, aux: pd.DataFrame, is_train: bool = True):
    print(f"  Assembling unified feature matrix for {'Train' if is_train else 'Test'} (N = {len(df_snapshot):,})...")
    t0 = time.time()

    cu2 = cu.rename(columns={c: 'app_' + c for c in OVERLAP}).drop(columns=['12-Month Default Flag'], errors='ignore')
    d = df_snapshot.merge(cu2, on='ID', how='left').merge(aux, on='ID', how='left')

    # 1. Harsh Feature Suite (Decoded Date, Flat Balance Arrears, Min Pay Tiers, Inferred Limits, Timing Gaps)
    E = build_harsh(d)

    # 2. Our Feature Suite
    F = {}
    has_bal = (d['Outstanding Loan Balance'] > 0).astype(int)
    F['delinq_1m'] = ((has_bal == 1) & (d['Repayment Count (Past 1 Month)'] == 0)).astype(int)
    F['delinq_2m'] = ((has_bal == 1) & (d['Repayment Count (Past 2 Months)'] == 0)).astype(int)
    F['delinq_3m'] = ((has_bal == 1) & (d['Repayment Count (Past 3 Months)'] == 0)).astype(int)
    F['ever_delinq_6m'] = ((has_bal == 1) & (d['Repayment Count (Past 6 Months)'] < 6)).astype(int)

    # Negative work experience
    F['is_negative_work_experience'] = (d['Work Experience (months)'] < 0).astype(int)
    F['work_experience_non_negative'] = d['Work Experience (months)'].clip(lower=0)

    # Life transitions
    F['divorce_flag'] = ((d['app_Marital Status'] == 2) & (d['Marital Status'] == 1)).astype(int)
    F['got_married_flag'] = ((d['app_Marital Status'] == 1) & (d['Marital Status'] == 2)).astype(int)
    F['lost_corp_ins'] = ((d['app_Insurance Type'] == 1) & (d['Insurance Type'].isin([3, 4]))).astype(int)
    F['gained_corp_ins'] = ((d['app_Insurance Type'] != 1) & (d['Insurance Type'] == 1)).astype(int)
    F['employer_churn'] = (d['app_Company Size Category'] != d['Company Size Category']).astype(int)

    # Verification dynamics
    F['income_diff'] = d['Total Annual Income'] - d['Declared Annual Income']
    F['unverified_inc_surge'] = ((d['Income Proof Submitted'] == 0) & (F['income_diff'] > 50000)).astype(int)
    F['unverified_inc_drop'] = ((d['Income Proof Submitted'] == 0) & (F['income_diff'] < -50000)).astype(int)

    # Sōryō Kisei (Total Volume Restriction) headroom
    F['soryo_kisei_headroom'] = (d['Total Annual Income'] / 3.0) - d['Outstanding Loan Balance'] - d['Declared Borrowing Amount']
    F['soryo_kisei_breach'] = (F['soryo_kisei_headroom'] < 0).astype(int)
    F['rent_to_income'] = d['Rent Burden'] / (d['Total Annual Income'] / 12.0 + 1.0)
    F['credit_limit_utilization'] = d['Outstanding Loan Balance'] / (d['Desired Credit Limit'] + 1.0)

    # Repayment velocity
    F['repayment_velocity_m1_to_m3'] = d['Repayment Amount (Past 1 Month)'] / (d['Repayment Amount (Past 3 Months)'] + 1.0)
    F['net_cash_flow_m1'] = d['Additional Borrowing Amount (Past 1 Month)'] - d['Repayment Amount (Past 1 Month)']
    F['net_cash_flow_6m'] = d['Additional Borrowing Amount (Past 6 Months)'] - d['Repayment Amount (Past 6 Months)']

    our_df = pd.DataFrame(F, index=d.index)

    raw_cols = [c for c in d.columns if c not in ('ID', T) and c not in our_df.columns and c not in E.columns]
    X_full = pd.concat([d[raw_cols], E, our_df], axis=1)

    print(f"  ✓ Unified features assembled in {time.time() - t0:.2f}s | Matrix Shape: {X_full.shape}")
    return X_full, d['ID']

# ==============================================================================
# 3. MULTI-MODEL 5-FOLD STRATIFIED TRAINING (LightGBM + CatBoost GPU + XGBoost GPU)
# ==============================================================================

def train_grandmaster_models(X: pd.DataFrame, y: np.ndarray, Xt: pd.DataFrame):
    print("\n[3/5] Training Multi-Model GPU+CPU Ensemble (5-Fold Stratified CV)...")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))

    cat_cols = [
        'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
        'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
        'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag',
        'Income Proof Submitted'
    ]
    cat_cols = [c for c in cat_cols if c in X.columns]

    for col in cat_cols:
        X[col] = X[col].fillna(-1).astype(int)
        Xt[col] = Xt[col].fillna(-1).astype(int)

    # --------------------------------------------------------------------------
    # MODEL 1: Regularized LightGBM (Intel i7 HX 16 threads)
    # --------------------------------------------------------------------------
    print("\n--- [Model 1/3] LightGBM (16 OpenMP Threads on i7 HX) ---")
    t0 = time.time()
    lgb_params = dict(
        n_estimators=4000, learning_rate=0.02, num_leaves=63, max_depth=8,
        min_child_samples=300, colsample_bytree=0.30, reg_lambda=10.0, subsample=0.8,
        subsample_freq=1, verbose=-1, n_jobs=CPU_THREADS, random_state=42
    )

    oof_lgb = np.zeros(len(y), dtype=np.float32)
    test_lgb = np.zeros(len(Xt), dtype=np.float32)

    for fold, (trn_idx, val_idx) in enumerate(folds):
        m = lgb.LGBMClassifier(**lgb_params)
        m.fit(
            X.iloc[trn_idx], y[trn_idx],
            eval_set=[(X.iloc[val_idx], y[val_idx])],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(200, verbose=False)]
        )
        oof_lgb[val_idx] = m.predict_proba(X.iloc[val_idx])[:, 1]
        test_lgb += m.predict_proba(Xt)[:, 1] / 5.0

    print(f"  ✓ LightGBM 5-Fold OOF ROC-AUC: {roc_auc_score(y, oof_lgb):.5f} | PR-AUC: {average_precision_score(y, oof_lgb):.5f} ({time.time() - t0:.1f}s)")

    # --------------------------------------------------------------------------
    # MODEL 2: CatBoost on NVIDIA RTX 4060 GPU
    # --------------------------------------------------------------------------
    print("\n--- [Model 2/3] CatBoost (NVIDIA RTX 4060 GPU Acceleration) ---")
    t0 = time.time()
    Xc = X.copy()
    Xtc = Xt.copy()
    for col in cat_cols:
        Xc[col] = Xc[col].astype(str)
        Xtc[col] = Xtc[col].astype(str)

    cb_params = dict(
        iterations=3000, learning_rate=0.03, depth=6, l2_leaf_reg=5.0,
        task_type='GPU', devices='0', eval_metric='AUC',
        random_seed=42, verbose=False
    )

    oof_cat = np.zeros(len(y), dtype=np.float32)
    test_cat = np.zeros(len(Xt), dtype=np.float32)

    for fold, (trn_idx, val_idx) in enumerate(folds):
        trn_pool = cb.Pool(Xc.iloc[trn_idx], y[trn_idx], cat_features=cat_cols)
        val_pool = cb.Pool(Xc.iloc[val_idx], y[val_idx], cat_features=cat_cols)
        te_pool = cb.Pool(Xtc, cat_features=cat_cols)

        m = cb.CatBoostClassifier(**cb_params)
        m.fit(trn_pool, eval_set=val_pool, early_stopping_rounds=150, verbose=False)

        oof_cat[val_idx] = m.predict_proba(val_pool)[:, 1]
        test_cat += m.predict_proba(te_pool)[:, 1] / 5.0

    print(f"  ✓ CatBoost GPU 5-Fold OOF ROC-AUC: {roc_auc_score(y, oof_cat):.5f} | PR-AUC: {average_precision_score(y, oof_cat):.5f} ({time.time() - t0:.1f}s)")

    # --------------------------------------------------------------------------
    # MODEL 3: XGBoost on NVIDIA RTX 4060 GPU (CUDA Hist)
    # --------------------------------------------------------------------------
    print("\n--- [Model 3/3] XGBoost (NVIDIA RTX 4060 CUDA Hist) ---")
    t0 = time.time()
    Xx = X.copy()
    Xtx = Xt.copy()
    for col in cat_cols:
        Xx[col] = Xx[col].astype('category')
        Xtx[col] = Xtx[col].astype('category')

    xgb_params = dict(
        n_estimators=3000, learning_rate=0.02, max_depth=5, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.35, reg_lambda=5.0, gamma=0.5,
        tree_method='hist', device='cuda', enable_categorical=True,
        eval_metric='auc', random_state=42
    )

    oof_xgb = np.zeros(len(y), dtype=np.float32)
    test_xgb = np.zeros(len(Xt), dtype=np.float32)

    for fold, (trn_idx, val_idx) in enumerate(folds):
        m = xgb.XGBClassifier(**xgb_params)
        m.fit(
            Xx.iloc[trn_idx], y[trn_idx],
            eval_set=[(Xx.iloc[val_idx], y[val_idx])],
            verbose=False
        )
        oof_xgb[val_idx] = m.predict_proba(Xx.iloc[val_idx])[:, 1]
        test_xgb += m.predict_proba(Xtx)[:, 1] / 5.0

    print(f"  ✓ XGBoost GPU 5-Fold OOF ROC-AUC: {roc_auc_score(y, oof_xgb):.5f} | PR-AUC: {average_precision_score(y, oof_xgb):.5f} ({time.time() - t0:.1f}s)")

    return {
        'lgb': (oof_lgb, test_lgb),
        'cat': (oof_cat, test_cat),
        'xgb': (oof_xgb, test_xgb)
    }

# ==============================================================================
# 4. RANK BLENDING & PLATT LOGISTIC CALIBRATION
# ==============================================================================

def blend_and_calibrate(models_dict: dict, y: np.ndarray):
    print("\n[4/5] Optimizing Simplex Rank Blend & Platt Logistic Calibration...")
    rk = lambda v: rankdata(v) / len(v)

    names = sorted(models_dict.keys())
    oof_rk = {n: rk(models_dict[n][0]) for n in names}
    test_rk = {n: rk(models_dict[n][1]) for n in names}

    for n in names:
        print(f"  Single Model Rank OOF AUC - {n:5}: {roc_auc_score(y, oof_rk[n]):.5f}")

    # Coarse simplex grid search (step 0.05) to prevent OOF overfitting
    best_score = 0.0
    best_weights = None
    steps = np.arange(0, 1.0001, 0.05)

    for w in itertools.product(steps, repeat=len(names)):
        if abs(sum(w) - 1.0) > 1e-9:
            continue
        blend_oof = sum(wi * oof_rk[n] for wi, n in zip(w, names))
        score = roc_auc_score(y, blend_oof)
        if score > best_score:
            best_score = score
            best_weights = w

    weight_map = dict(zip(names, np.round(best_weights, 3)))
    print(f"\n  ★ Optimal Simplex Blend Weights: {weight_map}")
    print(f"  ★ BEST RANK-BLEND OOF ROC-AUC:   {best_score:.5f}")

    opt_oof_rk = sum(weight_map[n] * oof_rk[n] for n in names)
    opt_test_rk = sum(weight_map[n] * test_rk[n] for n in names)

    # Monotone Platt Scaling: Rank-Blend -> Calibrated Probabilities
    def feat(v):
        eps = 1e-6
        v_clip = np.clip(v, eps, 1.0 - eps)
        return np.column_stack([np.log(v_clip), np.log(1.0 - v_clip)])

    platt = LogisticRegression(C=1e6, solver='lbfgs')
    platt.fit(feat(opt_oof_rk), y)
    assert platt.coef_[0][0] > 0 and platt.coef_[0][1] < 0, "Platt mapping must be strictly monotonic"

    p_oof = platt.predict_proba(feat(opt_oof_rk))[:, 1]
    p_test = platt.predict_proba(feat(opt_test_rk))[:, 1]

    print(f"  ★ CALIBRATED ENSEMBLE OOF ROC-AUC: {roc_auc_score(y, p_oof):.5f}")
    print(f"  ★ CALIBRATED ENSEMBLE OOF PR-AUC:  {average_precision_score(y, p_oof):.5f}")
    print(f"  ★ CALIBRATED ENSEMBLE LOG-LOSS:    {log_loss(y, p_oof):.5f} (prior base: {log_loss(y, np.full(len(y), y.mean())):.5f})")

    return p_test, p_oof, weight_map

# ==============================================================================
# 5. MAIN EXECUTION & KAGGLE BLEND SYNTHESIS
# ==============================================================================

def main():
    total_start = time.time()
    cu, tr, te, aux = prepare_data_and_auxiliary(data_dir='datasets')

    # Feature matrices
    X, _ = assemble_features(tr, cu, aux, is_train=True)
    Xt, te_ids = assemble_features(te, cu, aux, is_train=False)
    y = tr[T].astype(int).values

    # Free raw memory
    del cu, tr, aux
    gc.collect()

    # Train Models
    models_dict = train_grandmaster_models(X, y, Xt)

    # Blend & Calibrate
    final_test_preds, final_oof_preds, weights = blend_and_calibrate(models_dict, y)

    # Calculate individual model scores
    auc_lgb = roc_auc_score(y, models_dict['lgb'][0])
    auc_cat = roc_auc_score(y, models_dict['cat'][0])
    auc_xgb = roc_auc_score(y, models_dict['xgb'][0])
    auc_blend = roc_auc_score(y, final_oof_preds)

    # Create dedicated submissions directory
    sub_dir = Path('submissions')
    sub_dir.mkdir(exist_ok=True)

    def get_safe_path(base_name: str) -> Path:
        """Ensures existing submission files are never overwritten."""
        target = sub_dir / f"{base_name}.csv"
        if not target.exists():
            return target
        version = 2
        while True:
            target_v = sub_dir / f"{base_name}_v{version}.csv"
            if not target_v.exists():
                return target_v
            version += 1

    print("\n[5/5] Generating non-overwriting submission files in 'submissions/'...")

    # 1. Individual Model Submissions
    lgb_path = get_safe_path(f"sub_lgb_auc_{auc_lgb:.5f}")
    pd.DataFrame({'ID': te_ids, '24-Month Default Flag': models_dict['lgb'][1]}).to_csv(lgb_path, index=False)
    print(f"  ✓ Saved Model 1 (LightGBM): {lgb_path.name}")

    cat_path = get_safe_path(f"sub_cat_auc_{auc_cat:.5f}")
    pd.DataFrame({'ID': te_ids, '24-Month Default Flag': models_dict['cat'][1]}).to_csv(cat_path, index=False)
    print(f"  ✓ Saved Model 2 (CatBoost GPU): {cat_path.name}")

    xgb_path = get_safe_path(f"sub_xgb_auc_{auc_xgb:.5f}")
    pd.DataFrame({'ID': te_ids, '24-Month Default Flag': models_dict['xgb'][1]}).to_csv(xgb_path, index=False)
    print(f"  ✓ Saved Model 3 (XGBoost GPU): {xgb_path.name}")

    # 2. Grandmaster Rank-Calibrated Ensemble
    blend_path = get_safe_path(f"sub_grandmaster_blend_auc_{auc_blend:.5f}")
    pd.DataFrame({'ID': te_ids, '24-Month Default Flag': final_test_preds}).to_csv(blend_path, index=False)
    print(f"  ✓ Saved Grandmaster Blend: {blend_path.name}")

    # Also keep submission.csv as symlink/copy for convenient default upload
    pd.DataFrame({'ID': te_ids, '24-Month Default Flag': final_test_preds}).to_csv('submission.csv', index=False)

    # 3. Super Ensemble (50/50 Blend with Harsh)
    if os.path.exists('harsh/submission.csv'):
        harsh_sub = pd.read_csv('harsh/submission.csv')
        super_preds = 0.5 * final_test_preds + 0.5 * harsh_sub['24-Month Default Flag'].values
        super_path = get_safe_path("sub_super_ensemble_grandmaster_x_harsh")
        pd.DataFrame({'ID': te_ids, '24-Month Default Flag': super_preds}).to_csv(super_path, index=False)
        print(f"  ✓ Saved Super-Ensemble: {super_path.name}")

    print("=" * 80)
    print(f"GRANDMASTER PIPELINE FINISHED IN {time.time() - total_start:.1f} SECONDS!")
    print(f"All distinct submissions safely stored in: {sub_dir.resolve()}/")
    print("=" * 80)

if __name__ == '__main__':
    main()
