"""
AIFUL Credit Default Prediction Hackathon
Hardware-Optimized Two-Stage Multi-Model Ensemble Pipeline
Hardware Targets:
  - GPU: NVIDIA GeForce RTX 4060 (8GB VRAM, CUDA 13.2)
  - CPU: Intel Core i7 HX (20 Threads, 16 OpenMP workers)
  - RAM: 24 GB DDR5 (Float32/Int32 downcast cache optimization)

Models:
  1. LightGBM (16-thread multi-core OpenMP histogram GBDT)
  2. CatBoost (RTX 4060 GPU CUDA oblivious trees with categorical handling)
  3. XGBoost (RTX 4060 CUDA hist gradient boosting with category dtypes)
"""

import os
import gc
import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

import lightgbm as lgb
import catboost as cb
import xgboost as xgb

warnings.filterwarnings('ignore')
np.random.seed(42)

# ==============================================================================
# HARDWARE CONFIGURATION
# ==============================================================================
CPU_THREADS = 16  # Intel i7 HX allocation (leaves headroom for OS)
GPU_DEVICE = 0    # RTX 4060 device ID

print("=" * 80)
print(f"HARDWARE SETUP:")
print(f"  CPU Cores Allocated: {CPU_THREADS} threads (Intel Core i7 HX)")
print(f"  GPU Accelerated:     NVIDIA GeForce RTX 4060 (8GB VRAM, CUDA)")
print("=" * 80)

# ==============================================================================
# 1. DATA LOADING & TYPE OPTIMIZATION
# ==============================================================================

def downcast_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcasts float64 to float32 and int64 to int32 for high CPU cache efficiency."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == 'float64':
            df[col] = df[col].astype(np.float32)
        elif col_type == 'int64' and col != 'ID':
            df[col] = df[col].astype(np.int32)
    return df

def load_and_clean_data(data_dir: str = 'datasets'):
    """
    Loads customers.csv, train.csv, and test.csv.
    Drops the 3 trailing empty rows from train.csv (indices 93987-93989).
    """
    print("\n[1/5] Loading and sanitizing datasets...")
    t0 = time.time()
    cust = pd.read_csv(os.path.join(data_dir, 'customers.csv'))
    train = pd.read_csv(os.path.join(data_dir, 'train.csv'))
    test = pd.read_csv(os.path.join(data_dir, 'test.csv'))

    # Drop 3 trailing ghost rows in train.csv
    n_raw_train = len(train)
    train = train.dropna(subset=['ID']).copy()
    train['ID'] = train['ID'].astype(int)
    test['ID'] = test['ID'].astype(int)
    cust['ID'] = cust['ID'].astype(int)

    train = downcast_dtypes(train)
    test = downcast_dtypes(test)
    cust = downcast_dtypes(cust)

    print(f"  ✓ customers: {cust.shape} | train: {train.shape} (dropped {n_raw_train - len(train)} nulls) | test: {test.shape}")
    print(f"  ✓ Data loading & memory downcasting completed in {time.time() - t0:.2f}s")
    return cust, train, test

# ==============================================================================
# 2. STAGE-1 AUXILIARY MODEL (Application Risk Meta-Feature on 205k originations)
# ==============================================================================

def train_stage1_auxiliary_model(cust: pd.DataFrame, train_ids: set, test_ids: set):
    """
    Trains a 5-Fold Stratified LightGBM on all 205,637 customers in customers.csv
    predicting 12-Month Default Flag.
    """
    print("\n[2/5] Training Stage-1 Auxiliary Model on all 205,637 originations...")
    t0 = time.time()
    
    ignore_cols = ['ID', '12-Month Default Flag']
    features = [c for c in cust.columns if c not in ignore_cols]
    target = '12-Month Default Flag'

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    stage1_oof = np.zeros(len(cust), dtype=np.float32)

    test_mask = cust['ID'].isin(test_ids)
    test_sub = cust[test_mask].reset_index(drop=True)
    test_preds_folds = np.zeros((5, len(test_sub)), dtype=np.float32)

    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'min_child_samples': 50,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'n_estimators': 300,
        'n_jobs': CPU_THREADS,
        'random_state': 42,
        'verbose': -1
    }

    for fold, (trn_idx, val_idx) in enumerate(skf.split(cust, cust[target])):
        X_trn, y_trn = cust.loc[trn_idx, features], cust.loc[trn_idx, target]
        X_val, y_val = cust.loc[val_idx, features], cust.loc[val_idx, target]

        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            X_trn, y_trn,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
        )

        stage1_oof[val_idx] = model.predict_proba(X_val)[:, 1]
        test_preds_folds[fold] = model.predict_proba(test_sub[features])[:, 1]

    stage1_auc = roc_auc_score(cust[target], stage1_oof)
    print(f"  ✓ Stage-1 5-Fold OOF ROC-AUC: {stage1_auc:.5f} (Elapsed: {time.time() - t0:.2f}s)")

    cust['stage1_risk_score'] = stage1_oof
    test_sub['stage1_risk_score'] = test_preds_folds.mean(axis=0)

    stage1_oof_dict = dict(zip(cust['ID'], cust['stage1_risk_score']))
    stage1_test_dict = dict(zip(test_sub['ID'], test_sub['stage1_risk_score']))

    del test_sub, test_preds_folds
    gc.collect()
    return stage1_oof_dict, stage1_test_dict

# ==============================================================================
# 3. FEATURE ENGINEERING PIPELINE
# ==============================================================================

def engineer_features(df_snapshot: pd.DataFrame, cust: pd.DataFrame, stage1_dict: dict, is_train: bool = True):
    """Constructs all P1, P2, and P3 domain features symmetrically."""
    print(f"  Building features for {'Train' if is_train else 'Test'} set (N = {len(df_snapshot):,})...")
    t0 = time.time()

    # Merge dynamic (t=12) with application static (t=0)
    df = df_snapshot.merge(cust.drop(columns=['12-Month Default Flag'], errors='ignore'), on='ID', suffixes=('_t12', '_t0'))
    df['stage1_risk_score'] = df['ID'].map(stage1_dict).astype(np.float32)

    # P1: Hidden Delinquency Indicators
    has_bal = (df['Outstanding Loan Balance'] > 0).astype(np.int32)
    df['delinq_1m'] = ((has_bal == 1) & (df['Repayment Count (Past 1 Month)'] == 0)).astype(np.int32)
    df['delinq_2m'] = ((has_bal == 1) & (df['Repayment Count (Past 2 Months)'] == 0)).astype(np.int32)
    df['delinq_3m'] = ((has_bal == 1) & (df['Repayment Count (Past 3 Months)'] == 0)).astype(np.int32)
    df['ever_delinq_6m'] = ((has_bal == 1) & (df['Repayment Count (Past 6 Months)'] < 6)).astype(np.int32)

    # P1: Negative Work Experience Anomaly
    df['is_negative_work_experience'] = (df['Work Experience (months)'] < 0).astype(np.int32)
    df['work_experience_non_negative'] = df['Work Experience (months)'].clip(lower=0).astype(np.float32)

    # P1: Dynamic Life Transitions
    df['divorce_flag'] = ((df['Marital Status_t0'] == 2) & (df['Marital Status_t12'] == 1)).astype(np.int32)
    df['got_married_flag'] = ((df['Marital Status_t0'] == 1) & (df['Marital Status_t12'] == 2)).astype(np.int32)
    df['lost_corporate_insurance'] = ((df['Insurance Type_t0'] == 1) & (df['Insurance Type_t12'].isin([3, 4]))).astype(np.int32)
    df['employer_churn'] = (df['Company Size Category_t0'] != df['Company Size Category_t12']).astype(np.int32)
    df['employer_downsized'] = (df['Company Size Category_t12'] > df['Company Size Category_t0']).astype(np.int32)

    # P1: Income Verification Dynamics
    df['income_diff'] = (df['Total Annual Income'] - df['Declared Annual Income']).astype(np.float32)
    df['unverified_income_surge'] = ((df['Income Proof Submitted'] == 0) & (df['income_diff'] > 50000)).astype(np.int32)

    # P2: De-Cumulation into Discrete Monthly Series (M1 to M6)
    cum_prefixes = ['Additional Borrowing Amount', 'Additional Borrowing Count', 'Repayment Amount', 'Repayment Count']
    for prefix in cum_prefixes:
        short = prefix.replace('Additional ', '').replace('Amount', 'Amt').replace('Count', 'Cnt').replace(' ', '_')
        df[f'{short}_M1'] = df[f'{prefix} (Past 1 Month)'].astype(np.float32)
        for k in range(2, 7):
            prev = f'{prefix} (Past 1 Month)' if k == 2 else f'{prefix} (Past {k-1} Months)'
            df[f'{short}_M{k}'] = (df[f'{prefix} (Past {k} Months)'] - df[prev]).clip(lower=0).astype(np.float32)

    # Point-in-Time Balances
    df['Bal_B0'] = df['Outstanding Loan Balance'].astype(np.float32)
    for k in range(1, 7):
        suffix_str = "Months" if k > 1 else "Month"
        df[f'Bal_B{k}'] = df[f'Balance {k} {suffix_str} Ago'].astype(np.float32)

    # P2: Velocity & Trajectory Metrics
    df['net_cash_flow_m1'] = (df['Borrowing_Amt_M1'] - df['Repayment_Amt_M1']).astype(np.float32)
    df['net_cash_flow_6m'] = (df['Additional Borrowing Amount (Past 6 Months)'] - df['Repayment Amount (Past 6 Months)']).astype(np.float32)
    df['repayment_velocity_m1_to_m3'] = (df['Repayment_Amt_M1'] / (df['Repayment_Amt_M3'] + 1.0)).astype(np.float32)
    df['balance_velocity_b0_to_b3'] = (df['Bal_B0'] / (df['Bal_B3'] + 1.0)).astype(np.float32)

    # P2: Implied Interest Charge in Month 1
    zero_draw = (df['Borrowing_Amt_M1'] == 0) & (df['Bal_B1'] > 10000)
    df['implied_interest_m1'] = np.where(zero_draw, (df['Bal_B0'] - df['Bal_B1'] + df['Repayment_Amt_M1']).clip(lower=0), 0.0).astype(np.float32)
    df['implied_apr_m1'] = np.where(zero_draw, ((df['implied_interest_m1'] * 12.0) / (df['Bal_B1'] + 1.0)) * 100.0, 0.0).astype(np.float32)
    df['implied_apr_m1'] = df['implied_apr_m1'].clip(upper=100.0)

    # P3: Moneylending Act (Sōryō Kisei) & Fixed Burden Ratios
    df['soryo_kisei_headroom'] = (df['Total Annual Income'] / 3.0 - df['Outstanding Loan Balance'] - df['Declared Borrowing Amount']).astype(np.float32)
    df['soryo_kisei_breach_flag'] = (df['soryo_kisei_headroom'] < 0).astype(np.int32)
    df['debt_to_income_total'] = ((df['Outstanding Loan Balance'] + df['Declared Borrowing Amount']) / (df['Total Annual Income'] + 1.0)).astype(np.float32)
    df['rent_to_income_ratio'] = (df['Rent Burden'] / ((df['Total Annual Income'] / 12.0) + 1.0)).astype(np.float32)
    df['credit_limit_utilization'] = (df['Outstanding Loan Balance'] / (df['Desired Credit Limit'] + 1.0)).astype(np.float32)

    # Stability Ratios
    df['tenure_to_age_ratio'] = (df['work_experience_non_negative'] / (df['Age (in months)'] + 1.0)).astype(np.float32)
    df['residence_to_age_ratio'] = (df['Residence Period (in months)'] / (df['Age (in months)'] + 1.0)).astype(np.float32)

    print(f"  ✓ Feature engineering finished in {time.time() - t0:.2f}s | Resulting columns: {len(df.columns)}")
    return downcast_dtypes(df)

# ==============================================================================
# 4. STAGE-2 MULTI-MODEL ENSEMBLE TRAINING
# ==============================================================================

def train_stage2_ensemble(df_train: pd.DataFrame, df_test: pd.DataFrame):
    """
    Trains LightGBM (CPU Multi-threaded), CatBoost (RTX 4060 GPU), and XGBoost (RTX 4060 GPU)
    using 5-Fold Stratified Cross-Validation.
    """
    print("\n[4/5] Training Stage-2 Multi-Model Ensemble (5-Fold Stratified CV)...")
    total_start = time.time()

    target = '24-Month Default Flag'
    drop_cols = ['ID', target, '12-Month Default Flag']
    feature_cols = [c for c in df_train.columns if c not in drop_cols]

    cat_cols = [
        'Application Channel', 'Gender', 'Occupation Category', 'Industry Category',
        'Employment Type Category', 'Business Entity Type', 'Residence Type',
        'Residence Ownership Status', 'Payday', 'Marital Status_t0', 'Marital Status_t12',
        'Insurance Type_t0', 'Insurance Type_t12', 'Company Size Category_t0',
        'Company Size Category_t12', 'Auto-Debit Flag', 'Income Proof Submitted'
    ]
    cat_cols = [c for c in cat_cols if c in feature_cols]

    for c in cat_cols:
        df_train[c] = df_train[c].fillna(-1).astype(int)
        df_test[c] = df_test[c].fillna(-1).astype(int)

    X_train = df_train[feature_cols].copy()
    y_train = df_train[target].astype(int).values
    X_test = df_test[feature_cols].copy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_lgb = np.zeros(len(df_train), dtype=np.float32)
    oof_cat = np.zeros(len(df_train), dtype=np.float32)
    oof_xgb = np.zeros(len(df_train), dtype=np.float32)

    preds_test_lgb = np.zeros(len(df_test), dtype=np.float32)
    preds_test_cat = np.zeros(len(df_test), dtype=np.float32)
    preds_test_xgb = np.zeros(len(df_test), dtype=np.float32)

    print(f"  Feature Matrix: {X_train.shape[0]:,} rows x {X_train.shape[1]} features ({len(cat_cols)} categoricals)")

    # --------------------------------------------------------------------------
    # MODEL 1: LightGBM (Optimized for Intel Core i7 HX multi-threading)
    # --------------------------------------------------------------------------
    print("\n--- [Model 1/3] Training LightGBM on Intel i7 HX (16 OpenMP threads) ---")
    t_lgb = time.time()
    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'learning_rate': 0.04,
        'num_leaves': 31,
        'min_child_samples': 40,
        'feature_fraction': 0.75,
        'bagging_fraction': 0.80,
        'bagging_freq': 1,
        'n_estimators': 600,
        'n_jobs': CPU_THREADS,
        'random_state': 42,
        'verbose': -1
    }

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_tr, y_tr = X_train.iloc[trn_idx], y_train[trn_idx]
        X_va, y_val = X_train.iloc[val_idx], y_train[val_idx]

        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_val)],
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)]
        )

        oof_lgb[val_idx] = model.predict_proba(X_va)[:, 1]
        preds_test_lgb += model.predict_proba(X_test)[:, 1] / 5.0

    print(f"  ✓ LightGBM OOF ROC-AUC: {roc_auc_score(y_train, oof_lgb):.5f} | PR-AUC: {average_precision_score(y_train, oof_lgb):.5f} ({time.time() - t_lgb:.1f}s)")

    # --------------------------------------------------------------------------
    # MODEL 2: CatBoost (Accelerated on RTX 4060 GPU)
    # --------------------------------------------------------------------------
    print("\n--- [Model 2/3] Training CatBoost on NVIDIA RTX 4060 GPU ---")
    t_cat = time.time()
    cb_params = {
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'task_type': 'GPU',
        'devices': '0',
        'iterations': 800,
        'learning_rate': 0.05,
        'depth': 6,
        'l2_leaf_reg': 3.0,
        'random_seed': 42,
        'verbose': False
    }

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
        X_tr, y_tr = X_train.iloc[trn_idx], y_train[trn_idx]
        X_va, y_val = X_train.iloc[val_idx], y_train[val_idx]

        trn_pool = cb.Pool(X_tr, y_tr, cat_features=cat_cols)
        val_pool = cb.Pool(X_va, y_val, cat_features=cat_cols)
        test_pool = cb.Pool(X_test, cat_features=cat_cols)

        model = cb.CatBoostClassifier(**cb_params)
        model.fit(trn_pool, eval_set=val_pool, early_stopping_rounds=40, verbose=False)

        oof_cat[val_idx] = model.predict_proba(val_pool)[:, 1]
        preds_test_cat += model.predict_proba(test_pool)[:, 1] / 5.0

    print(f"  ✓ CatBoost OOF ROC-AUC: {roc_auc_score(y_train, oof_cat):.5f} | PR-AUC: {average_precision_score(y_train, oof_cat):.5f} ({time.time() - t_cat:.1f}s)")

    # --------------------------------------------------------------------------
    # MODEL 3: XGBoost (Accelerated on RTX 4060 GPU CUDA Hist)
    # --------------------------------------------------------------------------
    print("\n--- [Model 3/3] Training XGBoost on NVIDIA RTX 4060 GPU (CUDA Hist) ---")
    t_xgb = time.time()
    X_train_xgb = X_train.copy()
    X_test_xgb = X_test.copy()
    for c in cat_cols:
        X_train_xgb[c] = X_train_xgb[c].astype('category')
        X_test_xgb[c] = X_test_xgb[c].astype('category')

    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'learning_rate': 0.04,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.75,
        'tree_method': 'hist',
        'device': 'cuda',
        'enable_categorical': True,
        'n_estimators': 600,
        'random_state': 42
    }

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_train_xgb, y_train)):
        X_tr, y_tr = X_train_xgb.iloc[trn_idx], y_train[trn_idx]
        X_va, y_val = X_train_xgb.iloc[val_idx], y_train[val_idx]

        model = xgb.XGBClassifier(**xgb_params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_val)],
            verbose=False
        )

        oof_xgb[val_idx] = model.predict_proba(X_va)[:, 1]
        preds_test_xgb += model.predict_proba(X_test_xgb)[:, 1] / 5.0

    print(f"  ✓ XGBoost OOF ROC-AUC:  {roc_auc_score(y_train, oof_xgb):.5f} | PR-AUC: {average_precision_score(y_train, oof_xgb):.5f} ({time.time() - t_xgb:.1f}s)")

    # --------------------------------------------------------------------------
    # ENSEMBLE WEIGHT OPTIMIZATION
    # --------------------------------------------------------------------------
    print("\n--- Optimizing Ensemble Blend Weights via Out-of-Fold ROC-AUC ---")

    def loss_func(weights):
        w = np.maximum(0, weights)
        w = w / (w.sum() + 1e-9)
        blend = w[0] * oof_lgb + w[1] * oof_cat + w[2] * oof_xgb
        return -roc_auc_score(y_train, blend)

    res = minimize(loss_func, [0.4, 0.35, 0.25], method='Nelder-Mead')
    opt_w = np.maximum(0, res.x)
    opt_w = opt_w / opt_w.sum()

    oof_blend = opt_w[0] * oof_lgb + opt_w[1] * oof_cat + opt_w[2] * oof_xgb
    final_test_preds = opt_w[0] * preds_test_lgb + opt_w[1] * preds_test_cat + opt_w[2] * preds_test_xgb

    print(f"  Optimal Model Weights: LightGBM = {opt_w[0]:.3f}, CatBoost = {opt_w[1]:.3f}, XGBoost = {opt_w[2]:.3f}")
    print(f"  ★ FINAL ENSEMBLE OOF ROC-AUC: {roc_auc_score(y_train, oof_blend):.5f}")
    print(f"  ★ FINAL ENSEMBLE OOF PR-AUC:  {average_precision_score(y_train, oof_blend):.5f}")
    print(f"  ★ FINAL ENSEMBLE OOF LOG-LOSS:{log_loss(y_train, oof_blend):.5f}")
    print(f"  ✓ All 3 models trained and blended in {time.time() - total_start:.1f}s")

    # Save OOF predictions for stacking / audit
    oof_df = pd.DataFrame({
        'ID': df_train['ID'],
        'true_target': y_train,
        'oof_lgb': oof_lgb,
        'oof_cat': oof_cat,
        'oof_xgb': oof_xgb,
        'oof_blend': oof_blend
    })
    oof_df.to_csv('oof_predictions.csv', index=False)
    print("  ✓ Saved out-of-fold predictions to 'oof_predictions.csv'")

    return final_test_preds

# ==============================================================================
# 5. MAIN EXECUTION PIPELINE
# ==============================================================================

def main():
    pipeline_start = time.time()
    
    # 1. Load data
    cust, train, test = load_and_clean_data(data_dir='datasets')

    # 2. Stage-1 Auxiliary Model
    train_ids = set(train['ID'])
    test_ids = set(test['ID'])
    stage1_oof_dict, stage1_test_dict = train_stage1_auxiliary_model(cust, train_ids, test_ids)

    # 3. Feature Engineering
    print("\n[3/5] Generating engineered feature matrices...")
    df_train_feat = engineer_features(train, cust, stage1_oof_dict, is_train=True)
    df_test_feat = engineer_features(test, cust, stage1_test_dict, is_train=False)

    # Free memory
    del cust, train
    gc.collect()

    # 4. Stage-2 Ensemble Training
    test_preds = train_stage2_ensemble(df_train_feat, df_test_feat)

    # 5. Submission File Generation
    print("\n[5/5] Generating submission.csv...")
    submission = pd.DataFrame({
        'ID': test['ID'],
        '24-Month Default Flag': test_preds
    })
    submission.to_csv('submission.csv', index=False)

    print(f"  ✓ Submission saved to 'submission.csv'")
    print(f"  ✓ Total Rows: {len(submission):,} (Expected: 31,330)")
    print(f"  ✓ Null Values: {submission.isna().sum().sum()}")
    print(f"  ✓ Prediction Min: {submission['24-Month Default Flag'].min():.4f}")
    print(f"  ✓ Prediction Max: {submission['24-Month Default Flag'].max():.4f}")
    print(f"  ✓ Prediction Mean: {submission['24-Month Default Flag'].mean():.4f} (Base default rate: ~0.0827)")
    print("=" * 80)
    print(f"PIPELINE COMPLETED SUCCESSFULLY IN {time.time() - pipeline_start:.1f} SECONDS!")
    print("=" * 80)

if __name__ == '__main__':
    main()
