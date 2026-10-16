"""
Hardware-Optimized Cross-Validation Model Trainers.
Models:
  1. LightGBM (Multi-threaded Intel OpenMP on 28-thread CPU)
  2. CatBoost (Multi-threaded CPU / GPU)
  3. XGBoost (Multi-threaded CPU Hist / GPU)
"""

import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score

import lightgbm as lgb

def train_lightgbm_cv(X: pd.DataFrame, y: np.ndarray, Xt: pd.DataFrame, cat_cols: list,
                      n_splits: int = 5, seed: int = 42, n_jobs: int = 24, verbose: bool = True):
    t0 = time.time()
    if verbose:
        print(f'\n--- Training Model: LightGBM ({n_jobs} OpenMP Threads) ---')

    valid_cats = [c for c in cat_cols if c in X.columns]
    X_mat = X.copy()
    Xt_mat = Xt.copy()
    for c in valid_cats:
        X_mat[c] = X_mat[c].fillna(-1).astype(int)
        Xt_mat[c] = Xt_mat[c].fillna(-1).astype(int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float32)
    test = np.zeros(len(Xt), dtype=np.float32)

    lgb_params = dict(
        n_estimators=4500, learning_rate=0.025, num_leaves=35, max_depth=7,
        min_child_samples=80, colsample_bytree=0.50, reg_lambda=2.0, subsample=0.8,
        subsample_freq=1, verbose=-1, n_jobs=n_jobs, random_state=seed
    )

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_mat, y)):
        m = lgb.LGBMClassifier(**lgb_params)
        m.fit(
            X_mat.iloc[trn_idx], y[trn_idx],
            eval_set=[(X_mat.iloc[val_idx], y[val_idx])],
            categorical_feature=valid_cats,
            callbacks=[lgb.early_stopping(200, verbose=False)]
        )
        oof[val_idx] = m.predict_proba(X_mat.iloc[val_idx])[:, 1]
        test += m.predict_proba(Xt_mat)[:, 1] / n_splits

    auc = roc_auc_score(y, oof)
    prauc = average_precision_score(y, oof)
    if verbose:
        print(f'  ✓ LightGBM OOF ROC-AUC: {auc:.5f} | PR-AUC: {prauc:.5f} ({time.time() - t0:.1f}s)')

    return oof, test, {'auc': auc, 'prauc': prauc}

def train_catboost_cv(X: pd.DataFrame, y: np.ndarray, Xt: pd.DataFrame, cat_cols: list,
                      n_splits: int = 5, seed: int = 42, use_gpu: bool = False, n_jobs: int = 24, verbose: bool = True):
    import catboost as cb
    t0 = time.time()
    if verbose:
        print(f'\n--- Training Model: CatBoost (CPU {n_jobs} Threads) ---')

    valid_cats = [c for c in cat_cols if c in X.columns]
    Xc = X.copy()
    Xtc = Xt.copy()
    for col in valid_cats:
        Xc[col] = Xc[col].fillna(-1).astype(int).astype(str)
        Xtc[col] = Xtc[col].fillna(-1).astype(int).astype(str)

    cb_params = dict(
        iterations=2500, learning_rate=0.03, depth=6, l2_leaf_reg=5.0,
        eval_metric='AUC', random_seed=seed, verbose=False
    )
    if use_gpu:
        cb_params.update(dict(task_type='GPU', devices='0'))
    else:
        cb_params.update(dict(thread_count=n_jobs))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float32)
    test = np.zeros(len(Xt), dtype=np.float32)

    for fold, (trn_idx, val_idx) in enumerate(skf.split(Xc, y)):
        trn_pool = cb.Pool(Xc.iloc[trn_idx], y[trn_idx], cat_features=valid_cats)
        val_pool = cb.Pool(Xc.iloc[val_idx], y[val_idx], cat_features=valid_cats)
        te_pool = cb.Pool(Xtc, cat_features=valid_cats)

        m = cb.CatBoostClassifier(**cb_params)
        m.fit(trn_pool, eval_set=val_pool, early_stopping_rounds=150, verbose=False)

        oof[val_idx] = m.predict_proba(val_pool)[:, 1]
        test += m.predict_proba(te_pool)[:, 1] / n_splits

    auc = roc_auc_score(y, oof)
    prauc = average_precision_score(y, oof)
    if verbose:
        print(f'  ✓ CatBoost OOF ROC-AUC: {auc:.5f} | PR-AUC: {prauc:.5f} ({time.time() - t0:.1f}s)')

    return oof, test, {'auc': auc, 'prauc': prauc}

def train_xgboost_cv(X: pd.DataFrame, y: np.ndarray, Xt: pd.DataFrame, cat_cols: list,
                     n_splits: int = 5, seed: int = 42, use_gpu: bool = False, n_jobs: int = 24, verbose: bool = True):
    import xgboost as xgb
    t0 = time.time()
    if verbose:
        print(f'\n--- Training Model: XGBoost (CPU Hist {n_jobs} Threads) ---')

    valid_cats = [c for c in cat_cols if c in X.columns]
    Xx = X.copy()
    Xtx = Xt.copy()
    for col in valid_cats:
        Xx[col] = Xx[col].fillna(-1).astype(int).astype('category')
        Xtx[col] = Xtx[col].fillna(-1).astype(int).astype('category')

    xgb_params = dict(
        n_estimators=3000, learning_rate=0.025, max_depth=5, min_child_weight=10,
        subsample=0.8, colsample_bytree=0.50, reg_lambda=3.0, gamma=0.5,
        enable_categorical=True, eval_metric='auc', random_state=seed
    )
    if use_gpu:
        xgb_params.update(dict(tree_method='hist', device='cuda'))
    else:
        xgb_params.update(dict(tree_method='hist', n_jobs=n_jobs))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float32)
    test = np.zeros(len(Xt), dtype=np.float32)

    for fold, (trn_idx, val_idx) in enumerate(skf.split(Xx, y)):
        m = xgb.XGBClassifier(**xgb_params)
        m.fit(
            Xx.iloc[trn_idx], y[trn_idx],
            eval_set=[(Xx.iloc[val_idx], y[val_idx])],
            verbose=False
        )
        oof[val_idx] = m.predict_proba(Xx.iloc[val_idx])[:, 1]
        test += m.predict_proba(Xtx)[:, 1] / n_splits

    auc = roc_auc_score(y, oof)
    prauc = average_precision_score(y, oof)
    if verbose:
        print(f'  ✓ XGBoost OOF ROC-AUC: {auc:.5f} | PR-AUC: {prauc:.5f} ({time.time() - t0:.1f}s)')

    return oof, test, {'auc': auc, 'prauc': prauc}
