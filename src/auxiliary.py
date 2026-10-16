"""
Stage-1 Twin Cohort Auxiliary Model Training on 205k originations.
Generates out-of-fold meta-features for 12-Month Default and Early Voluntary Closure.
"""

import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

def train_twin_auxiliary(cust: pd.DataFrame, train_ids: set, test_ids: set, 
                         n_splits: int = 5, seed: int = 42, n_jobs: int = 16, verbose: bool = True):
    """
    Trains 5-fold Stratified LightGBM on all 205,637 originations in customers.csv for:
      1. aux_def12: 12-Month Default Flag
      2. aux_closed: Early voluntary account closure / full prepayment before month 12
    Returns:
      aux_df: pd.DataFrame with columns ['ID', 'aux_def12', 'aux_closed']
    """
    t0 = time.time()
    if verbose:
        print("\n--- Training Stage-1 Twin Auxiliary Models (205,637 originations) ---")

    APP = [c for c in cust.columns if c not in ('ID', '12-Month Default Flag')]
    closed = (~cust['ID'].isin(train_ids) & ~cust['ID'].isin(test_ids) & cust['12-Month Default Flag'].eq(0)).astype(int)

    aux_df = cust[['ID']].copy()

    cat_cols = [
        'Application Channel', 'Gender', 'Marital Status', 'Occupation Category',
        'Industry Category', 'Employment Type Category', 'Insurance Type',
        'Company Size Category', 'Business Entity Type', 'Residence Type',
        'Residence Ownership Status', 'Payday', 'Home Phone Number Available',
        'Mobile Phone Number Available', 'Employer Phone Number Available',
        'Driver Licence Number Available'
    ]
    cat_cols = [c for c in cat_cols if c in APP]

    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'learning_rate': 0.04,
        'num_leaves': 63,
        'min_child_samples': 50,
        'feature_fraction': 0.80,
        'bagging_fraction': 0.80,
        'bagging_freq': 1,
        'n_estimators': 400,
        'n_jobs': n_jobs,
        'random_state': seed,
        'verbose': -1
    }

    test_mask = cust['ID'].isin(test_ids)
    test_sub = cust[test_mask].reset_index(drop=True)

    for name, y_aux in [('aux_def12', cust['12-Month Default Flag']), ('aux_closed', closed)]:
        oof = np.zeros(len(cust), dtype=np.float32)
        test_preds_folds = np.zeros((n_splits, len(test_sub)), dtype=np.float32)

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

        for fold, (a, b) in enumerate(skf.split(cust, y_aux)):
            m = lgb.LGBMClassifier(**lgb_params)
            m.fit(
                cust[APP].iloc[a], y_aux.iloc[a],
                eval_set=[(cust[APP].iloc[b], y_aux.iloc[b])],
                categorical_feature=cat_cols,
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)]
            )
            oof[b] = m.predict_proba(cust[APP].iloc[b])[:, 1]
            test_preds_folds[fold] = m.predict_proba(test_sub[APP])[:, 1]

        score = roc_auc_score(y_aux, oof)
        if verbose:
            print(f"  ✓ Twin Auxiliary '{name}' 5-Fold OOF ROC-AUC: {score:.5f}")

        # Map predictions: OOF for train/cust, fold-mean for test
        test_sub[name] = test_preds_folds.mean(axis=0)
        aux_df[name] = oof
        # Replace test rows with fold-mean predictions
        test_score_map = dict(zip(test_sub['ID'], test_sub[name]))
        aux_df.loc[test_mask, name] = aux_df.loc[test_mask, 'ID'].map(test_score_map)

    if verbose:
        print(f"  ✓ Twin auxiliary modeling completed in {time.time() - t0:.2f}s")

    return aux_df

def run_auxiliary_ablation(data_dir: str = 'datasets', n_splits: int = 5, seed: int = 42, n_jobs: int = 16):
    """
    Executes a controlled 5-fold Stratified cross-validation A/B ablation test
    comparing LightGBM performance on identical folds with vs without twin auxiliary features.
    """
    from scipy import stats
    from sklearn.metrics import average_precision_score
    from src.data import load_and_clean_data
    from src.features import build_unified_features

    cat_cols = [
        'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
        'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
        'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag',
        'Income Proof Submitted'
    ]

    print("=" * 85)
    print("AIFUL HACKATHON: AUXILIARY MODEL CONTROLLED A/B ABLATION BENCHMARK")
    print("=" * 85)

    cust, train, test = load_and_clean_data(data_dir=data_dir)
    train_ids = set(train['ID'])
    test_ids = set(test['ID'])
    aux_df = train_twin_auxiliary(cust, train_ids, test_ids, n_splits=n_splits, seed=seed, n_jobs=n_jobs)

    X_full, _ = build_unified_features(train, cust, aux_df)
    y = train['24-Month Default Flag'].astype(int).values

    aux_cols = ['aux_def12', 'aux_closed']
    features_expA = [c for c in X_full.columns if c not in aux_cols]
    features_expB = list(X_full.columns)

    print(f"\nFeature Count - Exp A (Baseline): {len(features_expA)} | Exp B (With Auxiliary): {len(features_expB)}")

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(X_full, y))

    lgb_params = dict(
        n_estimators=4000, learning_rate=0.02, num_leaves=63, max_depth=8,
        min_child_samples=300, colsample_bytree=0.30, reg_lambda=10.0, subsample=0.8,
        subsample_freq=1, verbose=-1, n_jobs=n_jobs, random_state=seed
    )

    def run_cv(cols, name):
        print(f"\n--- Running {name} ---")
        t0 = time.time()
        valid_cats = [c for c in cat_cols if c in cols]
        Xc = X_full[cols].copy()
        for c in valid_cats:
            Xc[c] = Xc[c].fillna(-1).astype(int)

        oof = np.zeros(len(y), dtype=np.float32)
        fold_scores = []
        for fold, (trn_idx, val_idx) in enumerate(folds):
            m = lgb.LGBMClassifier(**lgb_params)
            m.fit(
                Xc.iloc[trn_idx], y[trn_idx],
                eval_set=[(Xc.iloc[val_idx], y[val_idx])],
                categorical_feature=valid_cats,
                callbacks=[lgb.early_stopping(200, verbose=False)]
            )
            val_p = m.predict_proba(Xc.iloc[val_idx])[:, 1]
            oof[val_idx] = val_p
            f_auc = roc_auc_score(y[val_idx], val_p)
            f_prauc = average_precision_score(y[val_idx], val_p)
            fold_scores.append((f_auc, f_prauc))
            print(f"  Fold {fold}: ROC-AUC = {f_auc:.5f} | PR-AUC = {f_prauc:.5f}")

        overall_auc = roc_auc_score(y, oof)
        overall_prauc = average_precision_score(y, oof)
        print(f"  {name} OOF ROC-AUC: {overall_auc:.5f} | PR-AUC: {overall_prauc:.5f} ({time.time() - t0:.1f}s)")
        return fold_scores, (overall_auc, overall_prauc)

    scores_A, oof_A = run_cv(features_expA, "Exp A (Without Auxiliary)")
    scores_B, oof_B = run_cv(features_expB, "Exp B (With Twin Auxiliary)")

    auc_A = [s[0] for s in scores_A]
    prauc_A = [s[1] for s in scores_A]
    auc_B = [s[0] for s in scores_B]
    prauc_B = [s[1] for s in scores_B]

    delta_auc = [b - a for a, b in zip(auc_A, auc_B)]
    delta_prauc = [b - a for a, b in zip(prauc_A, prauc_B)]

    t_stat_auc, p_val_auc = stats.ttest_rel(auc_B, auc_A)
    t_stat_prauc, p_val_prauc = stats.ttest_rel(prauc_B, prauc_A)

    print("\n" + "=" * 90)
    print(f"{'FOLD':<8} | {'EXP A: BASELINE':<24} | {'EXP B: WITH AUXILIARY':<24} | {'DIFFERENCE (B - A)':<20}")
    print(f"{'':<8} | {'ROC-AUC':<11} {'PR-AUC':<11} | {'ROC-AUC':<11} {'PR-AUC':<11} | {'Δ ROC-AUC':<10} {'Δ PR-AUC':<10}")
    print("-" * 90)

    for i in range(5):
        print(f"Fold {i:<3} | {auc_A[i]:<11.5f} {prauc_A[i]:<11.5f} | {auc_B[i]:<11.5f} {prauc_B[i]:<11.5f} | {delta_auc[i]:+10.5f} {delta_prauc[i]:+10.5f}")

    print("-" * 90)
    print(f"{'Mean':<8} | {np.mean(auc_A):<11.5f} {np.mean(prauc_A):<11.5f} | {np.mean(auc_B):<11.5f} {np.mean(prauc_B):<11.5f} | {np.mean(delta_auc):+10.5f} {np.mean(delta_prauc):+10.5f}")
    print(f"{'Std Dev':<8} | {np.std(auc_A):<11.5f} {np.std(prauc_A):<11.5f} | {np.std(auc_B):<11.5f} {np.std(prauc_B):<11.5f} | {np.std(delta_auc):10.5f} {np.std(delta_prauc):10.5f}")
    print(f"{'OOF Full':<8} | {oof_A[0]:<11.5f} {oof_A[1]:<11.5f} | {oof_B[0]:<11.5f} {oof_B[1]:<11.5f} | {oof_B[0] - oof_A[0]:+10.5f} {oof_B[1] - oof_A[1]:+10.5f}")
    print("=" * 90)

    print(f"\n  ★ Paired t-test: Δ ROC-AUC = {np.mean(delta_auc):+0.5f} (t = {t_stat_auc:0.3f}, p-value = {p_val_auc:0.4f})")
    print(f"  ★ Paired t-test: Δ PR-AUC  = {np.mean(delta_prauc):+0.5f} (t = {t_stat_prauc:0.3f}, p-value = {p_val_prauc:0.4f})")
    print("=" * 90)

