#!/usr/bin/env python3
"""
AIFUL Credit Default Prediction Hackathon
Unified Hardware-Optimized Machine Learning Pipeline
Author: Senior ML Engineer

Usage:
  python3 train.py                   # Train full LightGBM + CatBoost GPU + XGBoost GPU ensemble
  python3 train.py --models lgb      # Train LightGBM only (fast 15s benchmark)
  python3 train.py --no-gpu          # Force CPU execution for all models
  python3 train.py --eval-aux        # Run controlled Stage-1 Auxiliary Model A/B ablation
"""

import os
import sys
import time
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from src.data import load_and_clean_data
from src.auxiliary import train_twin_auxiliary, run_auxiliary_ablation
from src.features import build_unified_features
from src.models import train_lightgbm_cv, train_catboost_cv, train_xgboost_cv
from src.ensemble import optimize_rank_simplex, platt_calibrate, save_submission

T_COL = '24-Month Default Flag'

CAT_COLS = [
    'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
    'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
    'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag',
    'Income Proof Submitted'
]

def parse_args():
    parser = argparse.ArgumentParser(description="AIFUL Hackathon Training Pipeline")
    parser.add_argument('--data-dir', type=str, default='datasets', help='Path to datasets directory')
    parser.add_argument('--models', nargs='+', default=['lgb', 'cat', 'xgb'], choices=['lgb', 'cat', 'xgb'],
                        help='Model architectures to train (default: lgb cat xgb)')
    parser.add_argument('--n-splits', type=int, default=5, help='Cross-validation folds (default: 5)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--threads', type=int, default=16, help='CPU threads for OpenMP (default: 16)')
    parser.add_argument('--no-gpu', action='store_true', help='Disable GPU acceleration')
    parser.add_argument('--eval-aux', action='store_true', help='Run controlled Stage-1 auxiliary A/B benchmark')
    return parser.parse_args()

def main():
    args = parse_args()

    # Route: Controlled A/B Auxiliary Ablation
    if args.eval_aux:
        run_auxiliary_ablation(data_dir=args.data_dir, n_splits=args.n_splits, seed=args.seed, n_jobs=args.threads)
        return

    total_start = time.time()
    use_gpu = not args.no_gpu

    print("=" * 80)
    print("AIFUL CREDIT DEFAULT PREDICTION: GRANDMASTER PIPELINE")
    print(f"Hardware Configuration: {args.threads} CPU Threads | GPU Acceleration: {'ENABLED (RTX 4060)' if use_gpu else 'DISABLED'}")
    print(f"Models Selected: {', '.join(args.models).upper()}")
    print("=" * 80)

    # 1. Load and Sanitize Data
    cust, train, test = load_and_clean_data(data_dir=args.data_dir)
    tr_ids = train['ID'].values

    # 2. Train Stage-1 Twin Auxiliary Models (205k originations)
    train_ids = set(train['ID'])
    test_ids = set(test['ID'])
    aux_df = train_twin_auxiliary(cust, train_ids, test_ids, n_splits=args.n_splits, seed=args.seed, n_jobs=args.threads)

    # 3. Build Unified Feature Matrices
    print("\n[3/5] Engineering Unified Feature Matrices (171 features)...")
    t0 = time.time()
    X, _ = build_unified_features(train, cust, aux_df)
    Xt, te_ids = build_unified_features(test, cust, aux_df)
    y = train[T_COL].astype(int).values
    print(f"✓ Feature matrices ready in {time.time() - t0:.2f}s | Train: {X.shape} | Test: {Xt.shape}")

    # Free memory
    del cust, train, aux_df

    # 4. Train Selected Models
    print("\n[4/5] Training Selected Models on 5-Fold Stratified Cross-Validation...")
    oof_dict = {}
    test_dict = {}

    if 'lgb' in args.models:
        oof_lgb, test_lgb, sc_lgb = train_lightgbm_cv(X, y, Xt, CAT_COLS, n_splits=args.n_splits, seed=args.seed, n_jobs=args.threads)
        oof_dict['lgb'] = oof_lgb
        test_dict['lgb'] = test_lgb
        save_submission(test_lgb, te_ids, f"sub_lgb_auc_{sc_lgb['auc']:.5f}")

    if 'cat' in args.models:
        oof_cat, test_cat, sc_cat = train_catboost_cv(X, y, Xt, CAT_COLS, n_splits=args.n_splits, seed=args.seed, use_gpu=use_gpu, n_jobs=args.threads)
        oof_dict['cat'] = oof_cat
        test_dict['cat'] = test_cat
        save_submission(test_cat, te_ids, f"sub_cat_auc_{sc_cat['auc']:.5f}")

    if 'xgb' in args.models:
        oof_xgb, test_xgb, sc_xgb = train_xgboost_cv(X, y, Xt, CAT_COLS, n_splits=args.n_splits, seed=args.seed, use_gpu=use_gpu, n_jobs=args.threads)
        oof_dict['xgb'] = oof_xgb
        test_dict['xgb'] = test_xgb
        save_submission(test_xgb, te_ids, f"sub_xgb_auc_{sc_xgb['auc']:.5f}")

    # 5. Ensemble Optimization & Calibration (if 2+ models trained)
    final_oof_preds = None
    if len(oof_dict) > 1:
        print("\n[5/5] Optimizing Rank Simplex Blend & Monotonic Platt Calibration...")
        opt_oof_rk, opt_test_rk, weights, rank_auc = optimize_rank_simplex(oof_dict, test_dict, y)
        final_test_preds, final_oof_preds, calib_sc = platt_calibrate(opt_oof_rk, opt_test_rk, y)

        # Save Calibrated Grandmaster Blend
        blend_path = save_submission(final_test_preds, te_ids, f"sub_grandmaster_blend_auc_{calib_sc['auc']:.5f}")

        # Convenient root copy for immediate submission
        sub_default = pd.DataFrame({'ID': te_ids.values, '24-Month Default Flag': final_test_preds})
        sub_default.to_csv('submission.csv', index=False)

        # Optional Super-Ensemble with Harsh
        harsh_path = Path('harsh/submission.csv')
        if harsh_path.exists():
            harsh_sub = pd.read_csv(harsh_path)
            super_preds = 0.5 * final_test_preds + 0.5 * harsh_sub['24-Month Default Flag'].values
            save_submission(super_preds, te_ids, "sub_super_ensemble_grandmaster_x_harsh")

    # Save Out-Of-Fold Predictions to submissions/
    if len(oof_dict) > 0:
        oof_df = pd.DataFrame({'ID': tr_ids, 'true_target': y})
        for m in oof_dict:
            oof_df[f'oof_{m}'] = oof_dict[m]
        if final_oof_preds is not None:
            oof_df['oof_blend'] = final_oof_preds
        oof_path = Path('submissions/oof_predictions.csv')
        oof_df.to_csv(oof_path, index=False)
        print(f"  ✓ Saved out-of-fold predictions to: {oof_path.resolve()}")

    print("\n" + "=" * 80)
    print(f"ALL JOBS FINISHED SUCCESSFULLY IN {time.time() - total_start:.1f} SECONDS!")
    print("=" * 80)

if __name__ == '__main__':
    main()
