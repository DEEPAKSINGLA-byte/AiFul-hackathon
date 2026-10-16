#!/usr/bin/env python3
"""
AIFUL Credit Default Prediction Hackathon: Teammate Ensemble Toolkit
Author: Team AIFUL
Usage:
  python ensemble_toolkit.py --method rank --output final_team_submission.csv
  python ensemble_toolkit.py --custom sub1.csv:0.5 sub2.csv:0.5 --output blend.csv
  python ensemble_toolkit.py --super-harsh
"""

import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

TARGET_COL = '24-Month Default Flag'
ID_COL = 'ID'
EXPECTED_ROWS = 31330

def rank_normalize(series: np.ndarray) -> np.ndarray:
    """Computes empirical rank-percentiles scaled in (0, 1]."""
    return rankdata(series) / len(series)

def load_submission(path: str) -> pd.DataFrame:
    """Loads a submission file and verifies integrity."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Submission file not found: {path}")
    df = pd.read_csv(path)
    if ID_COL not in df.columns or TARGET_COL not in df.columns:
        raise ValueError(f"File {path} must contain '{ID_COL}' and '{TARGET_COL}' columns.")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"File {path} has {len(df)} rows; expected {EXPECTED_ROWS}.")
    if df[TARGET_COL].isna().sum() > 0:
        raise ValueError(f"File {path} contains NaN predictions.")
    return df

def blend_rank(sub_weight_pairs: list) -> pd.DataFrame:
    """
    Computes a weighted rank average across multiple submission files.
    This is the gold-standard method for ROC-AUC competitions because
    it removes calibration discrepancies between different model types.
    """
    base_df = None
    accumulated_ranks = None
    total_weight = 0.0

    print("\n--- Computing Weighted Rank-Average Blend ---")
    for file_path, weight in sub_weight_pairs:
        if weight <= 0:
            print(f"  Skipping {file_path} (weight = {weight})")
            continue
        df = load_submission(file_path)
        if base_df is None:
            base_df = df[[ID_COL]].copy()
            accumulated_ranks = np.zeros(len(df), dtype=np.float64)

        r = rank_normalize(df[TARGET_COL].values)
        accumulated_ranks += weight * r
        total_weight += weight
        print(f"  + Added: {Path(file_path).name:<45} (weight: {weight:.2f})")

    accumulated_ranks /= total_weight
    # Final normalization into [0, 1]
    final_ranks = rank_normalize(accumulated_ranks)
    base_df[TARGET_COL] = final_ranks
    return base_df

def blend_probability(sub_weight_pairs: list) -> pd.DataFrame:
    """Computes a direct weighted probability average."""
    base_df = None
    accumulated_probs = None
    total_weight = 0.0

    print("\n--- Computing Weighted Probability Blend ---")
    for file_path, weight in sub_weight_pairs:
        if weight <= 0:
            continue
        df = load_submission(file_path)
        if base_df is None:
            base_df = df[[ID_COL]].copy()
            accumulated_probs = np.zeros(len(df), dtype=np.float64)

        accumulated_probs += weight * df[TARGET_COL].values
        total_weight += weight
        print(f"  + Added: {Path(file_path).name:<45} (weight: {weight:.2f})")

    accumulated_probs /= total_weight
    base_df[TARGET_COL] = accumulated_probs
    return base_df

def main():
    parser = argparse.ArgumentParser(description="Ensemble Toolkit for AIFUL Competition Submissions")
    parser.add_argument('--config', type=str, default='ensemble_weights.json', help='Path to ensemble_weights.json')
    parser.add_argument('--method', type=str, choices=['rank', 'prob', 'super-harsh'], default='rank',
                        help='Blending method: rank, prob, or super-harsh (50/50 Grandmaster x Harsh)')
    parser.add_argument('--output', type=str, default='submissions/final_team_ensemble.csv', help='Output submission path')
    parser.add_argument('--custom', nargs='+', help='Custom file:weight list, e.g. sub1.csv:0.6 sub2.csv:0.4')

    args = parser.parse_args()

    # Mode 1: Custom User Weight Specification
    if args.custom:
        pairs = []
        for item in args.custom:
            parts = item.split(':')
            path = parts[0]
            w = float(parts[1]) if len(parts) > 1 else 1.0
            pairs.append((path, w))
        result_df = blend_rank(pairs) if args.method == 'rank' else blend_probability(pairs)

    # Mode 2: Super-Harsh 50/50 Diversity Blend
    elif args.method == 'super-harsh':
        gm_file = 'submissions/sub_grandmaster_blend_auc_0.75474.csv'
        harsh_file = 'harsh/submission.csv'
        if not os.path.exists(gm_file):
            gm_file = 'submission_grandmaster_blend.csv'
        pairs = [(gm_file, 0.50), (harsh_file, 0.50)]
        result_df = blend_probability(pairs)

    # Mode 3: Config-driven Grandmaster Blend from JSON
    else:
        with open(args.config, 'r') as f:
            cfg = json.load(f)
        weights_dict = cfg['ensemble_configurations']['config_1_grandmaster_rank_blend']['model_weights']
        files_dict = {
            'LightGBM': cfg['single_model_benchmarks']['LightGBM']['submission_file'],
            'CatBoost': cfg['single_model_benchmarks']['CatBoost']['submission_file'],
            'XGBoost': cfg['single_model_benchmarks']['XGBoost']['submission_file']
        }
        pairs = [(files_dict[m], weights_dict[m]) for m in weights_dict]
        result_df = blend_rank(pairs)

    # Save output
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(out_path, index=False)

    print("\n" + "=" * 70)
    print(f"SUCCESS: Ensemble saved to: {out_path.resolve()}")
    print(f"  Rows:        {len(result_df):,}")
    print(f"  Null Values: {result_df.isna().sum().sum()}")
    print(f"  Mean Pred:   {result_df[TARGET_COL].mean():.4f}")
    print(f"  Min / Max:   [{result_df[TARGET_COL].min():.4f}, {result_df[TARGET_COL].max():.4f}]")
    print("=" * 70)

if __name__ == '__main__':
    main()
