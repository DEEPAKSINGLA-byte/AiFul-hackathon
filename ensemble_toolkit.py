#!/usr/bin/env python3
"""
AIFUL Credit Default Prediction Hackathon: Teammate Ensemble Toolkit
Author: Team AIFUL

Usage:
  python3 ensemble_toolkit.py --method rank --output submissions/final_team_submission.csv
  python3 ensemble_toolkit.py --custom sub1.csv:0.5 sub2.csv:0.5 --output submissions/blend.csv
  python3 ensemble_toolkit.py --method super-harsh
"""

import os
import json
import argparse
from pathlib import Path
from src.ensemble import blend_rank_files, blend_prob_files, save_submission

TARGET_COL = '24-Month Default Flag'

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
        result_df = blend_rank_files(pairs) if args.method == 'rank' else blend_prob_files(pairs)

    # Mode 2: Super-Harsh 50/50 Diversity Blend
    elif args.method == 'super-harsh':
        gm_file = 'submissions/sub_grandmaster_blend_auc_0.75474.csv'
        harsh_file = 'harsh/submission.csv'
        if not os.path.exists(gm_file):
            gm_file = 'submission.csv'
        pairs = [(gm_file, 0.50), (harsh_file, 0.50)]
        result_df = blend_prob_files(pairs)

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
        result_df = blend_rank_files(pairs)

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
