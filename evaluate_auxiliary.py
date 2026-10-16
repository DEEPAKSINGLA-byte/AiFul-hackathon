#!/usr/bin/env python3
"""
AIFUL Credit Default Prediction Hackathon
Auxiliary Model Evaluation & A/B Ablation Benchmark
Delegates to core implementation in src.auxiliary.run_auxiliary_ablation.

Usage:
  python3 evaluate_auxiliary.py
"""

import argparse
from src.auxiliary import run_auxiliary_ablation

def main():
    parser = argparse.ArgumentParser(description="AIFUL Auxiliary Model A/B Ablation Benchmark")
    parser.add_argument('--data-dir', type=str, default='datasets', help='Datasets directory')
    parser.add_argument('--n-splits', type=int, default=5, help='Cross-validation folds')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--threads', type=int, default=16, help='CPU threads')
    args = parser.parse_args()

    run_auxiliary_ablation(data_dir=args.data_dir, n_splits=args.n_splits, seed=args.seed, n_jobs=args.threads)

if __name__ == '__main__':
    main()
