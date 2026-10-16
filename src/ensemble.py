"""
Ensemble Optimization & Calibration Module.
Methods:
  - Rank-normalized simplex optimization
  - Monotonic Platt logistic scaling
  - Non-overwriting submission export & validation
"""

import os
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

def rank_normalize(series: np.ndarray) -> np.ndarray:
    """Computes empirical rank-percentiles scaled in (0, 1]."""
    return rankdata(series) / len(series)

def optimize_rank_simplex(oof_dict: dict, test_dict: dict, y: np.ndarray, step: float = 0.05, verbose: bool = True):
    """
    Finds optimal simplex blend weights on rank-normalized predictions to maximize ROC-AUC.
    """
    names = sorted(oof_dict.keys())
    oof_rk = {n: rank_normalize(oof_dict[n]) for n in names}
    test_rk = {n: rank_normalize(test_dict[n]) for n in names}

    if verbose:
        print("\n--- Optimizing Simplex Rank Blend ---")
        for n in names:
            print(f"  Rank OOF AUC - {n:8}: {roc_auc_score(y, oof_rk[n]):.5f}")

    best_score = 0.0
    best_weights = None
    steps = np.arange(0, 1.0001, step)

    for w in itertools.product(steps, repeat=len(names)):
        if abs(sum(w) - 1.0) > 1e-9:
            continue
        blend_oof = sum(wi * oof_rk[n] for wi, n in zip(w, names))
        score = roc_auc_score(y, blend_oof)
        if score > best_score:
            best_score = score
            best_weights = w

    weight_map = dict(zip(names, np.round(best_weights, 3)))
    opt_oof_rk = sum(weight_map[n] * oof_rk[n] for n in names)
    opt_test_rk = sum(weight_map[n] * test_rk[n] for n in names)

    if verbose:
        print(f"  ★ Optimal Simplex Weights: {weight_map}")
        print(f"  ★ Best Rank-Blend OOF ROC-AUC: {best_score:.5f}")

    return opt_oof_rk, opt_test_rk, weight_map, best_score

def platt_calibrate(oof_blend: np.ndarray, test_blend: np.ndarray, y: np.ndarray, verbose: bool = True):
    """
    Monotone Platt Scaling: Rank-Blend -> Calibrated Probabilities matching base default rate.
    """
    def log_odds_feat(v):
        eps = 1e-6
        v_clip = np.clip(v, eps, 1.0 - eps)
        return np.column_stack([np.log(v_clip), np.log(1.0 - v_clip)])

    platt = LogisticRegression(C=1e6, solver='lbfgs')
    platt.fit(log_odds_feat(oof_blend), y)
    assert platt.coef_[0][0] > 0 and platt.coef_[0][1] < 0, "Platt mapping must be strictly monotonic"

    p_oof = platt.predict_proba(log_odds_feat(oof_blend))[:, 1]
    p_test = platt.predict_proba(log_odds_feat(test_blend))[:, 1]

    auc = roc_auc_score(y, p_oof)
    prauc = average_precision_score(y, p_oof)
    loss = log_loss(y, p_oof)

    if verbose:
        print(f"  ★ Calibrated OOF ROC-AUC: {auc:.5f} | PR-AUC: {prauc:.5f} | Log-Loss: {loss:.5f}")

    return p_test, p_oof, {'auc': auc, 'prauc': prauc, 'logloss': loss}

def save_submission(preds: np.ndarray, test_ids: pd.Series, base_name: str, 
                    sub_dir: str = 'submissions', verbose: bool = True) -> Path:
    """
    Saves predictions safely into sub_dir.
    Never overwrites existing files; appends _v2, _v3 if necessary.
    """
    out_dir = Path(sub_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_path = out_dir / f"{base_name}.csv"
    if target_path.exists():
        version = 2
        while True:
            target_path = out_dir / f"{base_name}_v{version}.csv"
            if not target_path.exists():
                break
            version += 1

    sub_df = pd.DataFrame({
        'ID': test_ids.values,
        '24-Month Default Flag': preds
    })

    # Sanity checks
    assert len(sub_df) == 31330, f"Expected 31,330 rows, got {len(sub_df)}"
    assert sub_df['24-Month Default Flag'].isna().sum() == 0, "Found NaNs in predictions!"

    sub_df.to_csv(target_path, index=False)

    if verbose:
        print(f"  ✓ Saved submission: {target_path.resolve()}")
        print(f"    Rows: {len(sub_df):,} | Nulls: 0 | Mean: {sub_df['24-Month Default Flag'].mean():.4f} | Range: [{sub_df['24-Month Default Flag'].min():.4f}, {sub_df['24-Month Default Flag'].max():.4f}]")

    return target_path

def load_submission(path: str, expected_rows: int = 31330) -> pd.DataFrame:
    """Loads a submission file and validates schema and row counts."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Submission file not found: {path}")
    df = pd.read_csv(p)
    if 'ID' not in df.columns or '24-Month Default Flag' not in df.columns:
        raise ValueError(f"File {path} must contain 'ID' and '24-Month Default Flag' columns.")
    if len(df) != expected_rows:
        raise ValueError(f"File {path} has {len(df)} rows; expected {expected_rows}.")
    if df['24-Month Default Flag'].isna().sum() > 0:
        raise ValueError(f"File {path} contains NaN predictions.")
    return df

def blend_rank_files(sub_weight_pairs: list, verbose: bool = True) -> pd.DataFrame:
    """
    Computes weighted rank average across multiple submission CSVs.
    Eliminates calibration discrepancy between different model families.
    """
    base_df = None
    accumulated_ranks = None
    total_weight = 0.0

    if verbose:
        print("\n--- Computing Weighted Rank-Average Blend ---")
    for file_path, weight in sub_weight_pairs:
        if weight <= 0:
            continue
        df = load_submission(file_path)
        if base_df is None:
            base_df = df[['ID']].copy()
            accumulated_ranks = np.zeros(len(df), dtype=np.float64)

        r = rank_normalize(df['24-Month Default Flag'].values)
        accumulated_ranks += weight * r
        total_weight += weight
        if verbose:
            print(f"  + Added: {Path(file_path).name:<45} (weight: {weight:.2f})")

    accumulated_ranks /= total_weight
    base_df['24-Month Default Flag'] = rank_normalize(accumulated_ranks)
    return base_df

def blend_prob_files(sub_weight_pairs: list, verbose: bool = True) -> pd.DataFrame:
    """Computes a direct weighted probability average across submission CSVs."""
    base_df = None
    accumulated_probs = None
    total_weight = 0.0

    if verbose:
        print("\n--- Computing Weighted Probability Blend ---")
    for file_path, weight in sub_weight_pairs:
        if weight <= 0:
            continue
        df = load_submission(file_path)
        if base_df is None:
            base_df = df[['ID']].copy()
            accumulated_probs = np.zeros(len(df), dtype=np.float64)

        accumulated_probs += weight * df['24-Month Default Flag'].values
        total_weight += weight
        if verbose:
            print(f"  + Added: {Path(file_path).name:<45} (weight: {weight:.2f})")

    accumulated_probs /= total_weight
    base_df['24-Month Default Flag'] = accumulated_probs
    return base_df

