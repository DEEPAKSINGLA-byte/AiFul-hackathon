"""Helpers shared by the experiment suites: fixed-fold out-of-fold evaluation of a feature matrix."""

import time
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from aiful.config import CAT_COLS, DEFAULT_N_JOBS, RUNS_DIR
from aiful.models import TRAINERS

EXPERIMENT_OUT = RUNS_DIR / 'experiments'   # large OOF matrices (gitignored)


def oof_cv(model: str, params: dict, X, y, folds, use_cats: bool = True, n_jobs: int = DEFAULT_N_JOBS, seed: int = 42):
    """Out-of-fold predictions of one model family on fixed folds. Returns (oof, per-fold AUCs, per-fold PR-AUCs)."""
    X = X.copy()
    cats = [c for c in CAT_COLS if c in X.columns] if use_cats else []
    for c in cats:
        X[c] = X[c].fillna(-1).astype(int)
    trainer = TRAINERS[model](params, cats, n_jobs)
    Xp = trainer.prepare(X)
    oof = np.zeros(len(y), dtype=np.float32)
    fold_auc, fold_pr = [], []
    for trn, val in folds:
        p_val, _ = trainer.fit_predict(Xp.iloc[trn], y[trn], Xp.iloc[val], y[val], Xp.iloc[:1], seed)
        oof[val] = p_val
        fold_auc.append(roc_auc_score(y[val], p_val))
        fold_pr.append(average_precision_score(y[val], p_val))
    return oof, fold_auc, fold_pr


def evaluate(name: str, model: str, params: dict, X, y, folds, use_cats: bool = True, verbose: bool = True, **kw):
    """Evaluates a feature matrix and returns (result row, oof)."""
    t0 = time.time()
    oof, fold_auc, fold_pr = oof_cv(model, params, X, y, folds, use_cats=use_cats, **kw)
    row = dict(experiment_name=name, num_features=X.shape[1], oof_roc_auc=roc_auc_score(y, oof),
               mean_fold_auc=np.mean(fold_auc), std_fold_auc=np.std(fold_auc),
               **{f'fold{i}_auc': a for i, a in enumerate(fold_auc)},
               oof_pr_auc=average_precision_score(y, oof), mean_fold_prauc=np.mean(fold_pr),
               std_fold_prauc=np.std(fold_pr), runtime_sec=round(time.time() - t0, 2))
    if verbose:
        print(f"{name:<46} | feats {X.shape[1]:<3} | OOF AUC {row['oof_roc_auc']:.5f} (±{row['std_fold_auc']:.4f}) "
              f"| PR-AUC {row['oof_pr_auc']:.5f} | {row['runtime_sec']:.1f}s")
    return row, oof
