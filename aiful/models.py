"""
Cross-validated model training for every model family (LightGBM / DART, CatBoost, XGBoost, PyTorch NN).

run_cv() is the single training loop used by all recipes: it handles k-fold x multi-seed bagging,
out-of-fold predictions and fold-averaged test predictions.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import CAT_COLS, DEFAULT_N_JOBS


@dataclass
class CVResult:
    oof: np.ndarray
    test: np.ndarray
    auc: float
    pr_auc: float
    seed_aucs: dict = field(default_factory=dict)
    runtime_sec: float = 0.0


def make_folds(y: np.ndarray, n_splits: int, seed: int) -> list:
    return list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def _split_params(params: dict):
    p = dict(params)
    early_stopping = p.pop('early_stopping', None)
    return p, early_stopping


# -----------------------------------------------------------------------------
# Per-family fold fitters: (X_tr, y_tr, X_val, y_val, Xt) -> (val_pred, test_pred)
# -----------------------------------------------------------------------------
class LGBTrainer:
    def __init__(self, params, cats, n_jobs, use_gpu=False):
        self.params, self.es = _split_params(params)
        self.cats = cats if cats else 'auto'
        self.n_jobs = n_jobs

    def prepare(self, X):
        return X

    def fit_predict(self, X_tr, y_tr, X_val, y_val, Xt, seed):
        import lightgbm as lgb
        m = lgb.LGBMClassifier(**self.params, n_jobs=self.n_jobs, random_state=seed)
        if self.es:
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], categorical_feature=self.cats,
                  callbacks=[lgb.early_stopping(self.es, verbose=False)])
        else:
            m.fit(X_tr, y_tr, categorical_feature=self.cats)
        return m.predict_proba(X_val)[:, 1], m.predict_proba(Xt)[:, 1]


class CatTrainer:
    def __init__(self, params, cats, n_jobs, use_gpu=False):
        self.params, self.es = _split_params(params)
        self.cats = cats
        self.params.update(dict(task_type='GPU', devices='0') if use_gpu else dict(thread_count=n_jobs))
        self.params.update(verbose=False, allow_writing_files=False)

    def prepare(self, X):
        X = X.copy()
        for c in self.cats:
            X[c] = X[c].astype(str)
        return X

    def fit_predict(self, X_tr, y_tr, X_val, y_val, Xt, seed):
        import catboost as cb
        pool = lambda X, y=None: cb.Pool(X, y, cat_features=self.cats or None)
        m = cb.CatBoostClassifier(**self.params, random_seed=seed)
        m.fit(pool(X_tr, y_tr), eval_set=pool(X_val, y_val), early_stopping_rounds=self.es, verbose=False)
        return m.predict_proba(pool(X_val))[:, 1], m.predict_proba(pool(Xt))[:, 1]


class XGBTrainer:
    def __init__(self, params, cats, n_jobs, use_gpu=False):
        self.params, self.es = _split_params(params)
        self.cats = cats
        self.params.update(tree_method='hist', enable_categorical=bool(cats))
        self.params.update(dict(device='cuda') if use_gpu else dict(n_jobs=n_jobs))
        if self.es:
            self.params['early_stopping_rounds'] = self.es

    def prepare(self, X):
        X = X.copy()
        for c in self.cats:
            X[c] = X[c].astype('category')
        return X

    def fit_predict(self, X_tr, y_tr, X_val, y_val, Xt, seed):
        import xgboost as xgb
        m = xgb.XGBClassifier(**self.params, random_state=seed)
        m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        return m.predict_proba(X_val)[:, 1], m.predict_proba(Xt)[:, 1]


TRAINERS = {'lgb': LGBTrainer, 'cat': CatTrainer, 'xgb': XGBTrainer}


def run_cv(model: str, params: dict, X: pd.DataFrame, y: np.ndarray, Xt: pd.DataFrame,
           n_splits: int = 5, seeds=(42,), fold_seed: int = None, use_cats: bool = True,
           n_jobs: int = DEFAULT_N_JOBS, use_gpu: bool = False, verbose: bool = True) -> CVResult:
    """
    K-fold x multi-seed training. fold_seed=None reshuffles the folds with every seed;
    an int keeps the same folds for all seeds. OOF and test predictions are averaged over seeds.
    """
    if model == 'nn':
        from .nn import run_nn_cv
        return run_nn_cv(params, X, y, Xt, n_splits=n_splits, seeds=seeds, use_gpu=True, verbose=verbose)

    t0 = time.time()
    cats = [c for c in CAT_COLS if c in X.columns] if use_cats else []
    trainer = TRAINERS[model](params, cats, n_jobs, use_gpu=use_gpu)
    Xp, Xtp = trainer.prepare(X), trainer.prepare(Xt)

    oof_total = np.zeros(len(y), dtype=np.float32)
    test_total = np.zeros(len(Xt), dtype=np.float32)
    seed_aucs = {}
    for s_idx, seed in enumerate(seeds):
        t_seed = time.time()
        oof_s = np.zeros(len(y), dtype=np.float32)
        test_s = np.zeros(len(Xt), dtype=np.float32)
        for trn, val in make_folds(y, n_splits, seed if fold_seed is None else fold_seed):
            p_val, p_te = trainer.fit_predict(Xp.iloc[trn], y[trn], Xp.iloc[val], y[val], Xtp, seed)
            oof_s[val] = p_val
            test_s += p_te / float(n_splits)

        seed_aucs[seed] = roc_auc_score(y, oof_s)
        oof_total += oof_s / float(len(seeds))
        test_total += test_s / float(len(seeds))
        if verbose:
            running = roc_auc_score(y, oof_total * len(seeds) / (s_idx + 1))
            print(f"  seed {seed:<5} ({s_idx + 1}/{len(seeds)}) | {n_splits}-fold AUC {seed_aucs[seed]:.5f} | "
                  f"running bagged AUC {running:.5f} ({time.time() - t_seed:.1f}s)")

    res = CVResult(oof_total, test_total, roc_auc_score(y, oof_total), average_precision_score(y, oof_total),
                   seed_aucs, time.time() - t0)
    if verbose:
        print(f"★ {model.upper()} OOF ROC-AUC {res.auc:.5f} | PR-AUC {res.pr_auc:.5f} ({res.runtime_sec:.1f}s)")
    return res
