"""
Stage-1 "twin" auxiliary models trained on all 205,637 originations in customers.csv.

  aux_def12  : out-of-fold probability of the 12-Month Default Flag
  aux_closed : out-of-fold probability of early voluntary closure / payoff before month 12

Train/test borrowers get out-of-fold scores (customers.csv rows) or fold-averaged scores (test rows),
so no 24-month label is ever used. Measured value on top of the behavioural features is ~neutral.
"""

import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import DATA_DIR, DEFAULT_N_JOBS, RUNS_DIR

AUX_CAT_COLS = [
    'Application Channel', 'Gender', 'Marital Status', 'Occupation Category',
    'Industry Category', 'Employment Type Category', 'Insurance Type',
    'Company Size Category', 'Business Entity Type', 'Residence Type',
    'Residence Ownership Status', 'Payday', 'Home Phone Number Available',
    'Mobile Phone Number Available', 'Employer Phone Number Available',
    'Driver Licence Number Available',
]


def train_twin_auxiliary(cust: pd.DataFrame, train_ids: set, test_ids: set, n_splits: int = 5,
                         seed: int = 42, n_jobs: int = DEFAULT_N_JOBS, verbose: bool = True) -> pd.DataFrame:
    """Returns a DataFrame with columns ['ID', 'aux_def12', 'aux_closed'] for every customer."""
    t0 = time.time()
    app = [c for c in cust.columns if c not in ('ID', '12-Month Default Flag')]
    cat_cols = [c for c in AUX_CAT_COLS if c in app]
    closed = (~cust['ID'].isin(train_ids) & ~cust['ID'].isin(test_ids)
              & cust['12-Month Default Flag'].eq(0)).astype(int)

    params = dict(objective='binary', metric='auc', learning_rate=0.04, num_leaves=63, min_child_samples=50,
                  feature_fraction=0.80, bagging_fraction=0.80, bagging_freq=1, n_estimators=400,
                  n_jobs=n_jobs, random_state=seed, verbose=-1)

    aux_df = cust[['ID']].copy()
    test_mask = cust['ID'].isin(test_ids)
    test_sub = cust[test_mask].reset_index(drop=True)

    for name, y_aux in [('aux_def12', cust['12-Month Default Flag']), ('aux_closed', closed)]:
        oof = np.zeros(len(cust), dtype=np.float32)
        test_folds = np.zeros((n_splits, len(test_sub)), dtype=np.float32)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (a, b) in enumerate(skf.split(cust, y_aux)):
            m = lgb.LGBMClassifier(**params)
            m.fit(cust[app].iloc[a], y_aux.iloc[a], eval_set=[(cust[app].iloc[b], y_aux.iloc[b])],
                  categorical_feature=cat_cols, callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)])
            oof[b] = m.predict_proba(cust[app].iloc[b])[:, 1]
            test_folds[fold] = m.predict_proba(test_sub[app])[:, 1]

        if verbose:
            print(f"  ✓ Auxiliary '{name}' {n_splits}-fold OOF AUC: {roc_auc_score(y_aux, oof):.5f}")
        aux_df[name] = oof
        test_score = dict(zip(test_sub['ID'], test_folds.mean(axis=0)))
        aux_df.loc[test_mask, name] = aux_df.loc[test_mask, 'ID'].map(test_score)

    if verbose:
        print(f"  ✓ Auxiliary models trained in {time.time() - t0:.1f}s")
    return aux_df


def get_aux_scores(cust: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, n_jobs: int = None,
                   seed: int = 42, use_cache: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Cached wrapper: auxiliary scores are deterministic, so they are computed once per dataset version."""
    cache = RUNS_DIR / 'cache' / f'aux_scores_seed{seed}.csv'
    data_mtime = max((DATA_DIR / f).stat().st_mtime for f in ('customers.csv', 'train.csv', 'test.csv'))
    if use_cache and cache.exists() and cache.stat().st_mtime > data_mtime:
        aux_df = pd.read_csv(cache, dtype={'aux_def12': np.float32, 'aux_closed': np.float32})
        if len(aux_df) == len(cust):
            if verbose:
                print(f"  ✓ Auxiliary scores loaded from cache ({cache.name})")
            return aux_df

    aux_df = train_twin_auxiliary(cust, set(train['ID']), set(test['ID']), n_splits=5, seed=seed,
                                  n_jobs=n_jobs or DEFAULT_N_JOBS, verbose=verbose)
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        aux_df.to_csv(cache, index=False, float_format='%.9g')
    return aux_df
