"""
High-level workflows used by run.py: train a recipe, blend runs, blend submission files, tune LightGBM.
"""

import json
import time
from datetime import datetime

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import COMBOS, DEFAULT_N_JOBS, PARAMS, RECIPES, RUNS_DIR, TARGET
from .data import load_and_clean_data
from .ensemble import optimize_weights, platt_calibrate, rank_blend, rank_normalize
from .features import build_features
from .io import load_run, load_submission, save_run, save_submission
from .models import make_folds, run_cv

_DATA = {}
_FEATURES = {}


def _data():
    if 'd' not in _DATA:
        _DATA['d'] = load_and_clean_data()
    return _DATA['d']


def _features(feature_set: str, n_jobs: int):
    if feature_set not in _FEATURES:
        cust, train, test = _data()
        _FEATURES[feature_set] = build_features(train, test, cust, feature_set, n_jobs=n_jobs)
    return _FEATURES[feature_set]


def _smoke_params(params: dict) -> dict:
    p = dict(params)
    for k in ('n_estimators', 'iterations'):
        if k in p:
            p[k] = 60
    if 'epochs' in p:
        p['epochs'] = 1
    return p


def train_recipe(recipe: str, n_jobs: int = DEFAULT_N_JOBS, seeds=None, folds=None, use_gpu: bool = False,
                 submit: bool = True, smoke: bool = False, note: str = ''):
    """Trains one recipe from config.RECIPES. Returns the run directory (None in smoke mode)."""
    spec = RECIPES[recipe]
    params = PARAMS[spec['params']]
    seeds = seeds or spec['seeds']
    folds = folds or spec['folds']
    if smoke:
        params, seeds, folds = _smoke_params(params), seeds[:1], 2

    print("\n" + "=" * 90)
    print(f"RECIPE '{recipe}': {spec['model']} / params '{spec['params']}' / features '{spec['features']}' / "
          f"{folds} folds x seeds {seeds}{'  [SMOKE TEST]' if smoke else ''}")
    print("=" * 90)

    X, Xt, y, tr_ids, te_ids = _features(spec['features'], n_jobs)
    res = run_cv(spec['model'], params, X, y, Xt, n_splits=folds, seeds=seeds, fold_seed=spec.get('fold_seed'),
                 use_cats=spec.get('use_cats', True), n_jobs=n_jobs, use_gpu=use_gpu)
    if smoke:
        return None

    meta = dict(kind='train', recipe=recipe, model=spec['model'], params_preset=spec['params'], params=params,
                features=spec['features'], n_features=X.shape[1], folds=folds, seeds=list(seeds),
                fold_seed=spec.get('fold_seed'), use_cats=spec.get('use_cats', True), gpu=use_gpu,
                n_jobs=n_jobs, cv_auc=res.auc, cv_pr_auc=res.pr_auc, seed_aucs=res.seed_aucs,
                runtime_sec=round(res.runtime_sec, 1), reference_cv_auc=spec.get('cv_auc'), note=note)
    run_dir = save_run(recipe, res.oof, res.test, tr_ids, te_ids, y, meta)
    if submit:
        save_submission(res.test, te_ids, recipe, res.auc, res.pr_auc, run_dir=run_dir, note=note)
    return run_dir


def blend_runs(refs: list, name: str = None, weights: list = None, submit: bool = True, note: str = ''):
    """
    Rank-blends saved runs. Weights are optimised on the out-of-fold predictions unless given explicitly;
    the blended score is mapped to probabilities with a monotone Platt fit (ROC-AUC unchanged).
    """
    runs = [load_run(r) for r in refs]
    base_oof, base_test = runs[0][2], runs[0][3]
    y = base_oof[TARGET].values
    oof_dict, test_dict, components = {}, {}, []
    for run_dir, meta, oof, test in runs:
        assert (oof['ID'].values == base_oof['ID'].values).all(), f"{run_dir.name}: train ID order differs"
        assert (test['ID'].values == base_test['ID'].values).all(), f"{run_dir.name}: test ID order differs"
        key = run_dir.name
        oof_dict[key], test_dict[key] = oof['oof'].values, test['pred'].values
        components.append(dict(run=key, cv_auc=meta.get('cv_auc')))

    print("\n" + "=" * 90)
    print("RANK BLEND OF RUNS")
    print("=" * 90)
    for c in components:
        print(f"  {c['run']:<55} OOF AUC {roc_auc_score(y, oof_dict[c['run']]):.5f}")
    keys = list(oof_dict)
    if len(keys) > 1:
        corr = np.corrcoef([rank_normalize(oof_dict[k]) for k in keys])
        print("  rank correlations:", ', '.join(f"{i}-{j}: {corr[i, j]:.4f}"
                                                for i in range(len(keys)) for j in range(i + 1, len(keys))))

    w = dict(zip(keys, weights)) if weights else optimize_weights(oof_dict, y)
    blend_oof, blend_test = rank_blend(oof_dict, w), rank_blend(test_dict, w)
    auc, pr_auc = roc_auc_score(y, blend_oof), average_precision_score(y, blend_oof)
    p_oof, p_test = platt_calibrate(blend_oof, blend_test, y)
    for k in keys:
        print(f"  weight {w[k]:.4f}  {k}")
    print(f"★ BLEND OOF ROC-AUC {auc:.5f} | PR-AUC {pr_auc:.5f} | calibrated mean prob {p_test.mean():.4f}")

    name = name or 'blend-' + '+'.join(m.get('recipe', 'run') for _, m, _, _ in runs)
    meta = dict(kind='blend', components=components, weights={k: float(v) for k, v in w.items()},
                weights_optimised=weights is None, cv_auc=auc, cv_pr_auc=pr_auc, note=note)
    run_dir = save_run(name, p_oof, p_test, base_oof['ID'], base_test['ID'], y, meta)
    if submit:
        save_submission(p_test, base_test['ID'], name, auc, pr_auc, run_dir=run_dir, note=note)
    return run_dir


def blend_files(pairs: list, name: str, method: str = 'rank', note: str = ''):
    """Weighted blend of existing submission CSVs (no OOF available, so no CV score: file is tagged cvNA)."""
    dfs = [(load_submission(p), float(w)) for p, w in pairs]
    ids = dfs[0][0]['ID']
    for df, _ in dfs:
        assert (df['ID'].values == ids.values).all(), "Submission ID orders differ"
    total = sum(w for _, w in dfs)
    if method == 'rank':
        preds = rank_normalize(sum(w * rank_normalize(df[TARGET].values) for df, w in dfs) / total)
    else:
        preds = sum(w * df[TARGET].values for df, w in dfs) / total
    for p, w in pairs:
        print(f"  + {p} (weight {float(w):.3f})")
    note = note or f"{method} blend of " + '; '.join(f"{p}:{w}" for p, w in pairs)
    return save_submission(preds, ids, name, cv_auc=None, note=note)


def train_combo(combo: str, n_jobs: int, use_gpu: bool = False, smoke: bool = False):
    run_dirs = [train_recipe(r, n_jobs=n_jobs, use_gpu=use_gpu, submit=False, smoke=smoke) for r in COMBOS[combo]]
    if not smoke:
        return blend_runs([str(d) for d in run_dirs], name=combo)


def tune_lgb(n_trials: int = 35, n_jobs: int = DEFAULT_N_JOBS, final: bool = False):
    """Optuna multivariate-TPE search over LightGBM shape/regularisation on the 'inter' feature set."""
    import optuna
    import lightgbm as lgb
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    X, Xt, y, tr_ids, te_ids = _features('inter', n_jobs)
    from .config import CAT_COLS
    cats = [c for c in CAT_COLS if c in X.columns]
    folds = make_folds(y, 5, 42)

    def objective(trial):
        params = dict(
            n_estimators=3500, learning_rate=0.03, subsample_freq=1, verbose=-1, n_jobs=n_jobs, random_state=42,
            num_leaves=trial.suggest_int('num_leaves', 28, 56),
            max_depth=trial.suggest_int('max_depth', 5, 8),
            min_child_samples=trial.suggest_int('min_child_samples', 50, 150),
            colsample_bytree=trial.suggest_float('colsample_bytree', 0.35, 0.60, step=0.05),
            subsample=trial.suggest_float('subsample', 0.70, 0.90, step=0.05),
            reg_lambda=trial.suggest_float('reg_lambda', 1.0, 15.0, log=True),
            reg_alpha=trial.suggest_float('reg_alpha', 0.0, 5.0),
            cat_smooth=trial.suggest_float('cat_smooth', 10.0, 80.0),
            cat_l2=trial.suggest_float('cat_l2', 1.0, 25.0))
        oof = np.zeros(len(y), dtype=np.float32)
        for trn, val in folds:
            m = lgb.LGBMClassifier(**params)
            m.fit(X.iloc[trn], y[trn], eval_set=[(X.iloc[val], y[val])], categorical_feature=cats,
                  callbacks=[lgb.early_stopping(150, verbose=False)])
            oof[val] = m.predict_proba(X.iloc[val])[:, 1]
        auc = roc_auc_score(y, oof)
        print(f"  trial {trial.number:2d}: AUC {auc:.5f} | {trial.params}")
        return auc

    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42, multivariate=True))
    study.enqueue_trial(dict(num_leaves=40, max_depth=7, min_child_samples=80, colsample_bytree=0.50,
                             subsample=0.80, reg_lambda=2.0, reg_alpha=0.0, cat_smooth=10.0, cat_l2=10.0))
    t0 = time.time()
    study.optimize(objective, n_trials=n_trials)

    out_dir = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_optuna-lgb"
    out_dir.mkdir(parents=True)
    (out_dir / 'best_params.json').write_text(json.dumps(dict(best_auc=study.best_value, **study.best_params,
                                                             n_trials=n_trials, runtime_sec=time.time() - t0), indent=2))
    print(f"\n★ Best 5-fold AUC {study.best_value:.5f} with {study.best_params}")
    print(f"  saved to {out_dir}/best_params.json -> copy into PARAMS['lgb_optuna'] in aiful/config.py to use it")

    if final:
        PARAMS['lgb_optuna_tuned'] = dict(PARAMS['lgb_optuna'], **study.best_params)
        RECIPES['lgb-optuna-tuned-3seed'] = dict(RECIPES['lgb-optuna-3seed'], params='lgb_optuna_tuned')
        train_recipe('lgb-optuna-tuned-3seed', n_jobs=n_jobs)
