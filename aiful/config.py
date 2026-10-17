"""
Central configuration: paths, column constants, model presets and training recipes.

Every number that used to be copy-pasted across the old train_*.py scripts lives here,
so a recipe can be reproduced (or tweaked) from one place.
"""

import os
from pathlib import Path

# -----------------------------------------------------------------------------
# Paths (all relative to the repository root, so commands work from any cwd)
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get('AIFUL_DATA_DIR', ROOT / 'datasets'))
SUBMISSIONS_DIR = ROOT / 'submissions'          # final Kaggle CSVs only (never overwritten)
RUNS_DIR = ROOT / 'runs'                        # per-run OOF/test predictions + metadata
SUBMISSION_LOG = RUNS_DIR / 'submission_log.csv'
REPORTS_DIR = ROOT / 'reports'
PLOTS_DIR = REPORTS_DIR / 'eda_plots'
ADV_PLOTS_DIR = REPORTS_DIR / 'advanced_eda_plots'
ADV_ARTIFACTS_DIR = REPORTS_DIR / 'advanced_eda_artifacts'

# -----------------------------------------------------------------------------
# Dataset constants
# -----------------------------------------------------------------------------
TARGET = '24-Month Default Flag'
N_TEST_ROWS = 31330
OVERLAP_COLS = ['Marital Status', 'Insurance Type', 'Company Size Category']
CAT_COLS = [
    'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
    'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
    'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag',
    'Income Proof Submitted',
]

# 24 OpenMP threads on the 28-vCPU remote node; all cores on smaller machines.
DEFAULT_N_JOBS = int(os.environ.get('AIFUL_N_JOBS', min(24, os.cpu_count() or 1)))

# -----------------------------------------------------------------------------
# Model presets (hyper-parameters exactly as used for the recorded scores)
# 'early_stopping' is consumed by the trainer, everything else goes to the model.
# -----------------------------------------------------------------------------
_LGB_COMMON = dict(n_estimators=4500, learning_rate=0.025, max_depth=7, subsample_freq=1, verbose=-1)

PARAMS = {
    # Original src/models.py LightGBM (train.py, 0.75363)
    'lgb_base': dict(_LGB_COMMON, num_leaves=35, min_child_samples=80, colsample_bytree=0.50,
                     reg_lambda=2.0, subsample=0.8, early_stopping=200),
    # 3-seed recipe from seed_blend_experiment.py (0.75456 CV / 0.76836 public, team best)
    'lgb_3seed': dict(_LGB_COMMON, num_leaves=40, min_child_samples=80, colsample_bytree=0.50,
                      reg_lambda=2.0, subsample=0.8, early_stopping=200),
    # Winning Optuna trial (35-trial multivariate TPE study, see tune command)
    'lgb_optuna': dict(_LGB_COMMON, num_leaves=45, min_child_samples=75, colsample_bytree=0.45,
                       subsample=0.70, reg_lambda=1.3726, reg_alpha=3.7973, cat_smooth=24.31, cat_l2=23.33,
                       early_stopping=200),
    # Variant used by the post-EDA ensemble (train_post_eda_sota_ensemble.py)
    'lgb_post_eda': dict(_LGB_COMMON, num_leaves=45, min_child_samples=75, colsample_bytree=0.48,
                         subsample=0.72, reg_alpha=2.45, reg_lambda=5.12, min_split_gain=0.02,
                         objective='binary', metric='auc', early_stopping=150),
    # LightGBM DART (tree dropout); DART does not support early stopping
    'dart': dict(boosting_type='dart', drop_rate=0.10, skip_drop=0.50, max_drop=50, n_estimators=1800,
                 learning_rate=0.035, num_leaves=40, max_depth=7, min_child_samples=80,
                 colsample_bytree=0.45, subsample=0.75, subsample_freq=1, reg_lambda=2.0, reg_alpha=2.0,
                 cat_smooth=20.0, cat_l2=20.0, verbose=-1, early_stopping=None),
    'cat': dict(iterations=2500, learning_rate=0.03, depth=6, l2_leaf_reg=5.0, eval_metric='AUC',
                early_stopping=150),
    'cat_post_eda': dict(iterations=2500, learning_rate=0.035, depth=6, l2_leaf_reg=5.0, eval_metric='AUC',
                         early_stopping=100),
    # Note: the original XGBoost run passed an eval_set but no early stopping, so all trees are used.
    'xgb': dict(n_estimators=3000, learning_rate=0.025, max_depth=5, min_child_weight=10, subsample=0.8,
                colsample_bytree=0.50, reg_lambda=3.0, gamma=0.5, eval_metric='auc', early_stopping=None),
    # Harsh's XGBoost settings (0.7533 local / 0.7552 tuned in his pipeline)
    'xgb_tuned': dict(n_estimators=6000, learning_rate=0.02, max_depth=5, min_child_weight=10, subsample=0.8,
                      colsample_bytree=0.40, reg_lambda=5.0, gamma=0.5, eval_metric='auc', early_stopping=200),
    # Harsh's LightGBM shape: deeper, heavily regularised, narrow column sampling (0.75423 in his pipeline)
    'lgb_harsh': dict(n_estimators=8000, learning_rate=0.01, num_leaves=63, max_depth=8, min_child_samples=300,
                      colsample_bytree=0.30, reg_lambda=10.0, subsample=0.8, subsample_freq=1, verbose=-1,
                      early_stopping=300),
    # Tabular ResNet with entity embeddings (train_local_pytorch_gpu.py)
    'nn': dict(hidden_dim=256, num_blocks=3, dropout=0.20, batch_size=1024, epochs=18, lr=1.2e-3,
               weight_decay=1e-4),
}

# -----------------------------------------------------------------------------
# Feature sets: ordered feature groups + whether Stage-1 auxiliary scores are joined.
# Group order matters for reproducibility (LightGBM column sampling is index based).
# -----------------------------------------------------------------------------
FEATURE_SETS = {
    'unified':  dict(groups=['unified'], aux=True),                          # 171 features
    'inter':    dict(groups=['unified', 'interactions'], aux=True),          # + 12 ratio/delinquency interactions
    'full':     dict(groups=['unified', 'interactions_calendar'], aux=True), # + calendar seasonality (196)
    'post_eda': dict(groups=['unified', 'post_eda'], aux=True),              # + post-EDA forensic features
    'full_traj': dict(groups=['unified', 'interactions_calendar', 'trajectory'], aux=True),  # full + repay-drop/APR flags
    'full_all': dict(groups=['unified', 'interactions_calendar', 'trajectory', 'post_eda'], aux=True),
    'nn':       dict(groups=['unified'], aux=False),                         # NN baseline (no aux scores)
}

# -----------------------------------------------------------------------------
# Recipes: one named, reproducible training configuration each.
#   fold_seed=None -> folds are reshuffled with every seed (StratifiedKFold(random_state=seed))
#   fold_seed=int  -> the same folds for every seed
#   use_cats=False -> categorical codes are passed as plain integers (as the post-EDA run did)
# 'cv_auc' is the score recorded when the recipe was first run (for reference only).
# -----------------------------------------------------------------------------
RECIPES = {
    'lgb-base':          dict(model='lgb', params='lgb_base', features='unified', folds=5, seeds=[42],
                              cv_auc=0.75363, origin='train.py --models lgb'),
    'cat':               dict(model='cat', params='cat', features='unified', folds=5, seeds=[42],
                              cv_auc=0.75180, origin='train.py --models cat (CPU)'),
    'xgb':               dict(model='xgb', params='xgb', features='unified', folds=5, seeds=[42],
                              cv_auc=0.74283, origin='train.py --models xgb'),
    'lgb-3seed':         dict(model='lgb', params='lgb_3seed', features='inter', folds=5, seeds=[42, 100, 2026],
                              cv_auc=0.75456, public_auc=0.76836, origin='seed_blend_experiment.py'),
    'lgb-optuna-3seed':  dict(model='lgb', params='lgb_optuna', features='inter', folds=5, seeds=[42, 100, 2026],
                              cv_auc=0.75497, origin='tune_optuna_lgb.py (final 3-seed model)'),
    'lgb-macro-3seed':   dict(model='lgb', params='lgb_optuna', features='full', folds=5, seeds=[42, 100, 2026],
                              cv_auc=0.75506, origin='train_remote_dart_calendar.py (GBDT part)'),
    'lgb-optuna-10x5':   dict(model='lgb', params='lgb_optuna', features='full', folds=10,
                              seeds=[42, 100, 777, 2024, 2026], cv_auc=0.75558, origin='train_10fold_5seed_sota.py'),
    'dart':              dict(model='lgb', params='dart', features='full', folds=5, seeds=[42], fold_seed=42,
                              cv_auc=0.74898, origin='train_remote_dart_calendar.py (DART part)'),
    'lgb-post-eda-10x3': dict(model='lgb', params='lgb_post_eda', features='post_eda', folds=10,
                              seeds=[42, 2024, 777], fold_seed=42, use_cats=False,
                              origin='train_post_eda_sota_ensemble.py (LightGBM part)'),
    'cat-post-eda':      dict(model='cat', params='cat_post_eda', features='post_eda', folds=10, seeds=[42],
                              fold_seed=42, use_cats=False, origin='train_post_eda_sota_ensemble.py (CatBoost part)'),
    # --- Experiments from the EDA follow-up (compare against lgb-macro-3seed: same folds/seeds) ---
    'lgb-macro-3seed-traj': dict(model='lgb', params='lgb_optuna', features='full_traj', folds=5,
                                 seeds=[42, 100, 2026], origin='EDA follow-up: + repay-drop / APR flags'),
    'lgb-macro-3seed-all':  dict(model='lgb', params='lgb_optuna', features='full_all', folds=5,
                                 seeds=[42, 100, 2026], origin='EDA follow-up: + trajectory + post-EDA groups'),
    'lgb-harsh-3seed':      dict(model='lgb', params='lgb_harsh', features='full_traj', folds=5,
                                 seeds=[42, 100, 2026], origin="Harsh's LightGBM shape on our features"),
    'xgb-tuned-3seed':      dict(model='xgb', params='xgb_tuned', features='full_traj', folds=5,
                                 seeds=[42, 100, 2026], origin="Harsh's XGBoost settings"),
    'cat-full-5x3':         dict(model='cat', params='cat', features='full_traj', folds=5,
                                 seeds=[42, 100, 2026], origin='CatBoost on the full feature set'),
    'nn':                dict(model='nn', params='nn', features='nn', folds=5, seeds=[42],
                              cv_auc=0.73957, origin='train_local_pytorch_gpu.py (needs CUDA)'),
}

# Multi-model pipelines: train every component recipe, then rank-blend them on OOF.
COMBOS = {
    'baseline-ensemble': ['lgb-base', 'cat', 'xgb'],              # old train.py default (0.75474)
    'gbdt-dart':         ['lgb-macro-3seed', 'dart'],             # 0.75502
    'post-eda-blend':    ['lgb-post-eda-10x3', 'cat-post-eda'],   # 0.75559
    'quad':              ['lgb-macro-3seed', 'dart', 'cat', 'nn'],  # 0.75525 (nn needs CUDA)
}
