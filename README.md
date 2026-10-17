# AIFUL Credit Default Prediction Hackathon

Predict the probability that an AIFUL revolving-credit account opened in 2018 defaults by **month 24**, using
application data (`customers.csv`) and the month-12 account snapshot (`train.csv` / `test.csv`).
Metric: **ROC-AUC**. Base rate 8.27% (7,771 defaulters / 93,987 training rows; 31,330 test rows).

| Best results so far | OOF ROC-AUC | Public LB |
| :--- | :---: | :---: |
| 10-fold × 5-seed Optuna LightGBM (`lgb-optuna-10x5`) | 0.75558 | – |
| Post-EDA LightGBM + CatBoost blend (`post-eda-blend`) | 0.75559 | – |
| 3-seed LightGBM (`lgb-3seed`) | 0.75456 | **0.76836** (team best) |
| Harsh's 9-model ensemble selection (`harsh/` branch) | 0.75640 | pending |

---

## Repository layout

```
aiful-hackathon-code/
├── run.py                  # single CLI: train / blend / blend-files / runs / tune / experiment
├── aiful/                  # core package
│   ├── config.py           #   paths, column constants, model presets, training RECIPES and COMBOS
│   ├── data.py             #   load + validate the CSVs (drops blank rows, ID/survivorship checks)
│   ├── features.py         #   feature groups: unified, interactions, interactions_calendar, post_eda
│   ├── auxiliary.py        #   Stage-1 models on the 205k origination cohort (cached in runs/cache/)
│   ├── models.py           #   k-fold × multi-seed trainers: LightGBM/DART, CatBoost, XGBoost
│   ├── nn.py               #   Tabular ResNet (PyTorch, CUDA)
│   ├── ensemble.py         #   rank blending, weight optimisation, Platt calibration
│   ├── io.py               #   run storage + safe, traceable submission export
│   └── pipeline.py         #   train / blend / tune workflows
├── experiments/            # research suites that regenerate the report artifacts
│   ├── ablation.py         #   23-experiment ablation, auxiliary A/B test, fig15-17
│   ├── feature_search.py   #   stepwise addition + matrix-block saturation study
│   └── advanced_eda.py     #   advanced EDA / data forensics (fig01-13, CSV audits)
├── reports/                # all write-ups, figures and audit tables
├── notebooks/              # EDA_Modules_1_to_3.ipynb (original exploratory notebook)
├── submissions/            # Kaggle submission CSVs (never overwritten; legacy files kept as they were)
├── runs/                   # per-run OOF/test predictions + metadata (gitignored, except submission_log.csv)
├── datasets/               # competition data (gitignored)
└── harsh/                  # Harsh's branch checkout (gitignored)
```

## Setup

```bash
pip install -r requirements.txt          # optuna (tune) and torch (nn recipe) are optional
```
Put `customers.csv`, `train.csv`, `test.csv` and `sample_submission.csv` in `datasets/`
(or point `AIFUL_DATA_DIR` at them). Thread count defaults to `min(24, cores)`; override with
`--threads` or `AIFUL_N_JOBS`.

## Quick start

```bash
python run.py recipes                          # list every recipe and combo with its reference score
python run.py train lgb-3seed --smoke          # 2-fold, few-tree end-to-end check; writes nothing
python run.py train lgb-optuna-10x5            # train -> runs/<run>/ + submissions/sub_...csv
python run.py train post-eda-blend             # train each component, then blend them on OOF
python run.py blend lgb-optuna-10x5 cat-post-eda --name my-blend   # blend saved runs
python run.py runs                             # every saved run with its CV score
```

### Recipes

| Recipe | Model | Features | Folds × seeds | Reference OOF AUC | Replaces |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `lgb-base` | LightGBM | unified (164) | 5 × 1 | 0.75363 | `train.py --models lgb` |
| `cat` | CatBoost | unified | 5 × 1 | 0.75180 | `train.py --models cat` |
| `xgb` | XGBoost | unified | 5 × 1 | 0.74283 | `train.py --models xgb` |
| `lgb-3seed` | LightGBM | inter (176) | 5 × 3 | 0.75456 | `seed_blend_experiment.py` |
| `lgb-optuna-3seed` | LightGBM (Optuna params) | inter | 5 × 3 | 0.75497 | `tune_optuna_lgb.py` |
| `lgb-macro-3seed` | LightGBM (Optuna params) | full (189) | 5 × 3 | 0.75506 | `train_remote_dart_calendar.py` (GBDT) |
| `lgb-optuna-10x5` | LightGBM (Optuna params) | full | 10 × 5 | 0.75558 | `train_10fold_5seed_sota.py` |
| `dart` | LightGBM DART | full | 5 × 1 | 0.74898 | `train_remote_dart_calendar.py` (DART) |
| `lgb-post-eda-10x3` | LightGBM | post_eda (188) | 10 × 3 | – | `train_post_eda_sota_ensemble.py` |
| `cat-post-eda` | CatBoost | post_eda | 10 × 1 | – | `train_post_eda_sota_ensemble.py` |
| `nn` | Tabular ResNet (CUDA) | unified, no aux | 5 × 1 | 0.73957 | `train_local_pytorch_gpu.py` |

Combos (`python run.py train <combo>`): `baseline-ensemble` (lgb-base + cat + xgb), `gbdt-dart`,
`post-eda-blend`, `quad` (lgb-macro-3seed + dart + cat + nn). Options: `--seeds 42,100`, `--folds 10`,
`--gpu` (CatBoost/XGBoost on GPU), `--no-submit`, `--note "text"`.
All hyper-parameters live in `aiful/config.py` (`PARAMS`, `FEATURE_SETS`, `RECIPES`, `COMBOS`).

## Runs and submissions

* Every training or blend run writes `runs/<YYYYMMDD-HHMMSS>_<name>/`
  with `oof.csv` (ID, target, oof), `test.csv` (ID, pred) and `meta.json` (recipe, params, features, folds, seeds,
  per-seed scores, runtime, host, git commit).
* Submissions are written as **`submissions/sub_<YYYYMMDD-HHMM>_<name>_cv<OOF AUC>.csv`**, for example
  `sub_20261017-1530_lgb-optuna-10x5_cv0.75558.csv`. Existing files are never overwritten (a `_v2` suffix is added),
  every file is checked against `sample_submission.csv` (31,330 rows, ID order, no NaN, values in [0, 1]), and a row
  is appended to `runs/submission_log.csv` (file, name, CV AUC, PR-AUC, mean prediction, run directory, host,
  an empty `public_lb` column to fill in after submitting, and a note).
* Blends of submission files without OOF predictions (`blend-files`) cannot be scored, so they are tagged `cvNA`.
* Files already in `submissions/` from before the refactor keep their original names.

## Blending with teammates

Blending on **out-of-fold predictions** lets weights be chosen by CV instead of public-leaderboard guesses:

```bash
python run.py blend lgb-optuna-10x5 dart cat-post-eda      # weights optimised on OOF (grid for <=3, greedy for more)
python run.py blend RUN_A RUN_B --weights 0.7,0.3          # fixed weights
python run.py blend-files submissions/a.csv:0.5 harsh/submission.csv:0.5 --name team-blend   # no OOF available
```

To give a teammate our predictions, share a run directory's `oof.csv` (train order) and `test.csv` (test order);
both include the `ID` column. To use theirs, put their arrays in the same format in a run directory (with a
`meta.json`) and reference that directory in `python run.py blend`.
Rank averaging is used because ROC-AUC depends only on order and the model families output differently scaled
probabilities; the blended score is then Platt-calibrated (monotone, so AUC is unchanged).

## Remote compute node

The 28-vCPU host (`user@172.18.41.30`, project `~/aiful-hackathon`, venv `.venv`) has Optuna but no GPU/torch;
the laptop has the RTX 4060 for the `nn` recipe.

```bash
rsync -a --exclude datasets --exclude submissions --exclude runs --exclude harsh --exclude .git \
      ./ user@172.18.41.30:aiful-hackathon/
ssh user@172.18.41.30 'cd ~/aiful-hackathon && .venv/bin/python run.py train lgb-optuna-10x5'
scp -r user@172.18.41.30:aiful-hackathon/runs/<run> runs/      # bring a run back for blending
```

## Research experiments

`python run.py experiment <name>` regenerates the report artifacts in `reports/`:
`ablation` (23 feature-family experiments), `aux-ab` (auxiliary-score A/B test), `ablation-plots` (fig15–17),
`stepwise`, `matrix` (saturation study), `eda` (advanced EDA). They overwrite the CSVs/figures they own.

## Key data facts

1. **Blank rows:** some copies of `train.csv` end with 3 empty rows; the loader drops rows with a missing ID.
2. **Money columns are plain yen** despite the dictionary's ¥10,000 / ¥1,000 notes.
3. **The ID encodes the origination date:** `ID // 10000 - 21184` = day of year in 2018. Train and test are a random
   75/25 split across all days (adversarial AUC ≈ 0.50), so stratified K-fold is the right validation.
4. **A flat balance means a missed payment** (the balance is principal only); flat for 2–3 months gives 66–82% default.
5. **`Outstanding Loan Balance` is taken at the month-end after the reference date**, so it contains up to ~30 days
   of month-13 behaviour (Harsh). That is why implied-interest and flat-balance features are so strong.
6. **Noise floor:** OOF AUC varies ±0.008 between folds; feature-set differences below ~0.001 are not meaningful.

## Reports

* [`reports/REPORT.md`](reports/REPORT.md): engineering log (ablation, Optuna, blends, 10×5 ensemble)
* [`reports/Advanced_EDA_Report.md`](reports/Advanced_EDA_Report.md): data forensics and model diagnostics (corrected 2026-10-17)
* [`reports/Comprehensive_Experimentation_Report.md`](reports/Comprehensive_Experimentation_Report.md): the 23-experiment ablation
* [`reports/EDA_Insights_Report.md`](reports/EDA_Insights_Report.md): original EDA (modules 1–6)
* [`reports/insights.md`](reports/insights.md): Harsh's pipeline, public scores and the cross-pipeline comparison
* [`harsh/MODELING_INTELLIGENCE.md`](harsh/MODELING_INTELLIGENCE.md): dataset reference and organiser answers

The pre-refactor scripts (`train*.py`, `src/`, `tune_optuna_lgb.py`, …) remain available in git history
(commit `814a806`).
