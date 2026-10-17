#!/usr/bin/env python3
"""
AIFUL credit default - single command-line entry point.

  python run.py recipes                         list training recipes and multi-model combos
  python run.py train lgb-optuna-10x5           train one recipe -> runs/<run>/ + submissions/sub_...csv
  python run.py train post-eda-blend            train every component of a combo, then rank-blend them
  python run.py train lgb-3seed --smoke         2-fold, few-tree end-to-end check (writes nothing)
  python run.py blend RUN [RUN ...]             rank-blend saved runs with weights optimised on OOF
  python run.py blend-files a.csv:0.6 b.csv:0.4 --name team-blend    blend existing submission files
  python run.py runs                            list saved runs and their CV scores
  python run.py tune --trials 35                Optuna search for LightGBM (needs optuna)
  python run.py experiment ablation             research suites (ablation, aux-ab, ablation-plots,
                                                stepwise, matrix, eda) -> reports/
"""

import argparse
import sys

from aiful.config import COMBOS, DEFAULT_N_JOBS, RECIPES

EXPERIMENTS = {
    'ablation': ('experiments.ablation', 'run_ablation'),
    'aux-ab': ('experiments.ablation', 'run_aux_ab_test'),
    'ablation-plots': ('experiments.ablation', 'make_ablation_plots'),
    'stepwise': ('experiments.feature_search', 'run_stepwise'),
    'matrix': ('experiments.feature_search', 'run_matrix'),
    'eda': ('experiments.advanced_eda', 'main'),
}


def cmd_recipes(_):
    print(f"{'recipe':<20} {'model':<6} {'features':<9} {'folds':>5}  {'seeds':<26} {'ref CV':>7}  origin")
    for name, r in RECIPES.items():
        ref = f"{r['cv_auc']:.5f}" if r.get('cv_auc') else '   -   '
        print(f"{name:<20} {r['model']:<6} {r['features']:<9} {r['folds']:>5}  {str(r['seeds']):<26} {ref:>7}  "
              f"{r['origin']}")
    print("\ncombos (train components, then blend):")
    for name, parts in COMBOS.items():
        print(f"  {name:<18} = {' + '.join(parts)}")


def cmd_train(args):
    from aiful import pipeline
    seeds = [int(s) for s in args.seeds.split(',')] if args.seeds else None
    for target in args.recipe:
        if target in COMBOS:
            pipeline.train_combo(target, n_jobs=args.threads, use_gpu=args.gpu, smoke=args.smoke)
        elif target in RECIPES:
            pipeline.train_recipe(target, n_jobs=args.threads, seeds=seeds, folds=args.folds, use_gpu=args.gpu,
                                  submit=not args.no_submit, smoke=args.smoke, note=args.note)
        else:
            sys.exit(f"Unknown recipe/combo '{target}'. Run 'python run.py recipes'.")


def cmd_blend(args):
    from aiful import pipeline
    weights = [float(w) for w in args.weights.split(',')] if args.weights else None
    pipeline.blend_runs(args.runs, name=args.name, weights=weights, submit=not args.no_submit, note=args.note)


def cmd_blend_files(args):
    from aiful import pipeline
    pairs = [(p.rsplit(':', 1)[0], p.rsplit(':', 1)[1] if ':' in p else 1.0) for p in args.files]
    pipeline.blend_files(pairs, name=args.name, method=args.method, note=args.note)


def cmd_runs(_):
    from aiful.io import list_runs
    import pandas as pd
    df = list_runs()
    if df.empty:
        print("No runs yet (runs/ is empty).")
        return
    with pd.option_context('display.width', 200, 'display.max_rows', 500, 'display.max_colwidth', 60):
        print(df.to_string(index=False))


def cmd_tune(args):
    from aiful import pipeline
    pipeline.tune_lgb(n_trials=args.trials, n_jobs=args.threads, final=args.final)


def cmd_experiment(args):
    import importlib
    module, func = EXPERIMENTS[args.name]
    getattr(importlib.import_module(module), func)()


def main():
    sys.stdout.reconfigure(line_buffering=True)   # live progress when output is redirected to a log file
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    sub.add_parser('recipes', help='list recipes and combos').set_defaults(fn=cmd_recipes)

    p = sub.add_parser('train', help='train one or more recipes/combos')
    p.add_argument('recipe', nargs='+')
    p.add_argument('--threads', type=int, default=DEFAULT_N_JOBS)
    p.add_argument('--seeds', help='override seeds, e.g. 42,100')
    p.add_argument('--folds', type=int, help='override number of folds')
    p.add_argument('--gpu', action='store_true', help='CatBoost/XGBoost on GPU')
    p.add_argument('--no-submit', action='store_true', help='save the run but no submission file')
    p.add_argument('--smoke', action='store_true', help='quick 2-fold, few-tree pipeline check; saves nothing')
    p.add_argument('--note', default='', help='free text stored in run metadata and the submission log')
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser('blend', help='rank-blend saved runs (weights optimised on OOF)')
    p.add_argument('runs', nargs='+', help='run directories or recipe names (latest run of that name)')
    p.add_argument('--weights', help='fixed weights, comma separated, same order as runs')
    p.add_argument('--name', help='name used for the run and submission file')
    p.add_argument('--no-submit', action='store_true')
    p.add_argument('--note', default='')
    p.set_defaults(fn=cmd_blend)

    p = sub.add_parser('blend-files', help='blend existing submission CSVs (no CV score available)')
    p.add_argument('files', nargs='+', help='path[:weight] ...')
    p.add_argument('--name', required=True)
    p.add_argument('--method', choices=['rank', 'prob'], default='rank')
    p.add_argument('--note', default='')
    p.set_defaults(fn=cmd_blend_files)

    sub.add_parser('runs', help='list saved runs').set_defaults(fn=cmd_runs)

    p = sub.add_parser('tune', help='Optuna search for LightGBM')
    p.add_argument('--trials', type=int, default=35)
    p.add_argument('--threads', type=int, default=DEFAULT_N_JOBS)
    p.add_argument('--final', action='store_true', help='train a 3-seed model with the best params afterwards')
    p.set_defaults(fn=cmd_tune)

    p = sub.add_parser('experiment', help='research suites that regenerate report artifacts')
    p.add_argument('name', choices=list(EXPERIMENTS))
    p.set_defaults(fn=cmd_experiment)

    args = ap.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
