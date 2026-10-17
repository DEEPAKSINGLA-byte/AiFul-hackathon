"""
Run storage and submission export.

Every training/blend run is stored under runs/<YYYYMMDD-HHMMSS>_<name>/ with
  oof.csv    -> ID, target, oof           (train order; what blending is optimised on)
  test.csv   -> ID, pred                  (test order)
  meta.json  -> recipe, params, feature set, folds, seeds, scores, runtime, host, git commit

Submissions are written to submissions/ as
  sub_<YYYYMMDD-HHMM>_<name>_cv<OOF AUC>.csv
never overwrite an existing file, are validated against sample_submission.csv, and are appended
to runs/submission_log.csv so every file can be traced back to the run that produced it.
"""

import csv
import json
import re
import socket
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, N_TEST_ROWS, ROOT, RUNS_DIR, SUBMISSION_LOG, SUBMISSIONS_DIR, TARGET


def _slug(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9.+-]+', '-', name).strip('-').lower()


def _rel(p: Path) -> str:
    """Path relative to the repo root when possible (for readable logs)."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _git_commit() -> str:
    try:
        out = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'],
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain', '--', 'aiful', 'run.py'],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return out.stdout.strip() + ('-dirty' if dirty else '')
    except Exception:
        return 'unknown'


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_run(name: str, oof: np.ndarray, test: np.ndarray, train_ids, test_ids, y, meta: dict) -> Path:
    run_dir = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{_slug(name)}"
    run_dir.mkdir(parents=True, exist_ok=False)
    pd.DataFrame({'ID': np.asarray(train_ids), TARGET: np.asarray(y), 'oof': oof}).to_csv(
        run_dir / 'oof.csv', index=False, float_format='%.9g')
    pd.DataFrame({'ID': np.asarray(test_ids), 'pred': test}).to_csv(
        run_dir / 'test.csv', index=False, float_format='%.9g')
    meta = dict(meta, name=name, created=datetime.now().isoformat(timespec='seconds'),
                host=socket.gethostname(), git_commit=_git_commit())
    (run_dir / 'meta.json').write_text(json.dumps(_to_jsonable(meta), indent=2))
    print(f"  ✓ Run saved: {_rel(run_dir)}")
    return run_dir


def find_run(ref: str) -> Path:
    """Resolves a run directory from a path, a directory name, or a recipe/run name (latest wins)."""
    p = Path(ref)
    for cand in (p, ROOT / p, RUNS_DIR / p):
        if cand.is_dir() and (cand / 'meta.json').exists():
            return cand
    matches = sorted(d for d in RUNS_DIR.glob(f'*_{_slug(ref)}') if (d / 'meta.json').exists())
    if not matches:
        raise FileNotFoundError(f"No run found for '{ref}' (looked in {_rel(RUNS_DIR)}/)")
    return matches[-1]


def load_run(ref: str):
    run_dir = find_run(ref)
    meta = json.loads((run_dir / 'meta.json').read_text())
    oof = pd.read_csv(run_dir / 'oof.csv')
    test = pd.read_csv(run_dir / 'test.csv')
    return run_dir, meta, oof, test


def list_runs() -> pd.DataFrame:
    rows = []
    for d in sorted(RUNS_DIR.glob('*/meta.json')):
        m = json.loads(d.read_text())
        rows.append(dict(run=d.parent.name, kind=m.get('kind', 'train'), features=m.get('features', ''),
                         folds=m.get('folds', ''), seeds=len(m.get('seeds', []) or []),
                         cv_auc=m.get('cv_auc'), cv_pr_auc=m.get('cv_pr_auc'), host=m.get('host', '')))
    return pd.DataFrame(rows)


def save_submission(preds: np.ndarray, test_ids, name: str, cv_auc: float = None, cv_pr_auc: float = None,
                    run_dir: Path = None, note: str = '') -> Path:
    """
    Validates and writes sub_<timestamp>_<name>_cv<auc>.csv to submissions/ (never overwrites).
    cv_auc=None (e.g. a blend of files without OOF predictions) is written as 'cvNA'.
    """
    preds = np.asarray(preds, dtype=float)
    ids = np.asarray(test_ids).astype(int)
    assert len(preds) == N_TEST_ROWS, f"Expected {N_TEST_ROWS} rows, got {len(preds)}"
    assert np.isfinite(preds).all(), "Predictions contain NaN/inf"
    assert (preds >= 0).all() and (preds <= 1).all(), "Predictions must be in [0, 1]"
    sample = DATA_DIR / 'sample_submission.csv'
    if sample.exists():
        assert (pd.read_csv(sample)['ID'].values == ids).all(), "ID order differs from sample_submission.csv"

    SUBMISSIONS_DIR.mkdir(exist_ok=True)
    cv_tag = 'NA' if cv_auc is None else f"{cv_auc:.5f}"
    stem = f"sub_{datetime.now():%Y%m%d-%H%M}_{_slug(name)}_cv{cv_tag}"
    path = SUBMISSIONS_DIR / f"{stem}.csv"
    version = 2
    while path.exists():
        path = SUBMISSIONS_DIR / f"{stem}_v{version}.csv"
        version += 1
    pd.DataFrame({'ID': ids, TARGET: preds}).to_csv(path, index=False)

    RUNS_DIR.mkdir(exist_ok=True)
    new_log = not SUBMISSION_LOG.exists()
    with open(SUBMISSION_LOG, 'a', newline='') as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(['created', 'file', 'name', 'cv_auc', 'cv_pr_auc', 'mean_pred', 'run_dir', 'host',
                        'public_lb', 'note'])
        w.writerow([datetime.now().isoformat(timespec='seconds'), path.name, name, cv_tag,
                    '' if cv_pr_auc is None else f"{cv_pr_auc:.5f}", f"{preds.mean():.4f}",
                    '' if run_dir is None else Path(run_dir).name, socket.gethostname(), '', note])

    print(f"  ✓ Submission saved: {_rel(path)} | rows {len(preds):,} | mean {preds.mean():.4f} | "
          f"range [{preds.min():.4f}, {preds.max():.4f}]")
    return path


def load_submission(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if list(df.columns) != ['ID', TARGET] or len(df) != N_TEST_ROWS or df[TARGET].isna().any():
        raise ValueError(f"{path} is not a valid submission (columns, {N_TEST_ROWS} rows, no NaN)")
    return df
