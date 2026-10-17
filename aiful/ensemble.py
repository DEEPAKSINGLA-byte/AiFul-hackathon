"""
Blending and calibration.

  rank_normalize      -> rank percentiles in (0, 1]; removes calibration differences between model families
  optimize_weights    -> rank-blend weights maximising OOF ROC-AUC (exhaustive simplex grid for <=3 models,
                         greedy Caruana ensemble selection with replacement for more)
  platt_calibrate     -> monotone 2-parameter Platt map fitted on OOF scores; ROC-AUC is unchanged
"""

import itertools
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def rank_normalize(v: np.ndarray) -> np.ndarray:
    return rankdata(v) / len(v)


def _grid_weights(oof_rk: list, y: np.ndarray, step: float):
    best, best_w = -1.0, None
    for w in itertools.product(np.arange(0, 1.0001, step), repeat=len(oof_rk)):
        if abs(sum(w) - 1.0) > 1e-9:
            continue
        score = roc_auc_score(y, sum(wi * r for wi, r in zip(w, oof_rk)))
        if score > best:
            best, best_w = score, w
    return np.array(best_w)


def _caruana_weights(oof_rk: list, y: np.ndarray, n_iter: int = 100):
    """Greedy forward ensemble selection with replacement (Caruana et al. 2004)."""
    counts = np.zeros(len(oof_rk))
    current = np.zeros(len(y))
    for it in range(n_iter):
        scores = [roc_auc_score(y, (current * it + r) / (it + 1)) for r in oof_rk]
        j = int(np.argmax(scores))
        counts[j] += 1
        current = (current * it + oof_rk[j]) / (it + 1)
    return counts / counts.sum()


def optimize_weights(oof_dict: dict, y: np.ndarray) -> dict:
    names = list(oof_dict)
    oof_rk = [rank_normalize(oof_dict[n]) for n in names]
    if len(names) == 1:
        w = np.ones(1)
    elif len(names) <= 3:
        w = _grid_weights(oof_rk, y, step=0.01 if len(names) == 2 else 0.05)
    else:
        w = _caruana_weights(oof_rk, y)
    return dict(zip(names, np.round(w, 4)))


def rank_blend(pred_dict: dict, weights: dict) -> np.ndarray:
    total = sum(weights.values())
    return sum(weights[n] * rank_normalize(pred_dict[n]) for n in weights) / total


def _logit_features(v):
    v = np.clip(v, 1e-6, 1.0 - 1e-6)
    return np.column_stack([np.log(v), np.log(1.0 - v)])


def platt_calibrate(oof_score: np.ndarray, test_score: np.ndarray, y: np.ndarray):
    """
    Maps blend scores to probabilities with a monotone 2-parameter logistic fit on the OOF scores.
    Because the map is monotone, ROC-AUC is identical before and after; only the probability scale changes.
    """
    platt = LogisticRegression(C=1e6).fit(_logit_features(oof_score), y)
    assert platt.coef_[0][0] > 0 > platt.coef_[0][1], "Platt map must be monotone increasing"
    return (platt.predict_proba(_logit_features(oof_score))[:, 1],
            platt.predict_proba(_logit_features(test_score))[:, 1])
