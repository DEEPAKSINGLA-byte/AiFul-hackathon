"""
Tabular ResNet with entity embeddings (PyTorch, CUDA).

Categoricals -> label-encoded entity embeddings; continuous features -> median fill + Gaussian quantile
transform. Each fold keeps the epoch with the best validation AUC. Requires torch with CUDA.
"""

import time
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder, QuantileTransformer

from .config import CAT_COLS
from .models import CVResult, make_folds


def _encode(X, Xt):
    cats = [c for c in CAT_COLS if c in X.columns]
    conts = [c for c in X.columns if c not in cats and np.issubdtype(X[c].dtype, np.number)]

    X_cat = np.zeros((len(X), len(cats)), dtype=np.int64)
    Xt_cat = np.zeros((len(Xt), len(cats)), dtype=np.int64)
    cat_dims, emb_dims = [], []
    for i, col in enumerate(cats):
        s_tr, s_te = X[col].fillna(-1).astype(str), Xt[col].fillna(-1).astype(str)
        le = LabelEncoder().fit(sorted(set(s_tr) | set(s_te)))
        X_cat[:, i], Xt_cat[:, i] = le.transform(s_tr), le.transform(s_te)
        n = len(le.classes_)
        cat_dims.append(n)
        emb_dims.append(min(32, max(4, (n + 1) // 2)))

    med = X[conts].median()
    X_cont = np.nan_to_num(X[conts].fillna(med).to_numpy(np.float32), nan=0.0, posinf=3.0, neginf=-3.0)
    Xt_cont = np.nan_to_num(Xt[conts].fillna(med).to_numpy(np.float32), nan=0.0, posinf=3.0, neginf=-3.0)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', random_state=42)
    X_cont = qt.fit_transform(X_cont).astype(np.float32)
    Xt_cont = qt.transform(Xt_cont).astype(np.float32)
    return X_cat, Xt_cat, X_cont, Xt_cont, cat_dims, emb_dims


def _build_model(cat_dims, emb_dims, num_cont, hidden_dim, num_blocks, dropout):
    import torch
    import torch.nn as nn

    class TabularResNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.embeddings = nn.ModuleList([nn.Embedding(c, e) for c, e in zip(cat_dims, emb_dims)])
            self.cont_bn = nn.BatchNorm1d(num_cont)
            self.input_layer = nn.Sequential(nn.Linear(sum(emb_dims) + num_cont, hidden_dim),
                                             nn.LayerNorm(hidden_dim), nn.GELU())
            self.blocks = nn.ModuleList([nn.Sequential(
                nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim), nn.Dropout(dropout * 0.75)) for _ in range(num_blocks)])
            self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 64), nn.GELU(),
                                      nn.Dropout(0.15), nn.Linear(64, 1))

        def forward(self, x_cat, x_cont):
            parts = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)] + [self.cont_bn(x_cont)]
            h = self.input_layer(torch.cat(parts, dim=1))
            for block in self.blocks:
                h = h + block(h)
            return self.head(h).squeeze(-1)

    return TabularResNet()


def run_nn_cv(params: dict, X, y, Xt, n_splits: int = 5, seeds=(42,), use_gpu: bool = True,
              verbose: bool = True) -> CVResult:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    assert torch.cuda.is_available(), "The NN recipe needs a CUDA GPU (run it on the RTX 4060 laptop)."
    device = torch.device('cuda:0')
    p = dict(params)
    t0 = time.time()

    X_cat, Xt_cat, X_cont, Xt_cont, cat_dims, emb_dims = _encode(X, Xt)
    te_loader = DataLoader(TensorDataset(torch.tensor(Xt_cat), torch.tensor(Xt_cont)),
                           batch_size=p['batch_size'] * 2, shuffle=False)

    def predict(model, loader):
        model.eval()
        out = []
        with torch.no_grad():
            for batch in loader:
                out.append(torch.sigmoid(model(batch[0].to(device), batch[1].to(device))).cpu().numpy())
        return np.concatenate(out)

    oof_total = np.zeros(len(y), dtype=np.float32)
    test_total = np.zeros(len(Xt), dtype=np.float32)
    seed_aucs = {}
    for seed in seeds:
        torch.manual_seed(seed)
        oof_s = np.zeros(len(y), dtype=np.float32)
        test_s = np.zeros(len(Xt), dtype=np.float32)
        for fold, (trn, val) in enumerate(make_folds(y, n_splits, seed)):
            t_fold = time.time()
            trn_loader = DataLoader(TensorDataset(torch.tensor(X_cat[trn]), torch.tensor(X_cont[trn]),
                                                  torch.tensor(y[trn], dtype=torch.float32)),
                                    batch_size=p['batch_size'], shuffle=True, pin_memory=True)
            val_loader = DataLoader(TensorDataset(torch.tensor(X_cat[val]), torch.tensor(X_cont[val])),
                                    batch_size=p['batch_size'] * 2, shuffle=False)
            model = _build_model(cat_dims, emb_dims, X_cont.shape[1], p['hidden_dim'], p['num_blocks'],
                                 p['dropout']).to(device)
            criterion = nn.BCEWithLogitsLoss()
            opt = torch.optim.AdamW(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=p['epochs'], eta_min=1e-5)

            best_auc, best_state, best_val = 0.0, None, None
            for _ in range(p['epochs']):
                model.train()
                for b_cat, b_cont, b_y in trn_loader:
                    opt.zero_grad()
                    loss = criterion(model(b_cat.to(device), b_cont.to(device)), b_y.to(device))
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    opt.step()
                sched.step()
                val_pred = predict(model, val_loader)
                auc = roc_auc_score(y[val], val_pred)
                if auc > best_auc:
                    best_auc, best_val = auc, val_pred
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            oof_s[val] = best_val
            model.load_state_dict(best_state)
            test_s += predict(model, te_loader) / n_splits
            if verbose:
                print(f"    fold {fold + 1}/{n_splits} best AUC {best_auc:.5f} ({time.time() - t_fold:.1f}s)")

        seed_aucs[seed] = roc_auc_score(y, oof_s)
        oof_total += oof_s / len(seeds)
        test_total += test_s / len(seeds)

    res = CVResult(oof_total, test_total, roc_auc_score(y, oof_total), average_precision_score(y, oof_total),
                   seed_aucs, time.time() - t0)
    if verbose:
        print(f"★ NN OOF ROC-AUC {res.auc:.5f} | PR-AUC {res.pr_auc:.5f} ({res.runtime_sec:.1f}s)")
    return res
