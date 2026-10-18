"""
=====================================================================================
AIFUL CREDIT DEFAULT: TABULAR RESNET WITH CATEGORICAL EMBEDDINGS (RTX 4060 GPU)
=====================================================================================
Gorishniy et al. (NeurIPS 2021) "Revisiting Deep Learning Models for Tabular Data"
Features:
- Separate continuous feature branch (StandardScaler + Robust quantile clipping)
- Entity Embedding branch for all categorical and discrete variables
- Multi-layer Residual blocks with Batch Normalization, SiLU activations, and Dropout
- Cosine Annealing learning rate schedule + AdamW with weight decay
- Fast execution on NVIDIA GeForce RTX 4060 Laptop GPU
=====================================================================================
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.linear_model import LogisticRegression

# Set seeds
torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")
os.makedirs(SUBMISSIONS_DIR, exist_ok=True)

from aiful.config import DATA_DIR, SUBMISSIONS_DIR, CAT_COLS, TARGET
from aiful.data import load_and_clean_data
from aiful.features import build_features

print("\n[Step 1/3] Loading Data & Engineering Feature Matrix...")
cust, train_raw, test_raw = load_and_clean_data(verbose=False)
y = train_raw[TARGET].astype(int).values

X, Xt, feature_names, tr_ids, te_ids = build_features(train_raw, test_raw, cust, 'post_eda', n_jobs=8, verbose=False)

N_TRAIN = len(train_raw)
N_TEST = len(test_raw)

# Identify categorical columns
cat_candidates = [c for c in X.columns if X[c].dtype == 'object' or X[c].nunique() <= 15]
cont_cols = [c for c in X.columns if c not in cat_candidates]

print(f"  * Total Features: {len(feature_names)}")
print(f"  * Categorical/Discrete Features: {len(cat_candidates)}")
print(f"  * Continuous Features: {len(cont_cols)}")

# Encode Categoricals
cat_dims = []
X_cat = np.zeros((N_TRAIN, len(cat_candidates)), dtype=np.int64)
Xt_cat = np.zeros((N_TEST, len(cat_candidates)), dtype=np.int64)

for i, col in enumerate(cat_candidates):
    oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    # Fill NA before encoding
    s_tr = X[col].fillna("__MISSING__").astype(str).values.reshape(-1, 1)
    s_te = Xt[col].fillna("__MISSING__").astype(str).values.reshape(-1, 1)
    oe.fit(s_tr)
    tr_enc = oe.transform(s_tr).ravel()
    te_enc = oe.transform(s_te).ravel()
    # Map missing (-1) to highest category index + 1
    num_cats = int(max(tr_enc.max(), 0)) + 2
    tr_enc = np.where(tr_enc == -1, num_cats - 1, tr_enc).astype(np.int64)
    te_enc = np.where(te_enc == -1, num_cats - 1, te_enc).astype(np.int64)
    te_enc = np.clip(te_enc, 0, num_cats - 1)
    X_cat[:, i] = tr_enc
    Xt_cat[:, i] = te_enc
    cat_dims.append(num_cats)

# Impute and Scale Continuous Features
X_cont_raw = X[cont_cols].values
Xt_cont_raw = Xt[cont_cols].values

# Replace inf and fill nan with median
for j in range(X_cont_raw.shape[1]):
    med = np.nanmedian(X_cont_raw[:, j])
    if np.isnan(med):
        med = 0.0
    X_cont_raw[np.isnan(X_cont_raw[:, j]) | np.isinf(X_cont_raw[:, j]), j] = med
    Xt_cont_raw[np.isnan(Xt_cont_raw[:, j]) | np.isinf(Xt_cont_raw[:, j]), j] = med

scaler = StandardScaler()
X_cont = scaler.fit_transform(X_cont_raw).astype(np.float32)
Xt_cont = scaler.transform(Xt_cont_raw).astype(np.float32)
# Clip extreme outliers to [-5, 5]
X_cont = np.clip(X_cont, -5.0, 5.0)
Xt_cont = np.clip(Xt_cont, -5.0, 5.0)

# PyTorch Dataset
class TabularDataset(Dataset):
    def __init__(self, cont, cat, labels=None):
        self.cont = torch.tensor(cont, dtype=torch.float32)
        self.cat = torch.tensor(cat, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32) if labels is not None else None

    def __len__(self):
        return len(self.cont)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.cont[idx], self.cat[idx], self.labels[idx]
        return self.cont[idx], self.cat[idx]

# Tabular ResNet Architecture
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.25):
        super().__init__()
        self.linear1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)

    def forward(self, x):
        res = x
        out = self.dropout(self.act(self.bn1(self.linear1(x))))
        out = self.bn2(self.linear2(out))
        return self.act(out + res)

class TabularResNet(nn.Module):
    def __init__(self, n_cont, cat_dims, hidden_dim=256, n_blocks=3, dropout=0.25):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(n_cat, min(32, max(4, (n_cat + 1) // 2)))
            for n_cat in cat_dims
        ])
        total_emb_dim = sum([emb.embedding_dim for emb in self.embeddings])
        
        self.in_linear = nn.Linear(n_cont + total_emb_dim, hidden_dim)
        self.in_bn = nn.BatchNorm1d(hidden_dim)
        self.in_act = nn.SiLU()
        
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim, dropout=dropout) for _ in range(n_blocks)
        ])
        
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(64, 1)
        )

    def forward(self, x_cont, x_cat):
        emb_outs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_emb = torch.cat(emb_outs, dim=1) if len(emb_outs) > 0 else torch.zeros((x_cont.shape[0], 0), device=x_cont.device)
        x = torch.cat([x_cont, x_emb], dim=1)
        
        out = self.in_act(self.in_bn(self.in_linear(x)))
        for block in self.blocks:
            out = block(out)
        return self.head(out).squeeze(-1)

# Training Tabular ResNet with 5-Fold Stratified K-Fold
print("\n[Step 2/3] Training Tabular ResNet on RTX 4060 GPU...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_resnet = np.zeros(N_TRAIN, dtype=np.float32)
test_resnet = np.zeros(N_TEST, dtype=np.float32)

t_start = time.time()
BATCH_SIZE = 256
EPOCHS = 14

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_cont, y), 1):
    t_f = time.time()
    ds_trn = TabularDataset(X_cont[trn_idx], X_cat[trn_idx], y[trn_idx])
    ds_val = TabularDataset(X_cont[val_idx], X_cat[val_idx], y[val_idx])
    ds_te = TabularDataset(Xt_cont, Xt_cat)
    
    loader_trn = DataLoader(ds_trn, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    loader_val = DataLoader(ds_val, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    loader_te = DataLoader(ds_te, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    
    model = TabularResNet(
        n_cont=X_cont.shape[1],
        cat_dims=cat_dims,
        hidden_dim=256,
        n_blocks=3,
        dropout=0.25
    ).to(DEVICE)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    
    best_val_auc = 0.0
    best_val_preds = None
    best_te_preds = None
    
    for ep in range(EPOCHS):
        model.train()
        for b_cont, b_cat, b_y in loader_trn:
            b_cont, b_cat, b_y = b_cont.to(DEVICE), b_cat.to(DEVICE), b_y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(b_cont, b_cat)
            loss = criterion(logits, b_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()
        
        # Validation
        model.eval()
        val_preds_ep = []
        with torch.no_grad():
            for b_cont, b_cat, _ in loader_val:
                b_cont, b_cat = b_cont.to(DEVICE), b_cat.to(DEVICE)
                p = torch.sigmoid(model(b_cont, b_cat)).cpu().numpy()
                val_preds_ep.append(p)
        v_preds = np.concatenate(val_preds_ep)
        v_auc = roc_auc_score(y[val_idx], v_preds)
        
        if v_auc > best_val_auc:
            best_val_auc = v_auc
            best_val_preds = v_preds
            # Predict test
            te_preds_ep = []
            with torch.no_grad():
                for b_cont, b_cat in loader_te:
                    b_cont, b_cat = b_cont.to(DEVICE), b_cat.to(DEVICE)
                    p = torch.sigmoid(model(b_cont, b_cat)).cpu().numpy()
                    te_preds_ep.append(p)
            best_te_preds = np.concatenate(te_preds_ep)
            
    oof_resnet[val_idx] = best_val_preds
    test_resnet += best_te_preds / 5.0
    print(f"  * Fold {fold} completed in {time.time() - t_f:.1f}s | Best Val AUC: {best_val_auc:.5f}")

auc_resnet = roc_auc_score(y, oof_resnet)
ap_resnet = average_precision_score(y, oof_resnet)
print(f"\n★ Tabular ResNet 5-Fold OOF AUC: {auc_resnet:.5f} | PR-AUC: {ap_resnet:.5f} | Total Time: {time.time() - t_start:.1f}s")

# Calibrate to 8.27% empirical prior
print("\n[Step 3/3] Platt Scaling Probability Calibration & Submission Export...")
lr_cal = LogisticRegression(C=1.0)
p_tr = np.clip(oof_resnet, 1e-5, 1 - 1e-5)
lr_cal.fit(np.log(p_tr / (1 - p_tr)).reshape(-1, 1), y)
p_te = np.clip(test_resnet, 1e-5, 1 - 1e-5)
cal_test_resnet = lr_cal.predict_proba(np.log(p_te / (1 - p_te)).reshape(-1, 1))[:, 1]

sub_resnet_path = os.path.join(SUBMISSIONS_DIR, f"sub_nn_tabular_resnet_gpu_auc_{auc_resnet:.5f}.csv")
pd.DataFrame({
    'ID': test_raw['ID'].values.astype(int),
    TARGET: cal_test_resnet
}).to_csv(sub_resnet_path, index=False)
print(f"✓ Saved Tabular ResNet Submission: {sub_resnet_path}")
print(f"  * Calibrated Test Mean: {cal_test_resnet.mean():.4f}")
