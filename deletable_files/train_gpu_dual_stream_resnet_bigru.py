"""
=====================================================================================
AIFUL CREDIT DEFAULT: DUAL-STREAM TEMPORAL BI-GRU + TABULAR RESNET (RTX 4060 GPU)
=====================================================================================
Unified Deep Learning Architecture:
- Stream 1: Temporal 1D-CNN + Bi-GRU on (N, 6, 5) De-cumulated Monthly Sequences
- Stream 2: Tabular ResNet with Categorical Entity Embeddings & Skip Connections on 199 Features
- Fusion Head: Cross-representation interaction layer predicting 24-month default probability
- Optimized for NVIDIA GeForce RTX 4060 Laptop GPU with Cosine Annealing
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

torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

assert torch.cuda.is_available(), "CUDA required for RTX 4060 GPU execution!"
DEVICE = torch.device('cuda:0')
torch.backends.cudnn.benchmark = True

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUBMISSIONS_DIR = os.path.join(BASE_DIR, "submissions")
os.makedirs(SUBMISSIONS_DIR, exist_ok=True)

from aiful.config import DATA_DIR, CAT_COLS, TARGET
from aiful.data import load_and_clean_data
from aiful.features import build_features, monthly_increments, window_cols, BAL_COLS

print("=" * 85)
print("AIFUL CREDIT DEFAULT: DUAL-STREAM BI-GRU + RESNET (RTX 4060 GPU)")
print(f"Device: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB VRAM)")
print("=" * 85)

t_start = time.time()

# 1. Load Data & Engineer Features
print("\n[Step 1/3] Loading Data & Constructing Dual-Stream Feature Matrices...")
cust, train_raw, test_raw = load_and_clean_data(verbose=False)
y = train_raw[TARGET].astype(int).values
N_TRAIN = len(train_raw)
N_TEST = len(test_raw)

# Build unified 199-feature matrix
X, Xt, feature_names, tr_ids, te_ids = build_features(train_raw, test_raw, cust, 'post_eda', n_jobs=8, verbose=False)

# Construct (N, 6, 5) Sequence Tensors
def extract_sequences(df):
    ba_inc = monthly_increments(df, window_cols('Additional Borrowing', 'Amount'))
    bc_inc = monthly_increments(df, window_cols('Additional Borrowing', 'Count'))
    ra_inc = monthly_increments(df, window_cols('Repayment', 'Amount'))
    rc_inc = monthly_increments(df, window_cols('Repayment', 'Count'))
    bal_seq = df[BAL_COLS[::-1][1:]].to_numpy(float)
    
    # Scale sequences by log1p
    ba_scaled = np.log1p(np.maximum(ba_inc, 0.0))
    ra_scaled = np.log1p(np.maximum(ra_inc, 0.0))
    bal_scaled = np.log1p(np.maximum(bal_seq, 0.0))
    
    seq = np.stack([ba_scaled, bc_inc, ra_scaled, rc_inc, bal_scaled], axis=-1).astype(np.float32)
    return seq

seq_train = extract_sequences(train_raw)
seq_test = extract_sequences(test_raw)

# Identify Categorical vs Continuous Columns for Tabular Stream
cat_candidates = [c for c in X.columns if X[c].dtype == 'object' or X[c].nunique() <= 15]
cont_cols = [c for c in X.columns if c not in cat_candidates]

cat_dims = []
X_cat = np.zeros((N_TRAIN, len(cat_candidates)), dtype=np.int64)
Xt_cat = np.zeros((N_TEST, len(cat_candidates)), dtype=np.int64)

for i, col in enumerate(cat_candidates):
    oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    s_tr = X[col].fillna("__MISSING__").astype(str).values.reshape(-1, 1)
    s_te = Xt[col].fillna("__MISSING__").astype(str).values.reshape(-1, 1)
    oe.fit(s_tr)
    tr_enc = oe.transform(s_tr).ravel()
    te_enc = oe.transform(s_te).ravel()
    num_cats = int(max(tr_enc.max(), 0)) + 2
    tr_enc = np.where(tr_enc == -1, num_cats - 1, tr_enc).astype(np.int64)
    te_enc = np.where(te_enc == -1, num_cats - 1, te_enc).astype(np.int64)
    te_enc = np.clip(te_enc, 0, num_cats - 1)
    X_cat[:, i] = tr_enc
    Xt_cat[:, i] = te_enc
    cat_dims.append(num_cats)

# Scale Continuous Columns
X_cont_raw = X[cont_cols].values
Xt_cont_raw = Xt[cont_cols].values

for j in range(X_cont_raw.shape[1]):
    med = np.nanmedian(X_cont_raw[:, j])
    if np.isnan(med):
        med = 0.0
    X_cont_raw[np.isnan(X_cont_raw[:, j]) | np.isinf(X_cont_raw[:, j]), j] = med
    Xt_cont_raw[np.isnan(Xt_cont_raw[:, j]) | np.isinf(Xt_cont_raw[:, j]), j] = med

scaler = StandardScaler()
X_cont = np.clip(scaler.fit_transform(X_cont_raw).astype(np.float32), -5.0, 5.0)
Xt_cont = np.clip(scaler.transform(Xt_cont_raw).astype(np.float32), -5.0, 5.0)

print(f"  ✓ Temporal Stream: ({seq_train.shape[1]} steps x {seq_train.shape[2]} channels)")
print(f"  ✓ Tabular Stream:  {X_cont.shape[1]} continuous + {len(cat_candidates)} categorical features")

# Dataset
class DualStreamDataset(Dataset):
    def __init__(self, seq, cont, cat, labels=None):
        self.seq = torch.tensor(seq, dtype=torch.float32)
        self.cont = torch.tensor(cont, dtype=torch.float32)
        self.cat = torch.tensor(cat, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32) if labels is not None else None

    def __len__(self):
        return len(self.seq)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.seq[idx], self.cont[idx], self.cat[idx], self.labels[idx]
        return self.seq[idx], self.cont[idx], self.cat[idx]

# Architecture
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.Dropout(dropout)
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.net(x))

class DualStreamNetwork(nn.Module):
    def __init__(self, n_cont, cat_dims, seq_channels=5, hidden_dim=128, gru_dim=32, dropout=0.25):
        super().__init__()
        # Stream 1: Temporal 1D-CNN + Bi-GRU
        self.conv1 = nn.Conv1d(seq_channels, 32, kernel_size=2, padding=1)
        self.gru = nn.GRU(32, gru_dim, num_layers=1, bidirectional=True, batch_first=True)
        self.gru_fc = nn.Linear(gru_dim * 2, 64)
        
        # Stream 2: Tabular ResNet with Embeddings
        self.embeddings = nn.ModuleList([
            nn.Embedding(n_cat, min(32, max(4, (n_cat + 1) // 2)))
            for n_cat in cat_dims
        ])
        total_emb_dim = sum([emb.embedding_dim for emb in self.embeddings])
        
        self.tab_in = nn.Sequential(
            nn.Linear(n_cont + total_emb_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU()
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout=dropout)
        
        # Stream Fusion Head
        self.fusion = nn.Sequential(
            nn.Linear(64 + hidden_dim, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(dropout * 0.8),
            nn.Linear(64, 1)
        )

    def forward(self, x_seq, x_cont, x_cat):
        # Stream 1 forward
        # x_seq: (B, 6, 5) -> transpose to (B, 5, 6)
        c = F.silu(self.conv1(x_seq.transpose(1, 2)))[:, :, :6].transpose(1, 2)
        out_gru, _ = self.gru(c)
        # Global max pool over sequence length
        gru_repr = F.silu(self.gru_fc(torch.max(out_gru, dim=1)[0]))
        
        # Stream 2 forward
        emb_outs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_emb = torch.cat(emb_outs, dim=1) if len(emb_outs) > 0 else torch.zeros((x_cont.shape[0], 0), device=x_cont.device)
        tab_x = torch.cat([x_cont, x_emb], dim=1)
        tab_repr = self.res2(self.res1(self.tab_in(tab_x)))
        
        # Fuse
        fused = torch.cat([gru_repr, tab_repr], dim=1)
        return self.fusion(fused).squeeze(-1)

# Training Loop
print("\n[Step 2/3] Training Dual-Stream Network across 5 Stratified Folds on RTX 4060 GPU...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(N_TRAIN, dtype=np.float32)
test_preds = np.zeros(N_TEST, dtype=np.float32)

BATCH_SIZE = 256
EPOCHS = 12

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_cont, y), 1):
    t_f = time.time()
    ds_trn = DualStreamDataset(seq_train[trn_idx], X_cont[trn_idx], X_cat[trn_idx], y[trn_idx])
    ds_val = DualStreamDataset(seq_train[val_idx], X_cont[val_idx], X_cat[val_idx], y[val_idx])
    ds_te = DualStreamDataset(seq_test, Xt_cont, Xt_cat)
    
    loader_trn = DataLoader(ds_trn, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    loader_val = DataLoader(ds_val, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    loader_te = DataLoader(ds_te, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
    
    model = DualStreamNetwork(
        n_cont=X_cont.shape[1],
        cat_dims=cat_dims,
        seq_channels=5,
        hidden_dim=128,
        gru_dim=32,
        dropout=0.25
    ).to(DEVICE)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    
    best_val_auc = 0.0
    best_val_preds = None
    best_te_preds = None
    
    for ep in range(EPOCHS):
        model.train()
        for b_seq, b_cont, b_cat, b_y in loader_trn:
            b_seq, b_cont, b_cat, b_y = b_seq.to(DEVICE), b_cont.to(DEVICE), b_cat.to(DEVICE), b_y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(b_seq, b_cont, b_cat)
            loss = criterion(logits, b_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()
        
        # Validation
        model.eval()
        val_ep = []
        with torch.no_grad():
            for b_seq, b_cont, b_cat, _ in loader_val:
                b_seq, b_cont, b_cat = b_seq.to(DEVICE), b_cont.to(DEVICE), b_cat.to(DEVICE)
                p = torch.sigmoid(model(b_seq, b_cont, b_cat)).cpu().numpy()
                val_ep.append(p)
        v_preds = np.concatenate(val_ep)
        v_auc = roc_auc_score(y[val_idx], v_preds)
        
        if v_auc > best_val_auc:
            best_val_auc = v_auc
            best_val_preds = v_preds
            # Test
            te_ep = []
            with torch.no_grad():
                for b_seq, b_cont, b_cat in loader_te:
                    b_seq, b_cont, b_cat = b_seq.to(DEVICE), b_cont.to(DEVICE), b_cat.to(DEVICE)
                    p = torch.sigmoid(model(b_seq, b_cont, b_cat)).cpu().numpy()
                    te_ep.append(p)
            best_te_preds = np.concatenate(te_ep)
            
    oof_preds[val_idx] = best_val_preds
    test_preds += best_te_preds / 5.0
    print(f"  * Fold {fold} completed in {time.time() - t_f:.1f}s | Best Val AUC: {best_val_auc:.5f}")

auc_dual = roc_auc_score(y, oof_preds)
ap_dual = average_precision_score(y, oof_preds)
print(f"\n★ Dual-Stream Bi-GRU + ResNet 5-Fold OOF AUC: {auc_dual:.5f} | PR-AUC: {ap_dual:.5f} | Time: {time.time() - t_start:.1f}s")

# 3. Calibration & Export
print("\n[Step 3/3] Platt Scaling Probability Calibration & Submission Export...")
lr_cal = LogisticRegression(C=1.0)
p_tr = np.clip(oof_preds, 1e-5, 1 - 1e-5)
lr_cal.fit(np.log(p_tr / (1 - p_tr)).reshape(-1, 1), y)
p_te = np.clip(test_preds, 1e-5, 1 - 1e-5)
cal_test_dual = lr_cal.predict_proba(np.log(p_te / (1 - p_te)).reshape(-1, 1))[:, 1]

sub_dual_path = os.path.join(SUBMISSIONS_DIR, f"sub_nn_dual_stream_resnet_bigru_auc_{auc_dual:.5f}.csv")
pd.DataFrame({
    'ID': test_raw['ID'].values.astype(int),
    TARGET: cal_test_dual
}).to_csv(sub_dual_path, index=False)
print(f"✓ Saved Calibrated Dual-Stream Submission: {sub_dual_path}")
print(f"  * Calibrated Mean: {cal_test_dual.mean():.4f}")
