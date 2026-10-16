#!/usr/bin/env python3
"""
AIFUL Credit Default Prediction Hackathon
High-Performance Tabular PyTorch Neural Network (Tabular ResNet / Entity Embeddings)
Hardware: Local NVIDIA GeForce RTX 4060 Laptop GPU (8GB VRAM)
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import QuantileTransformer, LabelEncoder
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

SEED = 42
N_SPLITS = 5
BATCH_SIZE = 1024
EPOCHS = 18
LR = 1.2e-3
WEIGHT_DECAY = 1e-4

# Verify CUDA
assert torch.cuda.is_available(), "CUDA is not available on this machine!"
device = torch.device('cuda:0')
gpu_name = torch.cuda.get_device_name(0)

print("=" * 80)
print(f"AIFUL CREDIT DEFAULT: TABULAR PYTORCH RESNET (LOCAL GPU ACCELERATION)")
print(f"Hardware: {gpu_name} ({torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB VRAM)")
print(f"Batch Size: {BATCH_SIZE} | Epochs: {EPOCHS} | Device: {device}")
print("=" * 80)

# 1. Load Data
from src.data import load_and_clean_data
from src.features import build_unified_features

cust, train, test = load_and_clean_data(data_dir='/home/deepak/aiful-hackathon-code/datasets')
train_ids = set(train['ID'])
test_ids = set(test['ID'])

print("\n[Step 1/5] Extracting Feature Matrix...")
t0 = time.time()
X, tr_ids = build_unified_features(train, cust)
Xt, te_ids = build_unified_features(test, cust)
y = train['24-Month Default Flag'].astype(int).values

CAT_COLS = [
    'Application Channel', 'Occupation Category', 'Industry Category', 'Employment Type Category',
    'Business Entity Type', 'Residence Type', 'Residence Ownership Status', 'Insurance Type',
    'Company Size Category', 'app_Insurance Type', 'app_Company Size Category', 'Auto-Debit Flag',
    'Income Proof Submitted'
]
valid_cats = [c for c in CAT_COLS if c in X.columns]
cont_cols = [c for c in X.columns if c not in valid_cats and np.issubdtype(X[c].dtype, np.number)]

print(f"✓ Raw Features: {len(valid_cats)} Categorical, {len(cont_cols)} Continuous ({time.time()-t0:.1f}s)")

# 2. Preprocess Categorical (Label Encoding) and Continuous (Gaussian Quantile Transformation)
print("\n[Step 2/5] Quantile Normalization & Entity Encoding...")
t0 = time.time()
cat_dims = []
emb_dims = []

X_cat = np.zeros((len(X), len(valid_cats)), dtype=np.int64)
Xt_cat = np.zeros((len(Xt), len(valid_cats)), dtype=np.int64)

for i, col in enumerate(valid_cats):
    le = LabelEncoder()
    # Fill NA and convert to str
    s_tr = X[col].fillna(-1).astype(str)
    s_te = Xt[col].fillna(-1).astype(str)
    
    unique_vals = list(set(s_tr.unique()).union(set(s_te.unique())))
    le.fit(unique_vals)
    
    X_cat[:, i] = le.transform(s_tr)
    Xt_cat[:, i] = le.transform(s_te)
    
    n_unique = len(unique_vals)
    cat_dims.append(n_unique)
    emb_dim = min(32, max(4, (n_unique + 1) // 2))
    emb_dims.append(emb_dim)

# Continuous features: Quantile Transform to Standard Normal
qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', random_state=SEED)
X_cont_clean = X[cont_cols].fillna(X[cont_cols].median()).to_numpy(dtype=np.float32)
Xt_cont_clean = Xt[cont_cols].fillna(X[cont_cols].median()).to_numpy(dtype=np.float32)

# Replace remaining NaNs/Infs
X_cont_clean = np.nan_to_num(X_cont_clean, nan=0.0, posinf=3.0, neginf=-3.0)
Xt_cont_clean = np.nan_to_num(Xt_cont_clean, nan=0.0, posinf=3.0, neginf=-3.0)

X_cont_norm = qt.fit_transform(X_cont_clean).astype(np.float32)
Xt_cont_norm = qt.transform(Xt_cont_clean).astype(np.float32)

print(f"✓ Preprocessing Complete in {time.time()-t0:.1f}s | Cat Embeddings: {sum(emb_dims)} Total Dim")

# 3. PyTorch Dataset
class TabularDataset(Dataset):
    def __init__(self, x_cat, x_cont, y=None):
        self.x_cat = torch.tensor(x_cat, dtype=torch.long)
        self.x_cont = torch.tensor(x_cont, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self):
        return len(self.x_cont)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.x_cat[idx], self.x_cont[idx], self.y[idx]
        return self.x_cat[idx], self.x_cont[idx]

# 4. Tabular ResNet Architecture with Entity Embeddings
class TabularResNet(nn.Module):
    def __init__(self, cat_dims, emb_dims, num_cont, hidden_dim=256, num_blocks=3, dropout=0.20):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_embeddings=c, embedding_dim=e) for c, e in zip(cat_dims, emb_dims)
        ])
        total_emb_dim = sum(emb_dims)
        self.cont_bn = nn.BatchNorm1d(num_cont)
        
        input_dim = total_emb_dim + num_cont
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        # Residual Blocks
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Dropout(dropout * 0.75)
            ) for _ in range(num_blocks)
        ])
        
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1)
        )

    def forward(self, x_cat, x_cont):
        emb_outs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_emb = torch.cat(emb_outs, dim=1) if len(emb_outs) > 0 else None
        
        x_cont_norm = self.cont_bn(x_cont)
        x_in = torch.cat([x_emb, x_cont_norm], dim=1) if x_emb is not None else x_cont_norm
        
        h = self.input_layer(x_in)
        for block in self.blocks:
            h = h + block(h)  # Residual connection
            
        out = self.head(h).squeeze(-1)
        return out

# 5. Stratified 5-Fold Training on RTX 4060
print("\n[Step 3/5] Training 5-Fold Tabular ResNet on RTX 4060 GPU...")
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
oof_nn = np.zeros(len(y), dtype=np.float32)
test_nn = np.zeros(len(Xt), dtype=np.float32)

te_dataset = TabularDataset(Xt_cat, Xt_cont_norm)
te_loader = DataLoader(te_dataset, batch_size=BATCH_SIZE * 2, shuffle=False)

start_train_time = time.time()

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_cont_norm, y)):
    t_fold = time.time()
    
    trn_ds = TabularDataset(X_cat[trn_idx], X_cont_norm[trn_idx], y[trn_idx])
    val_ds = TabularDataset(X_cat[val_idx], X_cont_norm[val_idx], y[val_idx])
    
    trn_loader = DataLoader(trn_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE * 2, shuffle=False, pin_memory=True, num_workers=2)
    
    model = TabularResNet(
        cat_dims=cat_dims, emb_dims=emb_dims, num_cont=len(cont_cols),
        hidden_dim=256, num_blocks=3, dropout=0.20
    ).to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    
    best_val_auc = 0.0
    best_val_preds = None
    best_weights = None
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch_cat, batch_cont, batch_y in trn_loader:
            batch_cat = batch_cat.to(device, non_blocking=True)
            batch_cont = batch_cont.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            logits = model(batch_cat, batch_cont)
            loss = criterion(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            
        scheduler.step()
        
        # Validation
        model.eval()
        val_preds = []
        with torch.no_grad():
            for batch_cat, batch_cont, _ in val_loader:
                batch_cat = batch_cat.to(device, non_blocking=True)
                batch_cont = batch_cont.to(device, non_blocking=True)
                logits = model(batch_cat, batch_cont)
                probs = torch.sigmoid(logits).cpu().numpy()
                val_preds.append(probs)
                
        val_preds = np.concatenate(val_preds)
        val_auc = roc_auc_score(y[val_idx], val_preds)
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_val_preds = val_preds
            best_weights = {k: v.cpu() for k, v in model.state_dict().items()}
            
    oof_nn[val_idx] = best_val_preds
    fold_duration = time.time() - t_fold
    print(f"  Fold {fold+1}/5 | Best OOF ROC-AUC: {best_val_auc:.5f} ({fold_duration:.1f}s)")
    
    # Inference on Test with Best Fold Model
    model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})
    model.eval()
    fold_te_preds = []
    with torch.no_grad():
        for batch_cat, batch_cont in te_loader:
            batch_cat = batch_cat.to(device, non_blocking=True)
            batch_cont = batch_cont.to(device, non_blocking=True)
            probs = torch.sigmoid(model(batch_cat, batch_cont)).cpu().numpy()
            fold_te_preds.append(probs)
            
    test_nn += np.concatenate(fold_te_preds) / N_SPLITS

total_auc = roc_auc_score(y, oof_nn)
total_prauc = average_precision_score(y, oof_nn)
total_time = time.time() - start_train_time

print("=" * 80)
print(f"★ TABULAR PYTORCH RESNET FULL OOF ROC-AUC: {total_auc:.5f} | PR-AUC: {total_prauc:.5f}")
print(f"★ Total GPU Training Time: {total_time:.1f}s ({total_time/60.0:.2f} mins on RTX 4060)")
print("=" * 80)

# 6. Save Neural Net Submission
sub_dir = Path('/home/deepak/aiful-hackathon-code/submissions')
sub_dir.mkdir(parents=True, exist_ok=True)
sub_path = sub_dir / f'sub_pytorch_resnet_gpu_auc_{total_auc:.5f}.csv'
pd.DataFrame({'ID': te_ids.values, '24-Month Default Flag': test_nn}).to_csv(sub_path, index=False)
print(f"✓ Saved PyTorch GPU submission to: {sub_path.resolve()}")
print(f"  Rows: {len(test_nn):,} | Mean Prob: {test_nn.mean():.4f} | Range: [{test_nn.min():.4f}, {test_nn.max():.4f}]")

# Save OOF Predictions
oof_path = sub_dir / 'oof_predictions_pytorch_resnet.csv'
pd.DataFrame({'ID': tr_ids.values, 'true_target': y, 'oof_pytorch_nn': oof_nn}).to_csv(oof_path, index=False)
print(f"✓ Saved PyTorch OOF predictions to: {oof_path.resolve()}")
