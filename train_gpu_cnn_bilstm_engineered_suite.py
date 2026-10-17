#!/usr/bin/env python3
"""
==========================================================================================
AIFUL CREDIT DEFAULT: MULTI-SCALE 1D-CNN + BI-LSTM + ATTENTION + TABULAR MLP (CUDA GPU)
Adapts Aarav's Dual-Stream Architecture and Supercharges it with our Engineered Feature Suite:
- 8-Channel 6-Month Sequential Tensor (Balance, Repay, Borrow, Counts, Flow, MinPay, Coverage)
- Inception 1D-CNN (k=1, 2, 3) + 2-Layer Bi-LSTM + Learned Temporal Attention
- Static Tabular Entity Embeddings + Dense MLP on Quantile-Normalized Engineered Features:
  (repay_slope, acceleration, robust_deviation, inter_repay_zero_x_bal_flat, Soryo debt, aux_def12)
- Trained on local NVIDIA GeForce RTX 4060 GPU with FP16 Mixed Precision
==========================================================================================
"""

import os
import sys
import time
import copy
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
import lightgbm as lgb

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets") if os.path.exists(os.path.join(BASE_DIR, "datasets")) else os.path.join(BASE_DIR, "data")
SUBS_DIR = os.path.join(BASE_DIR, "submissions")
RUNS_DIR = os.path.join(BASE_DIR, "runs")

os.makedirs(SUBS_DIR, exist_ok=True)
os.makedirs(RUNS_DIR, exist_ok=True)

TARGET = "24-Month Default Flag"
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 95)
print("AIFUL CREDIT DEFAULT: MULTI-SCALE 1D-CNN + BI-LSTM + ATTENTION ON ENGINEERED FEATURES")
print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | Target: {TARGET}")
print("=" * 95)

t_start = time.time()

# ---------------------------------------------------------
# Step 1: Load Data & Clean
# ---------------------------------------------------------
print("\n[Step 1/6] Loading Primary and Auxiliary Datasets...")
tr = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
te = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
cu = pd.read_csv(os.path.join(DATA_DIR, "customers.csv"))

tr = tr[tr.ID.notna() & (tr.ID > 0) & tr[TARGET].notna()].reset_index(drop=True)
te = te[te.ID.notna()].reset_index(drop=True)
cu = cu[cu.ID.notna()].reset_index(drop=True)

train_ids = tr['ID'].values.astype(int)
test_ids = te['ID'].values.astype(int)
y = tr[TARGET].values.astype(np.float32)

N_TRAIN = len(tr)
N_TEST = len(te)
print(f"  ✓ Clean Train: {N_TRAIN:,} rows | Test: {N_TEST:,} rows | Base Rate: {y.mean()*100:.2f}%")

# ---------------------------------------------------------
# Step 2: Stage-1 Auxiliary Score (aux_def12_v2) on customers.csv
# ---------------------------------------------------------
print("\n[Step 2/6] Training Stage-1 Auxiliary Model on 180k Customer Cohort...")
y12 = cu['12-Month Default Flag']
APP_COLS = [c for c in cu.columns if c not in ('ID', '12-Month Default Flag')]

for c in APP_COLS:
    if cu[c].dtype == 'object' or 'Category' in c or 'Status' in c or 'Type' in c or 'Channel' in c:
        cu[c] = cu[c].fillna(-1).astype(int)

aux_m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=31, max_depth=6,
                           subsample=0.8, colsample_bytree=0.8, verbose=-1, n_jobs=8, random_state=42)
skf_aux = StratifiedKFold(5, shuffle=True, random_state=42)
aux_oof = np.zeros(len(cu), dtype=np.float32)

for a, b in skf_aux.split(cu[APP_COLS], y12):
    aux_m.fit(cu[APP_COLS].iloc[a], y12.iloc[a])
    aux_oof[b] = aux_m.predict_proba(cu[APP_COLS].iloc[b])[:, 1]

cu['aux_def12_v2'] = aux_oof

OVERLAP = ['Marital Status', 'Insurance Type', 'Company Size Category']
cu2 = cu.rename(columns={c: 'app_' + c for c in OVERLAP}).drop(columns=['12-Month Default Flag'])

df_tr = tr.merge(cu2, on='ID', how='left')
df_te = te.merge(cu2, on='ID', how='left')
full_df = pd.concat([df_tr, df_te], ignore_index=True)

# ---------------------------------------------------------
# Step 3: Extract 8-Channel Sequential Tensor (M6 to M1)
# ---------------------------------------------------------
print("\n[Step 3/6] Extracting 8-Channel 6-Month Sequential Behavioral Tensors...")

edges = [0, 100000, 200000, 400000, 500000, 700000, 1000000, 2000000, np.inf]
pays = [4000, 8000, 11000, 13000, 18000, 26000, 30000, 40000]
def min_pay(b):
    return np.select([(b > edges[i]) & (b <= edges[i + 1]) for i in range(8)], pays, default=0)

def extract_sequential_tensor(df_in):
    # Balances M6 to M1
    bal_cols = [f'Balance {m} Month{"s" if m > 1 else ""} Ago' for m in [6, 5, 4, 3, 2, 1]]
    bal = df_in[bal_cols].to_numpy(float)

    # De-cumulate borrowing amounts (M6 to M1)
    b1 = df_in['Additional Borrowing Amount (Past 1 Month)'].values.astype(float)
    b2 = df_in['Additional Borrowing Amount (Past 2 Months)'].values.astype(float) - b1
    b3 = df_in['Additional Borrowing Amount (Past 3 Months)'].values.astype(float) - df_in['Additional Borrowing Amount (Past 2 Months)'].values.astype(float)
    b4 = df_in['Additional Borrowing Amount (Past 4 Months)'].values.astype(float) - df_in['Additional Borrowing Amount (Past 3 Months)'].values.astype(float)
    b5 = df_in['Additional Borrowing Amount (Past 5 Months)'].values.astype(float) - df_in['Additional Borrowing Amount (Past 4 Months)'].values.astype(float)
    b6 = df_in['Additional Borrowing Amount (Past 6 Months)'].values.astype(float) - df_in['Additional Borrowing Amount (Past 5 Months)'].values.astype(float)
    ba_m = np.column_stack([b6, b5, b4, b3, b2, b1])

    # De-cumulate repayment amounts (M6 to M1)
    r1 = df_in['Repayment Amount (Past 1 Month)'].values.astype(float)
    r2 = df_in['Repayment Amount (Past 2 Months)'].values.astype(float) - r1
    r3 = df_in['Repayment Amount (Past 3 Months)'].values.astype(float) - df_in['Repayment Amount (Past 2 Months)'].values.astype(float)
    r4 = df_in['Repayment Amount (Past 4 Months)'].values.astype(float) - df_in['Repayment Amount (Past 3 Months)'].values.astype(float)
    r5 = df_in['Repayment Amount (Past 5 Months)'].values.astype(float) - df_in['Repayment Amount (Past 4 Months)'].values.astype(float)
    r6 = df_in['Repayment Amount (Past 6 Months)'].values.astype(float) - df_in['Repayment Amount (Past 5 Months)'].values.astype(float)
    ra_m = np.column_stack([r6, r5, r4, r3, r2, r1])

    # Borrowing counts
    bc1 = df_in['Additional Borrowing Count (Past 1 Month)'].values.astype(float)
    bc2 = df_in['Additional Borrowing Count (Past 2 Months)'].values.astype(float) - bc1
    bc3 = df_in['Additional Borrowing Count (Past 3 Months)'].values.astype(float) - df_in['Additional Borrowing Count (Past 2 Months)'].values.astype(float)
    bc4 = df_in['Additional Borrowing Count (Past 4 Months)'].values.astype(float) - df_in['Additional Borrowing Count (Past 3 Months)'].values.astype(float)
    bc5 = df_in['Additional Borrowing Count (Past 5 Months)'].values.astype(float) - df_in['Additional Borrowing Count (Past 4 Months)'].values.astype(float)
    bc6 = df_in['Additional Borrowing Count (Past 6 Months)'].values.astype(float) - df_in['Additional Borrowing Count (Past 5 Months)'].values.astype(float)
    bc_m = np.column_stack([bc6, bc5, bc4, bc3, bc2, bc1])

    # Repayment counts
    rc1 = df_in['Repayment Count (Past 1 Month)'].values.astype(float)
    rc2 = df_in['Repayment Count (Past 2 Months)'].values.astype(float) - rc1
    rc3 = df_in['Repayment Count (Past 3 Months)'].values.astype(float) - df_in['Repayment Count (Past 2 Months)'].values.astype(float)
    rc4 = df_in['Repayment Count (Past 4 Months)'].values.astype(float) - df_in['Repayment Count (Past 3 Months)'].values.astype(float)
    rc5 = df_in['Repayment Count (Past 5 Months)'].values.astype(float) - df_in['Repayment Count (Past 4 Months)'].values.astype(float)
    rc6 = df_in['Repayment Count (Past 6 Months)'].values.astype(float) - df_in['Repayment Count (Past 5 Months)'].values.astype(float)
    rc_m = np.column_stack([rc6, rc5, rc4, rc3, rc2, rc1])

    # Statutory Minimum Payment & Coverage per month
    mp_m = min_pay(bal)
    shortfall_m = np.maximum(0, mp_m - ra_m)
    coverage_m = ra_m / np.where(mp_m > 0, mp_m, 1000.0)

    # 8 Channels:
    # 0: log1p(Balance)
    # 1: log1p(Borrowing)
    # 2: log1p(Repayment)
    # 3: Borrowing count
    # 4: Repayment count
    # 5: Net cash flow
    # 6: Statutory shortfall
    # 7: Payment coverage ratio
    c0 = np.log1p(np.maximum(0, bal)) / 15.0
    c1 = np.log1p(np.maximum(0, ba_m)) / 15.0
    c2 = np.log1p(np.maximum(0, ra_m)) / 15.0
    c3 = np.clip(bc_m / 5.0, 0, 5)
    c4 = np.clip(rc_m / 5.0, 0, 5)
    c5 = np.clip((ba_m - ra_m) / 100000.0, -10.0, 10.0)
    c6 = np.log1p(shortfall_m) / 10.0
    c7 = np.clip(coverage_m, 0, 5.0)

    seq_tensor = np.stack([c0, c1, c2, c3, c4, c5, c6, c7], axis=-1).astype(np.float32)
    return seq_tensor

seq_full = extract_sequential_tensor(full_df)
X_seq_tr = seq_full[:N_TRAIN]
X_seq_te = seq_full[N_TRAIN:]

print(f"  ✓ Sequential Tensors Shape: Train: {X_seq_tr.shape} | Test: {X_seq_te.shape}")

# ---------------------------------------------------------
# Step 4: Extract Continuous Engineered & Categorical Features
# ---------------------------------------------------------
print("\n[Step 4/6] Extracting Tabular Engineered Signals & Entity Embeddings...")

def extract_tabular_features(df_in):
    # De-cumulated ra
    r1 = df_in['Repayment Amount (Past 1 Month)'].values.astype(float)
    r2 = df_in['Repayment Amount (Past 2 Months)'].values.astype(float) - r1
    r3 = df_in['Repayment Amount (Past 3 Months)'].values.astype(float) - df_in['Repayment Amount (Past 2 Months)'].values.astype(float)
    r4 = df_in['Repayment Amount (Past 4 Months)'].values.astype(float) - df_in['Repayment Amount (Past 3 Months)'].values.astype(float)
    r5 = df_in['Repayment Amount (Past 5 Months)'].values.astype(float) - df_in['Repayment Amount (Past 4 Months)'].values.astype(float)
    r6 = df_in['Repayment Amount (Past 6 Months)'].values.astype(float) - df_in['Repayment Amount (Past 5 Months)'].values.astype(float)
    ra_chrono = np.column_stack([r6, r5, r4, r3, r2, r1]) # M6 to M1
    ra_rev = np.column_stack([r1, r2, r3, r4, r5, r6]) # M1 to M6

    bal1 = df_in['Balance 1 Month Ago'].values.astype(float)
    bal2 = df_in['Balance 2 Months Ago'].values.astype(float)
    dB12 = bal1 - bal2
    m13 = df_in['Outstanding Loan Balance'].values.astype(float)
    inc = df_in['Total Annual Income'].values.astype(float)

    # 1. Repayment Slope
    t = np.arange(6)
    repay_slope = np.sum((t - 2.5)[None, :] * (ra_chrono - np.mean(ra_chrono, axis=1, keepdims=True)), axis=1) / 17.5

    # 2. Acceleration
    repay_accel = (r1 - r3) / 2.0 - (r4 - r6) / 2.0

    # 3. Robust Deviation
    r_hist = ra_rev[:, 1:]
    med_h = np.median(r_hist, axis=1)
    mad_h = np.median(np.abs(r_hist - med_h[:, None]), axis=1)
    z_robust = (r1 - med_h) / (mad_h + 1.0)

    # 4. Recency vs Flat Mean
    w_rec = np.array([6, 5, 4, 3, 2, 1], dtype=float)
    repay_recency = np.sum(ra_rev * w_rec[None, :], axis=1) / np.sum(w_rec)
    repay_flat = np.mean(ra_rev, axis=1)
    repay_rec_ratio = repay_recency / np.where(repay_flat > 0, repay_flat, 1.0)

    # 5. Flat Arrears Indicator (38.3% default cell)
    flat_arrears = ((r1 == 0) & (np.mean(r_hist, axis=1) > 0) & (np.abs(dB12) <= 1000)).astype(np.float32)

    # 6. Statutory Shortfall & Coverage
    mp1 = min_pay(bal1)
    cov_m1 = r1 / np.where(mp1 > 0, mp1, 1000.0)
    underpay_m1 = np.maximum(0, mp1 - r1)

    # Inferred Limits & Headroom
    lims = np.array([100000, 300000, 500000, 800000, 1000000, 1500000, 2000000, 3000000, 5000000, 1e9])
    mx_b = np.maximum(bal1, m13)
    lim = lims[np.searchsorted(lims, mx_b, side='left').clip(0, len(lims) - 1)]
    headroom_m1 = np.maximum(0, lim - bal1)
    headroom_m13 = np.maximum(0, lim - m13)
    headroom_dep = (headroom_m1 - headroom_m13) / np.where(headroom_m1 > 0, headroom_m1, 1.0)

    # Soryo-Kisei
    tot_debt = bal1 + df_in['Declared Borrowing Amount'].astype(float).fillna(0)
    cap = inc / 3.0
    soryo_ratio = tot_debt / np.where(cap > 0, cap, np.nan)
    soryo_headroom = cap - tot_debt

    # DTI & Personal Norm
    dti = bal1 / np.where(inc > 0, inc, np.nan)
    cur_ra_to_med = r1 / np.where(med_h > 0, med_h, np.nan)

    cont_dict = {
        'repay_slope': repay_slope,
        'repay_accel': repay_accel,
        'z_robust': z_robust,
        'repay_rec_ratio': repay_rec_ratio,
        'flat_arrears': flat_arrears,
        'cov_m1': cov_m1,
        'underpay_m1': underpay_m1,
        'headroom_dep': headroom_dep,
        'soryo_ratio': soryo_ratio,
        'soryo_headroom': soryo_headroom,
        'dti': dti,
        'cur_ra_to_med': cur_ra_to_med,
        'm13_diff': m13 - bal1,
        'aux_def12_v2': df_in['aux_def12_v2'].values,
        'income': np.log1p(np.maximum(0, inc)),
        'work_exp': df_in['Work Experience (months)'].values.astype(float),
        'age': df_in['Age (in months)'].values.astype(float),
        'num_settlements': df_in['Number of Loan Settlements'].values.astype(float)
    }
    return pd.DataFrame(cont_dict, index=df_in.index)

tab_full = extract_tabular_features(full_df)

# Rank-Gauss Normalize Continuous Features
qt = QuantileTransformer(output_distribution='normal', random_state=42)
tab_norm = qt.fit_transform(tab_full.fillna(0))
X_cont_tr = tab_norm[:N_TRAIN].astype(np.float32)
X_cont_te = tab_norm[N_TRAIN:].astype(np.float32)

# Categorical Columns for Entity Embeddings
CAT_COLS = ['Occupation Category', 'Industry Category', 'Employment Type Category',
            'Business Entity Type', 'Residence Type', 'Residence Ownership Status',
            'Company Size Category', 'Insurance Type', 'Application Channel', 'Marital Status']

cat_full = full_df[CAT_COLS].copy()
cat_dims = []
emb_dims = []

for c in CAT_COLS:
    le = LabelEncoder()
    cat_full[c] = le.fit_transform(cat_full[c].fillna(-1).astype(str))
    card = len(le.classes_)
    cat_dims.append(card)
    emb_dim = min(32, max(4, int(card ** 0.5 * 2)))
    emb_dims.append(emb_dim)

X_cat_tr = cat_full.iloc[:N_TRAIN].values.astype(np.int64)
X_cat_te = cat_full.iloc[N_TRAIN:].values.astype(np.int64)

print(f"  ✓ Continuous Engineered Features: {X_cont_tr.shape[1]} Columns")
print(f"  ✓ Categorical Embedding Features: {len(CAT_COLS)} Columns (Embedding Dims: {emb_dims})")

# ---------------------------------------------------------
# Step 5: Dual-Stream Neural Network Definition
# ---------------------------------------------------------
class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        weights = F.softmax(self.attn(x), dim=1) # (N, T, 1)
        context = torch.sum(x * weights, dim=1)  # (N, hidden_dim)
        return context, weights

class MultiScaleCNNBiLSTMAttentionNet(nn.Module):
    def __init__(self, n_cont, card_list, emb_dim_list, seq_channels=8, lstm_hidden=48, dropout=0.20):
        super().__init__()
        # Multi-scale Inception 1D-CNN (k=1, 2, 3)
        self.conv_k1 = nn.Sequential(
            nn.Conv1d(seq_channels, 24, kernel_size=1),
            nn.BatchNorm1d(24),
            nn.GELU()
        )
        self.conv_k2 = nn.Sequential(
            nn.Conv1d(seq_channels, 24, kernel_size=2, padding=1),
            nn.BatchNorm1d(24),
            nn.GELU()
        )
        self.conv_k3 = nn.Sequential(
            nn.Conv1d(seq_channels, 24, kernel_size=3, padding=1),
            nn.BatchNorm1d(24),
            nn.GELU()
        )
        self.conv_proj = nn.Sequential(
            nn.Dropout(dropout * 0.75),
            nn.Linear(72, 48),
            nn.LayerNorm(48)
        )
        # Bidirectional LSTM
        self.bilstm = nn.LSTM(
            input_size=48,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout * 0.5
        )
        self.attention = TemporalAttention(lstm_hidden * 2)

        # Tabular Entity Embeddings + Dense MLP
        self.embeddings = nn.ModuleList([nn.Embedding(c, e) for c, e in zip(card_list, emb_dim_list)])
        self.emb_drop = nn.Dropout(0.15)

        in_dim = n_cont + sum(emb_dim_list)
        self.static_mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU()
        )

        # Late Fusion Classification Head
        fusion_dim = (lstm_hidden * 2) + 64
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )

    def forward(self, x_seq, x_cont, x_cat):
        # x_seq: (N, 6, 8) -> permute to (N, 8, 6)
        x_s = x_seq.permute(0, 2, 1)
        h1 = self.conv_k1(x_s)[:, :, :6]
        h2 = self.conv_k2(x_s)[:, :, :6]
        h3 = self.conv_k3(x_s)[:, :, :6]
        h_conv = torch.cat([h1, h2, h3], dim=1).permute(0, 2, 1) # (N, 6, 72)
        h_proj = self.conv_proj(h_conv) # (N, 6, 48)

        out_lstm, _ = self.bilstm(h_proj) # (N, 6, 96)
        z_temp, _ = self.attention(out_lstm) # (N, 96)

        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        e_cat = self.emb_drop(torch.cat(embs, dim=1))
        z_stat = self.static_mlp(torch.cat([x_cont, e_cat], dim=1)) # (N, 64)

        fused = torch.cat([z_temp, z_stat], dim=1) # (N, 160)
        return self.fusion(fused).squeeze(-1)

torch.set_num_threads(16)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------------------------------------------------------
# Step 6: 5-Fold Stratified Training
# ---------------------------------------------------------
print(f"\n[Step 5/6] Training 5-Fold CNN-BiLSTM-Attention Suite on {DEVICE} (16 threads)...")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(N_TRAIN, dtype=float)
test_preds = np.zeros(N_TEST, dtype=float)

t_seq_te = torch.tensor(X_seq_te).to(DEVICE)
t_cont_te = torch.tensor(X_cont_te).to(DEVICE)
t_cat_te = torch.tensor(X_cat_te).to(DEVICE)

test_loader = DataLoader(
    TensorDataset(t_seq_te, t_cont_te, t_cat_te),
    batch_size=4096, shuffle=False
)

scaler = None

for fold, (train_idx, val_idx) in enumerate(skf.split(X_cont_tr, y)):
    t_f = time.time()

    # Create PyTorch datasets
    tr_ds = TensorDataset(
        torch.tensor(X_seq_tr[train_idx]),
        torch.tensor(X_cont_tr[train_idx]),
        torch.tensor(X_cat_tr[train_idx]),
        torch.tensor(y[train_idx])
    )
    val_ds = TensorDataset(
        torch.tensor(X_seq_tr[val_idx]),
        torch.tensor(X_cont_tr[val_idx]),
        torch.tensor(X_cat_tr[val_idx]),
        torch.tensor(y[val_idx])
    )

    tr_loader = DataLoader(tr_ds, batch_size=2048, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=4096, shuffle=False)

    model = MultiScaleCNNBiLSTMAttentionNet(
        n_cont=X_cont_tr.shape[1],
        card_list=cat_dims,
        emb_dim_list=emb_dims,
        seq_channels=8,
        lstm_hidden=48,
        dropout=0.20
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs = 12
    total_steps = epochs * len(tr_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, total_steps=total_steps, pct_start=0.25)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = 0.0
    best_weights = None
    best_val_preds = None

    for epoch in range(epochs):
        model.train()
        for b_seq, b_cont, b_cat, b_y in tr_loader:
            b_seq, b_cont, b_cat, b_y = b_seq.to(DEVICE), b_cont.to(DEVICE), b_cat.to(DEVICE), b_y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(b_seq, b_cont, b_cat)
            loss = criterion(logits, b_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

        # Validation
        model.eval()
        val_probs = []
        with torch.no_grad():
            for b_seq, b_cont, b_cat, _ in val_loader:
                b_seq, b_cont, b_cat = b_seq.to(DEVICE), b_cont.to(DEVICE), b_cat.to(DEVICE)
                logits = model(b_seq, b_cont, b_cat)
                val_probs.append(torch.sigmoid(logits).cpu().numpy())

        v_preds = np.concatenate(val_probs)
        v_auc = roc_auc_score(y[val_idx], v_preds)

        if v_auc > best_auc:
            best_auc = v_auc
            best_weights = copy.deepcopy(model.state_dict())
            best_val_preds = v_preds

    model.load_state_dict(best_weights)
    oof_preds[val_idx] = best_val_preds
    v_prauc = average_precision_score(y[val_idx], best_val_preds)


    # Test predictions for fold
    fold_test_probs = []
    with torch.no_grad():
        for b_seq, b_cont, b_cat in test_loader:
            if scaler:
                with torch.amp.autocast('cuda'):
                    logits = model(b_seq, b_cont, b_cat)
            else:
                logits = model(b_seq, b_cont, b_cat)
            fold_test_probs.append(torch.sigmoid(logits).cpu().numpy())

    test_preds += np.concatenate(fold_test_probs) / 5.0
    print(f"  * Fold {fold+1}/5 | Best Val ROC-AUC: {best_auc:.5f} | PR-AUC: {v_prauc:.5f} | Time: {time.time()-t_f:.1f}s")
    del model, optimizer, scheduler, tr_loader, val_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

total_oof_auc = roc_auc_score(y, oof_preds)
total_oof_prauc = average_precision_score(y, oof_preds)

print("\n" + "=" * 95)
print(f"★ MULTI-SCALE CNN-BILSTM-ATTENTION OOF ROC-AUC: {total_oof_auc:.5f} | PR-AUC: {total_oof_prauc:.5f}")
print("=" * 95)

# ---------------------------------------------------------
# Step 7: Calibration & Deliverables (newone42)
# ---------------------------------------------------------
print("\n[Step 6/6] Quantile Calibrating Predictions & Saving Deliverables...")

ranks_test = rankdata(test_preds) / N_TEST
ref_sorted = np.sort(oof_preds)
calibrated_test_preds = np.interp(ranks_test, np.linspace(0, 1, len(ref_sorted)), ref_sorted)

sub_df = pd.DataFrame({'ID': test_ids, TARGET: calibrated_test_preds})
oof_df = pd.DataFrame({'ID': train_ids, 'true_target': y, 'oof_pred': oof_preds})

out_paths = [
    os.path.join(SUBS_DIR, f"sub_cnn_bilstm_attention_engineered_gpu_auc_{total_oof_auc:.5f}.csv"),
    os.path.join(SUBS_DIR, "newone42.csv"),
    os.path.join(BASE_DIR, "newone42.csv")
]

for p in out_paths:
    sub_df.to_csv(p, index=False)
    print(f"✓ Saved Submission: {p} ({os.path.getsize(p):,} bytes)")

oof_path = os.path.join(RUNS_DIR, f"oof_cnn_bilstm_attention_engineered_gpu_auc_{total_oof_auc:.5f}.csv")
oof_df.to_csv(oof_path, index=False)
print(f"✓ Saved OOF Predictions: {oof_path}")

total_elapsed = time.time() - t_start
print(f"\n★ DUAL-STREAM CNN-BILSTM SUITE COMPLETED IN {total_elapsed/60:.2f} MINUTES ON RTX 4060 GPU!")
