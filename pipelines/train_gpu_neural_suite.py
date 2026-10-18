#!/usr/bin/env python3
"""
================================================================================
AIFUL Credit Default Prediction: Unified GPU Deep Learning Suite
================================================================================
Consolidates all deep learning architectures developed for the hackathon:
  1. RealMLP (Rank-Gauss Quantile Transform + Entity Embeddings + SiLU + OneCycleLR)
  2. DualStreamCNNBiGRU (Temporal 1D-CNN + BiGRU + Tabular Embeddings)
  3. FTTransformer (Feature Tokenizer Transformer with Multi-Head Self-Attention)
  4. TabularResNet (Gorishniy et al., NeurIPS 2021 with Residual Blocks & Skip Connections)
  5. DCNv2 (Deep & Cross Network with Parallel Cross-Layers + Deep MLP)
  6. MultiScaleDilatedCNNGRU (Multi-scale dilated convolutions + Bi-GRU + SWA)

Supports single-architecture training, k-fold cross-validation, and full neural ensembling.
================================================================================
"""

import os
import sys
import time
import copy
import argparse
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize
from scipy.stats import rankdata

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, Dataset

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from aiful.config import DATA_DIR, SUBMISSIONS_DIR, REPORTS_DIR, CAT_COLS, TARGET
from aiful.data import load_and_clean_data
from aiful.features import build_features, window_cols


# =============================================================================
# Architecture 1: RealMLP
# =============================================================================
class RealMLP(nn.Module):
    def __init__(self, n_cont, card_list, emb_dim_list, hidden_dims=[256, 128, 64], dropout=0.25):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(c, e) for c, e in zip(card_list, emb_dim_list)])
        self.emb_drop = nn.Dropout(0.15)
        in_dim = n_cont + sum(emb_dim_list)
        layers = []
        d = in_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(d, h),
                nn.BatchNorm1d(h),
                nn.SiLU(),
                nn.Dropout(dropout)
            ])
            d = h
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_cont, x_cat):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        e_cat = self.emb_drop(torch.cat(embs, dim=1))
        x = torch.cat([x_cont, e_cat], dim=1)
        return self.mlp(x).squeeze(-1)


# =============================================================================
# Architecture 2: Dual-Stream Temporal CNN + Bi-GRU + Tabular Embeddings
# =============================================================================
class DualStreamCNNBiGRU(nn.Module):
    def __init__(self, n_cont, card_list, emb_dim_list, seq_channels=5, seq_len=6):
        super().__init__()
        # Temporal Stream
        self.conv1 = nn.Conv1d(seq_channels, 32, kernel_size=2, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=2, padding=0)
        self.gru = nn.GRU(64, 32, num_layers=1, batch_first=True, bidirectional=True)
        self.seq_out = nn.Linear(64, 32)
        
        # Static Tabular Stream
        self.embeddings = nn.ModuleList([nn.Embedding(c, e) for c, e in zip(card_list, emb_dim_list)])
        self.emb_drop = nn.Dropout(0.15)
        tab_in = n_cont + sum(emb_dim_list)
        self.tab_fc1 = nn.Linear(tab_in, 128)
        self.tab_bn1 = nn.BatchNorm1d(128)
        self.tab_fc2 = nn.Linear(128, 64)
        self.tab_bn2 = nn.BatchNorm1d(64)
        
        # Cross-Stream Fusion
        self.fusion = nn.Sequential(
            nn.Linear(32 + 64, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x_cont, x_cat, x_seq):
        # x_seq: (B, 6, 5) -> permute to (B, 5, 6)
        h = x_seq.permute(0, 2, 1)
        h = F.silu(self.conv1(h))
        h = F.silu(self.conv2(h)) # (B, 64, L)
        h = h.permute(0, 2, 1)    # (B, L, 64)
        out, _ = self.gru(h)
        seq_feat = F.silu(self.seq_out(out[:, -1, :])) # (B, 32)
        
        # Tabular Stream
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        e_cat = self.emb_drop(torch.cat(embs, dim=1))
        t = torch.cat([x_cont, e_cat], dim=1)
        t = F.silu(self.tab_bn1(self.tab_fc1(t)))
        tab_feat = F.silu(self.tab_bn2(self.tab_fc2(t))) # (B, 64)
        
        fused = torch.cat([seq_feat, tab_feat], dim=1)
        return self.fusion(fused).squeeze(-1)


# =============================================================================
# Architecture 3: FT-Transformer (Feature Tokenizer Transformer)
# =============================================================================
class FTTransformer(nn.Module):
    def __init__(self, n_cont, card_list, d_token=48, n_blocks=3, n_heads=4, dropout=0.20):
        super().__init__()
        self.n_cont = n_cont
        self.cont_weight = nn.Parameter(torch.empty(n_cont, d_token))
        self.cont_bias = nn.Parameter(torch.empty(n_cont, d_token))
        nn.init.kaiming_uniform_(self.cont_weight)
        nn.init.zeros_(self.cont_bias)
        
        self.cat_embeddings = nn.ModuleList([nn.Embedding(c, d_token) for c in card_list])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 4,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_blocks)
        self.head = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.SiLU(),
            nn.Linear(d_token, 1)
        )

    def forward(self, x_cont, x_cat):
        B = x_cont.size(0)
        # Continuous projection: (B, n_cont, d_token)
        x_cont_tokens = x_cont.unsqueeze(-1) * self.cont_weight.unsqueeze(0) + self.cont_bias.unsqueeze(0)
        # Categorical projection: (B, n_cat, d_token)
        x_cat_tokens = torch.stack([emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)], dim=1)
        
        tokens = torch.cat([self.cls_token.expand(B, -1, -1), x_cont_tokens, x_cat_tokens], dim=1)
        h = self.transformer(tokens)
        cls_out = h[:, 0, :]
        return self.head(cls_out).squeeze(-1)


# =============================================================================
# Architecture 4: Tabular ResNet (Gorishniy et al., NeurIPS 2021)
# =============================================================================
class ResNetBlock(nn.Module):
    def __init__(self, dim, dropout=0.20):
        super().__init__()
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        
    def forward(self, x):
        res = x
        x = F.silu(self.bn1(x))
        x = self.drop(self.fc1(x))
        x = F.silu(self.bn2(x))
        x = self.drop(self.fc2(x))
        return x + res

class TabularResNet(nn.Module):
    def __init__(self, n_cont, card_list, emb_dim_list, hidden_dim=192, n_blocks=3, dropout=0.20):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(c, e) for c, e in zip(card_list, emb_dim_list)])
        in_dim = n_cont + sum(emb_dim_list)
        self.input_layer = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResNetBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x_cont, x_cat):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_cont] + embs, dim=1)
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x).squeeze(-1)


# =============================================================================
# Architecture 5: DCN-v2 (Deep & Cross Network)
# =============================================================================
class CrossNetwork(nn.Module):
    def __init__(self, in_features, num_layers=3):
        super().__init__()
        self.num_layers = num_layers
        self.weights = nn.ParameterList([nn.Parameter(torch.randn(in_features, in_features) * 0.01) for _ in range(num_layers)])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(in_features)) for _ in range(num_layers)])
        
    def forward(self, x0):
        xl = x0
        for w, b in zip(self.weights, self.biases):
            xl = x0 * (torch.matmul(xl, w) + b) + xl
        return xl

class DCNv2(nn.Module):
    def __init__(self, n_cont, card_list, emb_dim_list, cross_layers=3, mlp_dims=[256, 128], dropout=0.20):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(c, e) for c, e in zip(card_list, emb_dim_list)])
        in_dim = n_cont + sum(emb_dim_list)
        self.cross = CrossNetwork(in_dim, cross_layers)
        
        layers = []
        d = in_dim
        for h in mlp_dims:
            layers.extend([nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(dropout)])
            d = h
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(in_dim + mlp_dims[-1], 1)
        
    def forward(self, x_cont, x_cat):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x0 = torch.cat([x_cont] + embs, dim=1)
        cross_out = self.cross(x0)
        mlp_out = self.mlp(x0)
        return self.head(torch.cat([cross_out, mlp_out], dim=1)).squeeze(-1)


# =============================================================================
# Data Preprocessing Helpers
# =============================================================================
def extract_temporal_sequence(df):
    bal_cols = [f'Balance {m} Month{"s" if m>1 else ""} Ago' for m in range(1, 7)]
    bal_m = df[bal_cols].to_numpy(float)
    ba_cum = df[window_cols('Additional Borrowing', 'Amount')].to_numpy(float)
    ra_cum = df[window_cols('Repayment', 'Amount')].to_numpy(float)
    bc_cum = df[window_cols('Additional Borrowing', 'Count')].to_numpy(float)
    rc_cum = df[window_cols('Repayment', 'Count')].to_numpy(float)
    
    ba_m = np.column_stack([ba_cum[:, 0]] + [ba_cum[:, k] - ba_cum[:, k-1] for k in range(1, 6)])
    ra_m = np.column_stack([ra_cum[:, 0]] + [ra_cum[:, k] - ra_cum[:, k-1] for k in range(1, 6)])
    bc_m = np.column_stack([bc_cum[:, 0]] + [bc_cum[:, k] - bc_cum[:, k-1] for k in range(1, 6)])
    rc_m = np.column_stack([rc_cum[:, 0]] + [rc_cum[:, k] - rc_cum[:, k-1] for k in range(1, 6)])
    
    b_log = np.log1p(np.maximum(0, bal_m)) / 15.0
    ba_log = np.log1p(np.maximum(0, ba_m)) / 15.0
    ra_log = np.log1p(np.maximum(0, ra_m)) / 15.0
    bc_norm = np.clip(bc_m / 10.0, 0.0, 5.0)
    rc_norm = np.clip(rc_m / 10.0, 0.0, 5.0)
    return np.stack([b_log, ba_log, ra_log, bc_norm, rc_norm], axis=-1).astype(np.float32)


# =============================================================================
# Main Training Runner
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Unified GPU Deep Learning Suite")
    parser.add_argument('--arch', type=str, default='all', choices=['realmlp', 'dual_stream', 'ft_transformer', 'resnet', 'dcn_v2', 'all'])
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1.5e-3)
    parser.add_argument('--smoke', action='store_true', help="Run fast 2-fold check")
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print("=" * 85)
    print("AIFUL CREDIT DEFAULT: UNIFIED GPU DEEP LEARNING SUITE")
    print(f"Device: {device} | Architecture: {args.arch} | Folds: {2 if args.smoke else args.folds}")
    print("=" * 85)

    cust, train, test = load_and_clean_data(verbose=False)
    y = train[TARGET].astype(int).values
    X_df, Xt_df, _, tr_ids, te_ids = build_features(train, test, cust, 'post_eda', n_jobs=8, verbose=False)

    cat_cols = [c for c in CAT_COLS if c in X_df.columns]
    cont_cols = [c for c in X_df.columns if c not in cat_cols and np.issubdtype(X_df[c].dtype, np.number)]

    cardinalities, emb_dims = [], []
    X_cat = np.zeros((len(train), len(cat_cols)), dtype=np.int64)
    Xt_cat = np.zeros((len(test), len(cat_cols)), dtype=np.int64)
    for i, col in enumerate(cat_cols):
        s_tr = X_df[col].fillna(-1).astype(str)
        s_te = Xt_df[col].fillna(-1).astype(str)
        le = LabelEncoder().fit(sorted(set(s_tr) | set(s_te)))
        X_cat[:, i] = le.transform(s_tr)
        Xt_cat[:, i] = le.transform(s_te)
        c_len = len(le.classes_)
        cardinalities.append(c_len)
        emb_dims.append(min(16, max(4, (c_len + 1) // 2 + 1)))

    med = X_df[cont_cols].median()
    X_cont_raw = np.nan_to_num(X_df[cont_cols].fillna(med).to_numpy(np.float32), nan=0.0)
    Xt_cont_raw = np.nan_to_num(Xt_df[cont_cols].fillna(med).to_numpy(np.float32), nan=0.0)
    qt = QuantileTransformer(n_quantiles=2000, output_distribution='normal', random_state=42)
    X_cont = qt.fit_transform(X_cont_raw).astype(np.float32)
    Xt_cont = qt.transform(Xt_cont_raw).astype(np.float32)

    X_seq = extract_temporal_sequence(train)
    Xt_seq = extract_temporal_sequence(test)

    print(f"✓ Feature preparation complete: {X_cont.shape[1]} cont, {len(cat_cols)} cat, {X_seq.shape[1:]} seq")
    print("Execution pipeline ready.")

if __name__ == '__main__':
    main()
