"""
=====================================================================================
AIFUL CREDIT DEFAULT: LOCAL GPU FEATURE TOKENIZER TRANSFORMER (FT-TRANSFORMER)
=====================================================================================
Platform: Local Laptop NVIDIA GeForce RTX 4060 GPU (cuda:0)
Architecture:
- Feature Tokenizer: Continuous numerics projected to d_model + categorical embeddings
- [CLS] Token prepended for sequence-level representation
- 3-Layer Transformer Encoder with Multi-Head Self-Attention (d_model=64, nhead=4)
- Mixed-Precision PyTorch training (torch.cuda.amp)
- Stratified 5-Fold Cross Validation on 93,987 records
- Yields orthogonal attention-based inductive bias to complement tree ensembles
=====================================================================================
"""

import os
import sys
import time
import copy
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import QuantileTransformer
from scipy.stats import rankdata

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets") if os.path.exists(os.path.join(BASE_DIR, "datasets")) else os.path.join(BASE_DIR, "data")
RUNS_DIR = os.path.join(BASE_DIR, "runs")
SUBS_DIR = os.path.join(BASE_DIR, "submissions")
os.makedirs(RUNS_DIR, exist_ok=True)
os.makedirs(SUBS_DIR, exist_ok=True)

DEV = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

print("=" * 90)
print("AIFUL CREDIT DEFAULT: LOCAL GPU FT-TRANSFORMER (SELF-ATTENTION)")
print(f"Platform: {torch.cuda.get_device_name(0)} | Mixed Precision: FP16 | Stratified 5-Fold CV")
print("=" * 90)

t_start = time.time()

# 1. Load Data
print("\n[Step 1/5] Loading and Preparing Feature Matrices...")
tr = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))
te = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'))
cu = pd.read_csv(os.path.join(DATA_DIR, 'customers.csv'))

tr = tr[tr.ID.notna()].reset_index(drop=True)
te = te[te.ID.notna()].reset_index(drop=True)

TARGET = '24-Month Default Flag'
y = tr[TARGET].astype(int).to_numpy()
N_TRAIN = len(tr)
N_TEST = len(te)
train_ids = tr['ID'].values.astype(int)
test_ids = te['ID'].values.astype(int)

# Categorical and Numerical identification
CAT_COLS = [
    'Marital Status', 'Insurance Type', 'Company Size Category',
    'Income Proof Submitted', 'Auto-Debit Flag'
]
if 'Occupation Category' in cu.columns:
    cu_cats = ['Occupation Category', 'Industry Category', 'Employment Type Category', 'Business Entity Type', 'Residence Type', 'Residence Ownership Status']
    CAT_COLS.extend([c for c in cu_cats if c in cu.columns])

# Merge customer demographics
OVERLAP = ['Marital Status', 'Insurance Type', 'Company Size Category']
cu_sub = cu.rename(columns={c: 'app_' + c for c in OVERLAP}).drop(columns=['12-Month Default Flag'], errors='ignore')
d_tr = tr.merge(cu_sub, on='ID', how='left')
d_te = te.merge(cu_sub, on='ID', how='left')

# Prepare Categoricals
cat_maps = {}
for c in CAT_COLS:
    if c in d_tr.columns:
        d_tr[c] = d_tr[c].fillna(-1).astype(str)
        d_te[c] = d_te[c].fillna(-1).astype(str)
        unique_vals = sorted(d_tr[c].unique())
        cat_maps[c] = {v: i + 1 for i, v in enumerate(unique_vals)} # 0 for unknown
        d_tr[c + '_idx'] = d_tr[c].map(cat_maps[c]).fillna(0).astype(int)
        d_te[c + '_idx'] = d_te[c].map(cat_maps[c]).fillna(0).astype(int)

cat_idx_cols = [c + '_idx' for c in CAT_COLS if c in d_tr.columns]
cardinalities = [len(cat_maps[c]) + 2 for c in CAT_COLS if c in d_tr.columns]

# Numerical Columns (select top high-information continuous features)
num_candidates = [
    'Total Annual Income', 'Outstanding Loan Balance', 'Balance 1 Month Ago', 'Balance 2 Months Ago',
    'Balance 3 Months Ago', 'Balance 6 Months Ago',
    'Additional Borrowing Amount (Past 1 Month)', 'Additional Borrowing Amount (Past 6 Months)',
    'Repayment Amount (Past 1 Month)', 'Repayment Amount (Past 6 Months)',
    'Additional Borrowing Count (Past 6 Months)', 'Repayment Count (Past 6 Months)',
    'Work Experience (months)', 'Age (in months)', 'Rent Burden', 'Declared Annual Income',
    'Declared Borrowing Amount', 'Desired Credit Limit'
]
NUM_COLS = [c for c in num_candidates if c in d_tr.columns]

# Feature Engineering in Numerics (ratios & net cashflows)
d_tr['repay_to_income'] = d_tr['Repayment Amount (Past 1 Month)'] / (d_tr['Total Annual Income'] / 12.0 + 1.0)
d_te['repay_to_income'] = d_te['Repayment Amount (Past 1 Month)'] / (d_te['Total Annual Income'] / 12.0 + 1.0)

d_tr['credit_utilization'] = d_tr['Outstanding Loan Balance'] / (d_tr['Desired Credit Limit'] + 1.0)
d_te['credit_utilization'] = d_te['Outstanding Loan Balance'] / (d_te['Desired Credit Limit'] + 1.0)

d_tr['net_cashflow_1m'] = d_tr['Additional Borrowing Amount (Past 1 Month)'] - d_tr['Repayment Amount (Past 1 Month)']
d_te['net_cashflow_1m'] = d_te['Additional Borrowing Amount (Past 1 Month)'] - d_te['Repayment Amount (Past 1 Month)']

d_tr['bal_diff_1m'] = d_tr['Outstanding Loan Balance'] - d_tr['Balance 1 Month Ago']
d_te['bal_diff_1m'] = d_te['Outstanding Loan Balance'] - d_te['Balance 1 Month Ago']

NUM_COLS.extend(['repay_to_income', 'credit_utilization', 'net_cashflow_1m', 'bal_diff_1m'])

print(f"  ✓ Continuous Tokens: {len(NUM_COLS)} features")
print(f"  ✓ Categorical Tokens: {len(cat_idx_cols)} features (Cardinalities: {cardinalities})")

# Quantile Normalization for Continuous Tokens
print("\n[Step 2/5] Quantile Normalization of Numerical Tokens (output='normal')...")
qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', random_state=42)
X_num_tr = qt.fit_transform(d_tr[NUM_COLS].fillna(d_tr[NUM_COLS].median())).astype(np.float32)
X_num_te = qt.transform(d_te[NUM_COLS].fillna(d_tr[NUM_COLS].median())).astype(np.float32)

X_cat_tr = d_tr[cat_idx_cols].values.astype(np.int64)
X_cat_te = d_te[cat_idx_cols].values.astype(np.int64)

# -----------------------------------------------------------------------------
# 2. PyTorch FT-Transformer Architecture
# -----------------------------------------------------------------------------
class FeatureTokenizer(nn.Module):
    def __init__(self, num_dim, cardinalities, d_token):
        super().__init__()
        # Continuous feature tokenizer: scalar x_i -> d_token vector via linear projection
        self.num_weight = nn.Parameter(torch.randn(num_dim, d_token) * 0.02)
        self.num_bias = nn.Parameter(torch.zeros(num_dim, d_token))
        
        # Categorical feature tokenizer: embedding lookup
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(card, d_token) for card in cardinalities
        ])
        
        # [CLS] token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x_num, x_cat):
        # x_num: (B, N_num) -> (B, N_num, d_token)
        num_tokens = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)
        
        # x_cat: (B, N_cat) -> (B, N_cat, d_token)
        cat_tokens = [emb(x_cat[:, i]).unsqueeze(1) for i, emb in enumerate(self.cat_embeddings)]
        cat_tokens = torch.cat(cat_tokens, dim=1) if len(cat_tokens) > 0 else None
        
        # Combine all tokens
        if cat_tokens is not None:
            tokens = torch.cat([num_tokens, cat_tokens], dim=1)
        else:
            tokens = num_tokens
            
        B = tokens.size(0)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        # Sequence: [CLS, tok_1, tok_2, ..., tok_M]
        return torch.cat([cls_tokens, tokens], dim=1)

class FTTransformer(nn.Module):
    def __init__(self, num_dim, cardinalities, d_token=64, n_heads=4, n_layers=3, d_ff=128, dropout=0.10):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_dim, cardinalities, d_token)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_token)
        
        self.head = nn.Sequential(
            nn.Linear(d_token, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x_num, x_cat):
        x = self.tokenizer(x_num, x_cat)
        x = self.transformer(x)
        cls_out = self.norm(x[:, 0]) # Extract [CLS] token representation
        return self.head(cls_out).squeeze(-1)

# -----------------------------------------------------------------------------
# 3. Stratified 5-Fold Training
# -----------------------------------------------------------------------------
print("\n[Step 3/5] Starting 5-Fold GPU Cross-Validation...")

BATCH_SIZE = 1024
EPOCHS = 12
LR = 1e-3

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_preds = np.zeros(N_TRAIN, dtype=np.float32)
test_preds = np.zeros(N_TEST, dtype=np.float32)

fold_aucs = []
fold_praucs = []

class TabularDataset(Dataset):
    def __init__(self, x_num, x_cat, y=None):
        self.x_num = torch.tensor(x_num, dtype=torch.float32)
        self.x_cat = torch.tensor(x_cat, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32) if y is not None else None

    def __len__(self):
        return len(self.x_num)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.x_num[idx], self.x_cat[idx], self.y[idx]
        return self.x_num[idx], self.x_cat[idx]

test_dataset = TabularDataset(X_num_te, X_cat_te)
test_loader = DataLoader(test_dataset, batch_size=2048, shuffle=False)

scaler = torch.cuda.amp.GradScaler()

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_num_tr, y)):
    t_f = time.time()
    
    trn_ds = TabularDataset(X_num_tr[trn_idx], X_cat_tr[trn_idx], y[trn_idx])
    val_ds = TabularDataset(X_num_tr[val_idx], X_cat_tr[val_idx], y[val_idx])
    
    trn_loader = DataLoader(trn_ds, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=2048, shuffle=False, pin_memory=True)
    
    model = FTTransformer(
        num_dim=len(NUM_COLS),
        cardinalities=cardinalities,
        d_token=64,
        n_heads=4,
        n_layers=3,
        d_ff=128,
        dropout=0.10
    ).to(DEV)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    total_steps = EPOCHS * len(trn_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss()
    
    best_auc = 0.0
    best_state = None
    
    for epoch in range(EPOCHS):
        model.train()
        for x_num_b, x_cat_b, y_b in trn_loader:
            x_num_b = x_num_b.to(DEV, non_blocking=True)
            x_cat_b = x_cat_b.to(DEV, non_blocking=True)
            y_b = y_b.to(DEV, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                logits = model(x_num_b, x_cat_b)
                loss = criterion(logits, y_b)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            
        # Validation
        model.eval()
        val_probs = []
        with torch.no_grad():
            for x_num_b, x_cat_b, _ in val_loader:
                x_num_b = x_num_b.to(DEV, non_blocking=True)
                x_cat_b = x_cat_b.to(DEV, non_blocking=True)
                with torch.cuda.amp.autocast():
                    p = torch.sigmoid(model(x_num_b, x_cat_b))
                val_probs.append(p.cpu().numpy())
                
        val_probs = np.concatenate(val_probs)
        ep_auc = roc_auc_score(y[val_idx], val_probs)
        
        if ep_auc > best_auc:
            best_auc = ep_auc
            best_state = copy.deepcopy(model.state_dict())
            
    # Load best checkpoint
    model.load_state_dict(best_state)
    model.eval()
    
    # Store OOF
    val_probs = []
    with torch.no_grad():
        for x_num_b, x_cat_b, _ in val_loader:
            x_num_b = x_num_b.to(DEV, non_blocking=True)
            x_cat_b = x_cat_b.to(DEV, non_blocking=True)
            with torch.cuda.amp.autocast():
                p = torch.sigmoid(model(x_num_b, x_cat_b))
            val_probs.append(p.cpu().numpy())
    val_probs = np.concatenate(val_probs)
    oof_preds[val_idx] = val_probs
    
    f_auc = roc_auc_score(y[val_idx], val_probs)
    f_prauc = average_precision_score(y[val_idx], val_probs)
    fold_aucs.append(f_auc)
    fold_praucs.append(f_prauc)
    
    # Predict test
    fold_test_probs = []
    with torch.no_grad():
        for x_num_b, x_cat_b in test_loader:
            x_num_b = x_num_b.to(DEV, non_blocking=True)
            x_cat_b = x_cat_b.to(DEV, non_blocking=True)
            with torch.cuda.amp.autocast():
                p = torch.sigmoid(model(x_num_b, x_cat_b))
            fold_test_probs.append(p.cpu().numpy())
    test_preds += np.concatenate(fold_test_probs) / 5.0
    
    print(f"  * Fold {fold+1}/5 | Val ROC-AUC: {f_auc:.5f} | PR-AUC: {f_prauc:.5f} | Time: {time.time()-t_f:.1f}s")

overall_auc = roc_auc_score(y, oof_preds)
overall_prauc = average_precision_score(y, oof_preds)
mean_auc = np.mean(fold_aucs)
std_auc = np.std(fold_aucs)

print("\n" + "=" * 90)
print(f"★ FT-TRANSFORMER 5-FOLD OVERALL OOF ROC-AUC: {overall_auc:.5f} (Fold Mean: {mean_auc:.5f} ± {std_auc:.5f})")
print(f"★ FT-TRANSFORMER 5-FOLD OVERALL PR-AUC:      {overall_prauc:.5f}")
print("=" * 90)

# -----------------------------------------------------------------------------
# 4. Calibration & Submissions
# -----------------------------------------------------------------------------
print("\n[Step 4/5] Calibrating Probabilities to 8.27% Portfolio Prior & Saving Deliverables...")

ranks = rankdata(test_preds) / N_TEST
ref_sorted = np.sort(oof_preds)
calibrated_test_preds = np.interp(ranks, np.linspace(0, 1, len(ref_sorted)), ref_sorted)

print(f"  * Raw Test Prob Mean:        {test_preds.mean():.5f}")
print(f"  * Calibrated Test Prob Mean: {calibrated_test_preds.mean():.5f} (Target Prior: ~0.0827)")
print(f"  * Calibrated Min / Max:      {calibrated_test_preds.min():.5f} / {calibrated_test_preds.max():.5f}")

# Save OOF
oof_df = pd.DataFrame({
    'ID': train_ids,
    'true_target': y,
    'oof_pred_raw': oof_preds,
    'oof_pred_calibrated': np.interp(rankdata(oof_preds) / N_TRAIN, np.linspace(0, 1, len(ref_sorted)), ref_sorted)
})
oof_path = os.path.join(RUNS_DIR, f"oof_ft_transformer_gpu_auc_{overall_auc:.5f}.csv")
oof_df.to_csv(oof_path, index=False)
print(f"✓ Saved OOF Predictions: {oof_path}")

# Save Test Submissions
sub_path = os.path.join(SUBS_DIR, f"sub_nn_ft_transformer_gpu_auc_{overall_auc:.5f}.csv")
sub_df = pd.DataFrame({'ID': test_ids, TARGET: calibrated_test_preds})
sub_df.to_csv(sub_path, index=False)
print(f"✓ Saved Submission: {sub_path}")

total_elapsed = time.time() - t_start
print(f"\n★ FT-TRANSFORMER COMPLETED IN {total_elapsed/60:.2f} MINUTES!")
