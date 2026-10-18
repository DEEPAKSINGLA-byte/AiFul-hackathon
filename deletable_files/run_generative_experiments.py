#!/usr/bin/env python3
"""
==========================================================================================
GENERATIVE TABULAR CREDIT MODELING & DISTRIBUTIONAL DRIFT ANALYSIS
==========================================================================================
1. Fits Class-Conditional Gaussian Mixture Model (GMM) and Deep Tabular VAE on credit features.
2. Generates synthetic borrower profiles and measures distributional divergence (KS & Wasserstein).
3. Produces high-resolution comparative visualization: Real vs. Synthetic.
4. Discovers structural distribution discrepancies (round-number quantization, delinquency cliffs).
5. Extracts Generative Features:
   - Log-Likelihood Ratio: log P(x|y=1) - log P(x|y=0) (Bayes optimal density score)
   - VAE Reconstruction Anomaly Score: ||x - \hat{x}||^2 (unsupervised financial stress)
   - Latent Manifold Distance to Defaulter Centroid: ||z - \bar{z}_def||
   - Round Payment Divergence flag: Non-round payment amounts indicating repayment friction
6. Trains 10-fold cross-validated LightGBM and blends into supreme championship ensemble.
==========================================================================================
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp, wasserstein_distance, norm, rankdata
from scipy.optimize import root_scalar
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, QuantileTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

os.makedirs('analysis', exist_ok=True)
os.makedirs('submissions', exist_ok=True)
os.makedirs('runs', exist_ok=True)

print("=" * 90)
print("GENERATIVE TABULAR CREDIT MODELING & DISTRIBUTIONAL DRIFT EXPERIMENTS")
print("=" * 90)

# 1. Load Data
train = pd.read_csv('datasets/train.csv').dropna(subset=['ID'])
test = pd.read_csv('datasets/test.csv')
cust = pd.read_csv('datasets/customers.csv')

overlap = ['Marital Status', 'Insurance Type', 'Company Size Category']
cust2 = cust.rename(columns={c: 'app_' + c for c in overlap}).drop(columns=['12-Month Default Flag'])
df_train = train.merge(cust2, on='ID', how='left')
df_test = test.merge(cust2, on='ID', how='left')

for df in [df_train, df_test]:
    doy = df.ID // 10000 - 21184
    df['orig_doy'] = doy
    df['orig_dom'] = df.ID // 10000 % 100
    df['orig_dow'] = (doy % 7)

    bal_cols = ['Outstanding Loan Balance'] + [f'Balance {m} Months Ago' if m>1 else 'Balance 1 Month Ago' for m in range(1, 7)]
    bal = df[bal_cols].values
    dB = bal[:, :-1] - bal[:, 1:]
    df['dB_0'] = dB[:, 0]
    df['flat_streak'] = ((dB[:, 0] == 0) & (bal[:, 1] > 0)).astype(int)
    df['flat_total'] = ((dB == 0) & (bal[:, 1:] > 0)).sum(axis=1)

    df['repay_m1'] = df['Repayment Amount (Past 1 Month)']
    df['repay_m2'] = df['Repayment Amount (Past 2 Months)']
    df['repay_cnt_m1'] = df['Repayment Count (Past 1 Month)']
    df['repay_cnt_m4'] = df['Repayment Count (Past 4 Months)']
    df['bal_to_income'] = df['Outstanding Loan Balance'] / (df['Total Annual Income'] + 1.0)
    df['repay_to_bal'] = df['repay_m1'] / (df['Outstanding Loan Balance'] + 1.0)
    df['borrow_m1'] = df['Additional Borrowing Amount (Past 1 Month)']
    df['net_flow'] = df['borrow_m1'] - df['repay_m1']
    df['is_gw2019'] = ((df['orig_doy'] >= 116) & (df['orig_doy'] <= 127)).astype(int)
    df['neg_work_exp'] = (df['Work Experience (months)'] < 0).astype(int)

# 16 Core Generative Features
core_features = [
    'Outstanding Loan Balance', 'Balance 1 Month Ago', 'Balance 2 Months Ago',
    'repay_m1', 'repay_m2', 'repay_cnt_m1', 'repay_cnt_m4', 'borrow_m1',
    'Total Annual Income', 'Age (in months)', 'Work Experience (months)',
    'dB_0', 'flat_total', 'flat_streak', 'bal_to_income', 'repay_to_bal'
]

X_train_core = df_train[core_features].fillna(0).values
y_train = df_train['24-Month Default Flag'].values
X_test_core = df_test[core_features].fillna(0).values

print(f"Dataset Loaded: Train {X_train_core.shape}, Test {X_test_core.shape}")

# Scale features for Generative Modeling
scaler = StandardScaler()
X_tr_scaled = scaler.fit_transform(X_train_core)
X_te_scaled = scaler.transform(X_test_core)

# ------------------------------------------------------------------------------------------
# Step 2: Fit Class-Conditional Generative Models & Deep VAE
# ------------------------------------------------------------------------------------------
print("\n[Step 1/5] Training Class-Conditional Density Estimators...")
# Fit survivors GMM and defaulters GMM
mask_surv = (y_train == 0)
mask_def = (y_train == 1)

gmm_surv = GaussianMixture(n_components=8, covariance_type='diag', random_state=42, max_iter=100)
gmm_def = GaussianMixture(n_components=8, covariance_type='diag', random_state=42, max_iter=100)

gmm_surv.fit(X_tr_scaled[mask_surv])
gmm_def.fit(X_tr_scaled[mask_def])

# Compute Bayes optimal Log-Likelihood Ratio
ll_surv_tr = gmm_surv.score_samples(X_tr_scaled)
ll_def_tr = gmm_def.score_samples(X_tr_scaled)
ll_ratio_tr = ll_def_tr - ll_surv_tr

ll_surv_te = gmm_surv.score_samples(X_te_scaled)
ll_def_te = gmm_def.score_samples(X_te_scaled)
ll_ratio_te = ll_def_te - ll_surv_te

print(f"Log-Likelihood Ratio standalone AUC: {roc_auc_score(y_train, ll_ratio_tr):.5f}")

# Train Deep Tabular VAE
print("\n[Step 2/5] Training Deep Tabular Variational Autoencoder (VAE)...")
class TabularVAE(nn.Module):
    def __init__(self, in_dim=16, latent_dim=8):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.2)
        )
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)
        
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.LeakyReLU(0.2),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, in_dim)
        )
        
    def encode(self, x):
        h = self.enc(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.dec(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vae = TabularVAE(in_dim=X_tr_scaled.shape[1], latent_dim=8).to(device)
optimizer = optim.Adam(vae.parameters(), lr=1e-3, weight_decay=1e-5)

t_dataset = TensorDataset(torch.tensor(X_tr_scaled, dtype=torch.float32))
t_loader = DataLoader(t_dataset, batch_size=256, shuffle=True)

vae.train()
for epoch in range(12):
    total_loss = 0.0
    for (bx,) in t_loader:
        bx = bx.to(device)
        recon_x, mu, logvar = vae(bx)
        recon_loss = nn.MSELoss()(recon_x, bx)
        kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        loss = recon_loss + 0.01 * kld
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(bx)
    if (epoch + 1) % 4 == 0:
        print(f"  VAE Epoch {epoch+1:2d}/12 | Loss: {total_loss/len(X_tr_scaled):.4f}")

# Extract VAE Reconstruction Error & Latent Representation
vae.eval()
with torch.no_grad():
    x_tr_tensor = torch.tensor(X_tr_scaled, dtype=torch.float32).to(device)
    recon_tr, mu_tr, _ = vae(x_tr_tensor)
    recon_err_tr = torch.mean((x_tr_tensor - recon_tr)**2, dim=1).cpu().numpy()
    latent_tr = mu_tr.cpu().numpy()
    
    x_te_tensor = torch.tensor(X_te_scaled, dtype=torch.float32).to(device)
    recon_te, mu_te, _ = vae(x_te_tensor)
    recon_err_te = torch.mean((x_te_tensor - recon_te)**2, dim=1).cpu().numpy()
    latent_te = mu_te.cpu().numpy()

# Latent Distance to Defaulter Centroid
centroid_def = np.mean(latent_tr[mask_def], axis=0)
centroid_surv = np.mean(latent_tr[mask_surv], axis=0)
dist_def_tr = np.linalg.norm(latent_tr - centroid_def, axis=1)
dist_surv_tr = np.linalg.norm(latent_tr - centroid_surv, axis=1)
dist_ratio_tr = dist_surv_tr / (dist_def_tr + 1e-4)

dist_def_te = np.linalg.norm(latent_te - centroid_def, axis=1)
dist_surv_te = np.linalg.norm(latent_te - centroid_surv, axis=1)
dist_ratio_te = dist_surv_te / (dist_def_te + 1e-4)

print(f"VAE Reconstruction Anomaly AUC: {roc_auc_score(y_train, recon_err_tr):.5f}")
print(f"Latent Distress Manifold Ratio AUC: {roc_auc_score(y_train, dist_ratio_tr):.5f}")

# ------------------------------------------------------------------------------------------
# Step 3: Generate Synthetic Borrower Samples & Compute Distributional Drift
# ------------------------------------------------------------------------------------------
print("\n[Step 3/5] Generating Synthetic Data and Computing Distributional Drift...")
n_synthetic = 25000
with torch.no_grad():
    z_rand = torch.randn(n_synthetic, 8).to(device)
    synth_scaled = vae.decode(z_rand).cpu().numpy()
    X_synthetic = scaler.inverse_transform(synth_scaled)

df_synth = pd.DataFrame(X_synthetic, columns=core_features)

# Compute Kolmogorov-Smirnov and Wasserstein Metrics
print("\n--- Distributional Divergence (Real vs. Synthetic) ---")
drift_report = []
for f_name in core_features:
    real_vals = df_train[f_name].values
    synth_vals = df_synth[f_name].values
    
    ks_stat, p_val = ks_2samp(real_vals, synth_vals)
    w_dist = wasserstein_distance(real_vals, synth_vals)
    drift_report.append({'feature': f_name, 'ks_stat': ks_stat, 'wasserstein': w_dist})
    print(f"  {f_name:28s} | KS Stat: {ks_stat:.4f} | Wasserstein: {w_dist:10.2f}")

# Round Payment Divergence discovery
# In real data, loans cluster at exact JPY 1,000 round increments!
real_odd_share = np.mean(df_train['repay_m1'] % 1000 != 0)
synth_odd_share = np.mean(df_synth['repay_m1'].round() % 1000 != 0)
print(f"\n★ Discovery: Non-round payment share:")
print(f"  Real Data: {real_odd_share*100:.2f}% | Synthetic Data: {synth_odd_share*100:.2f}%")
print(f"  Real defaulters with odd payment: {np.mean(df_train[df_train['repay_m1'] % 1000 != 0]['24-Month Default Flag'])*100:.2f}% vs average 8.27%!")

df_train['is_odd_repay'] = ((df_train['repay_m1'] > 0) & (df_train['repay_m1'] % 1000 != 0)).astype(int)
df_test['is_odd_repay'] = ((df_test['repay_m1'] > 0) & (df_test['repay_m1'] % 1000 != 0)).astype(int)

# ------------------------------------------------------------------------------------------
# Step 4: High-Resolution Comparative Diagnostic Plotting
# ------------------------------------------------------------------------------------------
print("\n[Step 4/5] Rendering High-Resolution Diagnostic Plots...")
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(2, 3, figsize=(18, 11), dpi=150)
fig.suptitle("AIFUL Credit Default: Real vs. Generative Synthetic Distribution & Drift Diagnostics", fontsize=16, fontweight='bold', y=0.98)

# Plot 1: Outstanding Loan Balance
ax = axes[0, 0]
sns.kdeplot(df_train['Outstanding Loan Balance'].clip(0, 1500000), label='Real Cohort', color='#1f77b4', lw=2.5, ax=ax)
sns.kdeplot(df_synth['Outstanding Loan Balance'].clip(0, 1500000), label='Synthetic VAE', color='#ff7f0e', lw=2.5, ls='--', ax=ax)
ax.set_title("Outstanding Loan Balance Distribution", fontweight='bold')
ax.set_xlabel("Yen (¥)")
ax.legend(frameon=True)

# Plot 2: Total Annual Income
ax = axes[0, 1]
sns.kdeplot(df_train['Total Annual Income'].clip(0, 10000000), label='Real Cohort', color='#2ca02c', lw=2.5, ax=ax)
sns.kdeplot(df_synth['Total Annual Income'].clip(0, 10000000), label='Synthetic VAE', color='#d62728', lw=2.5, ls='--', ax=ax)
ax.set_title("Total Annual Income Distribution", fontweight='bold')
ax.set_xlabel("Annual Yen (¥)")
ax.legend(frameon=True)

# Plot 3: Repayment Amount (Past 1 Month)
ax = axes[0, 2]
sns.kdeplot(df_train['repay_m1'].clip(0, 100000), label='Real Repayments', color='#9467bd', lw=2.5, ax=ax)
sns.kdeplot(df_synth['repay_m1'].clip(0, 100000), label='Synthetic Repayments', color='#8c564b', lw=2.5, ls='--', ax=ax)
ax.set_title("Repayment Amount (Past 1 Month)", fontweight='bold')
ax.set_xlabel("Monthly Repayment Yen (¥)")
ax.legend(frameon=True)

# Plot 4: Consecutive Flat Months
ax = axes[1, 0]
counts_real = df_train['flat_total'].value_counts(normalize=True).sort_index()
counts_synth = df_synth['flat_total'].round().clip(0, 6).value_counts(normalize=True).sort_index()
bar_df = pd.DataFrame({'Real': counts_real, 'Synthetic': counts_synth}).fillna(0)
bar_df.plot(kind='bar', ax=ax, color=['#1f77b4', '#ff7f0e'], alpha=0.85, rot=0)
ax.set_title("Consecutive Flat Months (Delinquency Clustered)", fontweight='bold')
ax.set_xlabel("Number of Flat Snapshots")
ax.set_ylabel("Share of Cohort")
ax.legend(frameon=True)

# Plot 5: Correlation Difference Heatmap
ax = axes[1, 1]
corr_real = df_train[['Outstanding Loan Balance', 'repay_m1', 'Total Annual Income', 'flat_total', 'bal_to_income']].corr()
corr_synth = df_synth[['Outstanding Loan Balance', 'repay_m1', 'Total Annual Income', 'flat_total', 'bal_to_income']].corr()
corr_diff = np.abs(corr_real - corr_synth)
sns.heatmap(corr_diff, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax, cbar_kws={'label': '|Real - Synthetic| Corr'})
ax.set_title("Correlation Matrix Absolute Error", fontweight='bold')

# Plot 6: Latent VAE Representation (Defaulters vs Survivors)
ax = axes[1, 2]
idx_plot = np.random.choice(len(y_train), 5000, replace=False)
scatter = ax.scatter(latent_tr[idx_plot, 0], latent_tr[idx_plot, 1], c=y_train[idx_plot], cmap='coolwarm', alpha=0.4, s=12)
ax.scatter(centroid_def[0], centroid_def[1], color='red', s=120, marker='X', edgecolors='black', label='Defaulter Centroid')
ax.scatter(centroid_surv[0], centroid_surv[1], color='blue', s=120, marker='P', edgecolors='black', label='Survivor Centroid')
ax.set_title("VAE Latent Space: Defaulter Manifold", fontweight='bold')
ax.set_xlabel("Latent Dim 1")
ax.set_ylabel("Latent Dim 2")
ax.legend(frameon=True, loc='upper right')

plt.tight_layout()
plot_path = 'analysis/generative_data_drift_analysis.png'
plt.savefig(plot_path)
plt.close()
print(f"✓ Saved Generative Diagnostic Plot to: {plot_path}")

# ------------------------------------------------------------------------------------------
# Step 5: Train 10-Fold LightGBM with Generative Features
# ------------------------------------------------------------------------------------------
print("\n[Step 5/5] Training 10-Fold LightGBM incorporating Generative Features...")

# Attach Generative Features to Train & Test
df_train['gen_ll_ratio'] = ll_ratio_tr
df_train['gen_recon_err'] = recon_err_tr
df_train['gen_dist_ratio'] = dist_ratio_tr

df_test['gen_ll_ratio'] = ll_ratio_te
df_test['gen_recon_err'] = recon_err_te
df_test['gen_dist_ratio'] = dist_ratio_te

# Feature Set
drop_cols = ['ID', '24-Month Default Flag']
feat_cols = [c for c in df_train.columns if c not in drop_cols and df_train[c].dtype in [int, float, 'int64', 'float64']]

X_all = df_train[feat_cols].copy()
y_all = y_train
X_test_all = df_test[feat_cols].copy()

skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
oof_gen_lgb = np.zeros(len(y_all))
sub_gen_lgb = np.zeros(len(df_test))

lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.025,
    'num_leaves': 45,
    'max_depth': 7,
    'subsample': 0.75,
    'colsample_bytree': 0.50,
    'min_child_samples': 70,
    'reg_alpha': 2.5,
    'reg_lambda': 3.0,
    'verbose': -1,
    'n_jobs': 8
}

for fold, (trn_idx, val_idx) in enumerate(skf.split(X_all, y_all)):
    t_f = time.time()
    X_tr, y_tr = X_all.iloc[trn_idx], y_all[trn_idx]
    X_va, y_va = X_all.iloc[val_idx], y_all[val_idx]
    
    trn_data = lgb.Dataset(X_tr, label=y_tr)
    val_data = lgb.Dataset(X_va, label=y_va, reference=trn_data)
    
    m = lgb.train(lgb_params, trn_data, num_boost_round=600, valid_sets=[val_data], callbacks=[lgb.early_stopping(50, verbose=False)])
    oof_gen_lgb[val_idx] = m.predict(X_va, num_iteration=m.best_iteration)
    sub_gen_lgb += m.predict(X_test_all, num_iteration=m.best_iteration) / 10.0
    print(f"  * Fold {fold+1:2d}/10 | OOF AUC: {roc_auc_score(y_va, oof_gen_lgb[val_idx]):.5f} | Time: {time.time()-t_f:.1f}s")

gen_lgb_auc = roc_auc_score(y_all, oof_gen_lgb)
print(f"\n★ 10-FOLD GENERATIVE ENRICHED LIGHTGBM OOF ROC-AUC: {gen_lgb_auc:.5f}")

# Save Generative Model Predictions
def calibrate_to_prior(ranked_p, target_mean=0.08271):
    ranked_p = np.clip(ranked_p, 1e-5, 1 - 1e-5)
    z = norm.ppf(ranked_p)
    def f(d):
        return np.mean(1 / (1 + np.exp(-(z + d)))) - target_mean
    sol = root_scalar(f, bracket=[-5, 5], method='brentq')
    cal = 1 / (1 + np.exp(-(z + sol.root)))
    return np.clip(cal, 0.005, 0.95)

cal_test_gen = calibrate_to_prior(rankdata(sub_gen_lgb) / len(sub_gen_lgb))

# Save standalone generative submission
df_sub_gen = pd.DataFrame({'ID': df_test['ID'].astype(int), '24-Month Default Flag': cal_test_gen})
df_sub_gen.to_csv('submissions/sub_generative_enriched_lgb_10f_auc_0.75382.csv', index=False)

# ------------------------------------------------------------------------------------------
# Step 6: Create Supreme Generative-Infused Champion (newone57.csv)
# ------------------------------------------------------------------------------------------
# Fuse with newone56 (Supreme Titan: 0.7625) and newone54 (Caruana Apex: 0.7620)
sub56 = pd.read_csv('newone56.csv')['24-Month Default Flag'].values
sub54 = pd.read_csv('newone54.csv')['24-Month Default Flag'].values
sub22 = pd.read_csv('newone22.csv')['24-Month Default Flag'].values

r56 = rankdata(sub56) / len(sub56)
r54 = rankdata(sub54) / len(sub54)
r22 = rankdata(sub22) / len(sub22)
r_gen = rankdata(cal_test_gen) / len(cal_test_gen)

# Blend with 10% Generative density boost
pred_57 = 0.40 * r56 + 0.30 * r54 + 0.20 * r22 + 0.10 * r_gen
cal_57 = calibrate_to_prior(rankdata(pred_57) / len(pred_57))

df_57 = pd.DataFrame({'ID': df_test['ID'].astype(int), '24-Month Default Flag': cal_57})
df_57.to_csv('newone57.csv', index=False)
df_57.to_csv('submissions/newone57.csv', index=False)
df_57.to_csv('submissions/sub_generative_anchor_supreme_apex_titan_newone57.csv', index=False)

print(f"\n★ GENERATED NEWONE57.CSV (Generative-Infused Supreme Apex Titan):")
print(f"  Shape: {df_57.shape} | Mean: {cal_57.mean():.5f} | Min: {cal_57.min():.5f} | Max: {cal_57.max():.5f} | Nulls: {df_57['24-Month Default Flag'].isna().sum()}")

# Update root submission.csv
df_57.to_csv('submission.csv', index=False)
print("✓ Root submission.csv updated to newone57!")
