"""
=====================================================================================
AIFUL CREDIT DEFAULT: EXPERIMENT A - BIVARIATE HEATMAPS & CONFIDENCE INTERVALS
Generates 4 high-resolution annotated heatmaps with:
- Default rate (%)
- Sample count (N)
- 95% Wilson Score Confidence Interval [low, high]
=====================================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "datasets") if os.path.exists(os.path.join(BASE_DIR, "datasets")) else os.path.join(BASE_DIR, "data")
ARTIFACT_DIR = "/home/deepak/.gemini/antigravity-ide/brain/a7022082-224c-4f2b-a18c-772adf6764c0"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

TARGET = '24-Month Default Flag'

# Load clean train data
tr = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
tr = tr[tr['ID'].notna() & (tr['ID'] > 0) & tr[TARGET].notna()].reset_index(drop=True)
y = tr[TARGET].values.astype(int)

# Extract monthly repayments
RA_COLS = [f'Repayment Amount (Past {m} Month{"s" if m > 1 else ""})' for m in range(1, 7)]
c = tr[RA_COLS].to_numpy(float)
ra = np.column_stack([c[:, 0], c[:, 1:] - c[:, :-1]])

bal1 = tr['Balance 1 Month Ago'].values.astype(float)
bal2 = tr['Balance 2 Months Ago'].values.astype(float)
inc = tr['Total Annual Income'].values.astype(float)

def wilson_ci(k, n, confidence=0.95):
    """Computes exact Wilson score confidence interval for binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    z = stats.norm.ppf(1 - (1 - confidence) / 2)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)

# Setup figure with 4 subplots
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(2, 2, figsize=(18, 14), dpi=150)
fig.suptitle('AIFUL Credit Risk: Experiment A — Bivariate Repayment Deterioration Heatmaps\n(Annotated with Default Rate %, Sample Count N, and 95% Wilson Confidence Intervals)',
             fontsize=16, fontweight='bold', y=0.98)

# -------------------------------------------------------------
# Pair 1: Repayment-to-Balance Ratio x Outstanding Balance
# -------------------------------------------------------------
valid1 = (bal1 > 0)
b1_val = bal1[valid1]
r_to_b = ra[valid1, 0] / b1_val
y1 = y[valid1]

b_bins = pd.qcut(b1_val, 4, labels=['Q1 Low (≤140k)', 'Q2 MedLow (140-300k)', 'Q3 MedHigh (300-500k)', 'Q4 High (>500k)'])
rb_bins = pd.qcut(r_to_b, 4, labels=['Q1 Low (≤2.5%)', 'Q2 MedLow (2.5-4%)', 'Q3 MedHigh (4-8%)', 'Q4 High (>8%)'])

grid1_rate = np.zeros((4, 4))
grid1_text = np.empty((4, 4), dtype=object)

for i, b_lbl in enumerate(b_bins.categories):
    for j, rb_lbl in enumerate(rb_bins.categories):
        mask = (b_bins == b_lbl) & (rb_bins == rb_lbl)
        n = mask.sum()
        k = y1[mask].sum()
        rate = k / n if n > 0 else 0
        ci_l, ci_u = wilson_ci(k, n)
        grid1_rate[i, j] = rate * 100
        grid1_text[i, j] = f"{rate*100:.1f}%\nN={n:,}\n[{ci_l*100:.1f}%, {ci_u*100:.1f}%]"

sns.heatmap(grid1_rate, annot=grid1_text, fmt='', cmap='YlOrRd', ax=axes[0, 0], cbar_kws={'label': 'Default Rate (%)'},
            xticklabels=rb_bins.categories, yticklabels=b_bins.categories)
axes[0, 0].set_title('1. Repayment-to-Balance Ratio × Outstanding Balance', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Repayment-to-Balance Ratio (Month 1)', fontweight='semibold')
axes[0, 0].set_ylabel('Outstanding Balance Bracket', fontweight='semibold')

# -------------------------------------------------------------
# Pair 2: repay_dropped_to_zero x Balance Change
# -------------------------------------------------------------
r_hist = np.mean(ra[:, 1:], axis=1)
repay_zero = (ra[:, 0] == 0) & (r_hist > 0)
bal_diff = bal1 - bal2
bal_chg_type = pd.Series(np.select([bal_diff > 1000, bal_diff < -1000], ['Rising (>1k)', 'Falling (<-1k)'], default='Flat ([-1k, +1k])'), index=tr.index)
zero_lbl = pd.Series(np.where(repay_zero, 'Zero Repayment', 'Active Repayment'), index=tr.index)

z_cats = ['Active Repayment', 'Zero Repayment']
chg_cats = ['Falling (<-1k)', 'Flat ([-1k, +1k])', 'Rising (>1k)']

grid2_rate = np.zeros((2, 3))
grid2_text = np.empty((2, 3), dtype=object)

for i, z_c in enumerate(z_cats):
    for j, c_c in enumerate(chg_cats):
        mask = (zero_lbl == z_c) & (bal_chg_type == c_c)
        n = mask.sum()
        k = y[mask].sum()
        rate = k / n if n > 0 else 0
        ci_l, ci_u = wilson_ci(k, n)
        grid2_rate[i, j] = rate * 100
        grid2_text[i, j] = f"{rate*100:.1f}%\nN={n:,}\n[{ci_l*100:.1f}%, {ci_u*100:.1f}%]"

sns.heatmap(grid2_rate, annot=grid2_text, fmt='', cmap='YlOrRd', ax=axes[0, 1], cbar_kws={'label': 'Default Rate (%)'},
            xticklabels=chg_cats, yticklabels=z_cats)
axes[0, 1].set_title('2. repay_dropped_to_zero × Balance Change Trajectory', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Balance Change (M1 vs M2)', fontweight='semibold')
axes[0, 1].set_ylabel('Recent Repayment Status', fontweight='semibold')

# -------------------------------------------------------------
# Pair 3: repay_ratio_m1_to_hist x DTI
# -------------------------------------------------------------
valid3 = (inc > 0) & (r_hist > 0)
dti_val = bal1[valid3] / inc[valid3]
r_ratio_val = ra[valid3, 0] / r_hist[valid3]
y3 = y[valid3]

dti_bins = pd.qcut(dti_val, 4, labels=['Q1 Low (≤0.04)', 'Q2 MedLow (0.04-0.09)', 'Q3 MedHigh (0.09-0.16)', 'Q4 High (>0.16)'])
rr_bins = pd.qcut(r_ratio_val, 4, labels=['Q1 Sharp Drop (≤0.8)', 'Q2 Moderate Drop (0.8-1.0)', 'Q3 Stable (1.0-1.1)', 'Q4 Growing (>1.1)'])

grid3_rate = np.zeros((4, 4))
grid3_text = np.empty((4, 4), dtype=object)

for i, d_lbl in enumerate(dti_bins.categories):
    for j, r_lbl in enumerate(rr_bins.categories):
        mask = (dti_bins == d_lbl) & (rr_bins == r_lbl)
        n = mask.sum()
        k = y3[mask].sum()
        rate = k / n if n > 0 else 0
        ci_l, ci_u = wilson_ci(k, n)
        grid3_rate[i, j] = rate * 100
        grid3_text[i, j] = f"{rate*100:.1f}%\nN={n:,}\n[{ci_l*100:.1f}%, {ci_u*100:.1f}%]"

sns.heatmap(grid3_rate, annot=grid3_text, fmt='', cmap='YlOrRd', ax=axes[1, 0], cbar_kws={'label': 'Default Rate (%)'},
            xticklabels=rr_bins.categories, yticklabels=dti_bins.categories)
axes[1, 0].set_title('3. repay_ratio_m1_to_hist × Debt-to-Income (DTI)', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Repayment Ratio to Personal History (M1 / Mean M2..M6)', fontweight='semibold')
axes[1, 0].set_ylabel('Debt-to-Income (DTI)', fontweight='semibold')

# -------------------------------------------------------------
# Pair 4: repay_volatility_cv x Average Repayment
# -------------------------------------------------------------
valid4 = (r_hist > 0)
mean_r_val = np.mean(ra[valid4], axis=1)
std_r_val = np.std(ra[valid4], axis=1)
cv_r_val = std_r_val / np.where(mean_r_val > 0, mean_r_val, 1.0)
y4 = y[valid4]

mean_bins = pd.qcut(mean_r_val, 4, labels=['Q1 Low (≤8k)', 'Q2 MedLow (8-13k)', 'Q3 MedHigh (13-23k)', 'Q4 High (>23k)'])
cv_bins = pd.qcut(cv_r_val, 4, labels=['Q1 Stable (≤0.25)', 'Q2 Moderate (0.25-0.45)', 'Q3 Elevated (0.45-0.75)', 'Q4 Highly Volatile (>0.75)'])

grid4_rate = np.zeros((4, 4))
grid4_text = np.empty((4, 4), dtype=object)

for i, m_lbl in enumerate(mean_bins.categories):
    for j, c_lbl in enumerate(cv_bins.categories):
        mask = (mean_bins == m_lbl) & (cv_bins == c_lbl)
        n = mask.sum()
        k = y4[mask].sum()
        rate = k / n if n > 0 else 0
        ci_l, ci_u = wilson_ci(k, n)
        grid4_rate[i, j] = rate * 100
        grid4_text[i, j] = f"{rate*100:.1f}%\nN={n:,}\n[{ci_l*100:.1f}%, {ci_u*100:.1f}%]"

sns.heatmap(grid4_rate, annot=grid4_text, fmt='', cmap='YlOrRd', ax=axes[1, 1], cbar_kws={'label': 'Default Rate (%)'},
            xticklabels=cv_bins.categories, yticklabels=mean_bins.categories)
axes[1, 1].set_title('4. repay_volatility_cv × Average Repayment Size', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Repayment Volatility CV (Std / Mean)', fontweight='semibold')
axes[1, 1].set_ylabel('Average Repayment Size (JPY)', fontweight='semibold')

plt.tight_layout(rect=[0, 0, 1, 0.95])
out_plot_path = os.path.join(ARTIFACT_DIR, "experiment_a_bivariate_heatmaps.png")
plt.savefig(out_plot_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"✓ Saved high-resolution annotated heatmaps: {out_plot_path}")
