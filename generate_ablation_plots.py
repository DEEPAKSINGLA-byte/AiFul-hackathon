import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cbd5e1'
plt.rcParams['axes.linewidth'] = 0.8

plots_dir = Path('eda_plots')
plots_dir.mkdir(parents=True, exist_ok=True)

# 1. Ablation Comparison Bar Chart
res_path = Path('experiment_results.csv')
if res_path.exists():
    df_res = pd.read_csv(res_path)
    
    # Filter key ablations
    key_mask = ~df_res['experiment_name'].str.startswith('Exp 9') | df_res['experiment_name'].isin([
        'Exp 9F: Baseline + Core Triad (1, 2, 3)', 'Exp 9G: Baseline + All Validated Domain FE'
    ])
    df_plot = df_res[key_mask].copy()
    
    fig, ax1 = plt.subplots(figsize=(14, 8), dpi=150)
    
    y_pos = np.arange(len(df_plot))
    names = df_plot['experiment_name'].str.replace('Exp ', 'E').str.replace('Model Comp: ', '')
    
    # Color coding
    colors = []
    for d in df_plot['delta_auc_vs_base']:
        if d > 0.005: colors.append('#10b981') # green
        elif d > 0: colors.append('#3b82f6') # blue
        elif d == 0: colors.append('#64748b') # gray
        else: colors.append('#ef4444') # red
        
    bars = ax1.barh(y_pos, df_plot['oof_roc_auc'], color=colors, height=0.65, alpha=0.9, edgecolor='black', linewidth=0.5)
    
    # Add baseline vertical dashed line
    base_val = df_plot.iloc[0]['oof_roc_auc']
    ax1.axvline(base_val, color='#ef4444', linestyle='--', linewidth=1.5, label=f'Baseline AUC ({base_val:.5f})')
    
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=10, fontweight='medium')
    ax1.invert_yaxis()
    ax1.set_xlim(0.725, 0.748)
    ax1.set_xlabel('5-Fold Out-of-Fold ROC-AUC', fontsize=12, fontweight='bold', labelpad=10)
    ax1.set_title('AIFUL Credit Default: Systematic Feature Engineering & Model Ablation Suite', fontsize=14, fontweight='bold', pad=15)
    
    for i, bar in enumerate(bars):
        auc = df_plot.iloc[i]['oof_roc_auc']
        prauc = df_plot.iloc[i]['oof_pr_auc']
        delta = df_plot.iloc[i]['delta_auc_vs_base']
        sign = '+' if delta > 0 else ''
        txt = f" {auc:.5f} ({sign}{delta:.4f}) | PR: {prauc:.4f}"
        ax1.text(auc + 0.0003, bar.get_y() + bar.get_height()/2.0, txt, va='center', fontsize=9, fontweight='semibold')
        
    ax1.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)
    plt.tight_layout()
    p1 = plots_dir / 'fig15_experiment_ablation_comparison.png'
    plt.savefig(p1, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved {p1}")

# 2. ROC & PR Curves for OOF
oof_path = Path('submissions/oof_predictions_ablation_suite.csv')
if oof_path.exists():
    df_oof = pd.read_csv(oof_path)
    y_true = df_oof['true_target'].values
    
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
    
    models = [
        ('LightGBM (Full FE + Aux)', df_oof['oof_lgb_full'].values, '#2563eb'),
        ('CatBoost (Full FE + Aux)', df_oof['oof_cat'].values, '#8b5cf6'),
        ('XGBoost (Full FE + Aux)', df_oof['oof_xgb'].values, '#f59e0b'),
        ('Grandmaster Rank Blend', df_oof['oof_ensemble_blend'].values, '#10b981')
    ]
    
    for name, preds, col in models:
        fpr, tpr, _ = roc_curve(y_true, preds)
        auc = roc_auc_score(y_true, preds)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {auc:.5f})", color=col, linewidth=2.0)
        
        prec, rec, _ = precision_recall_curve(y_true, preds)
        prauc = average_precision_score(y_true, preds)
        ax_pr.plot(rec, prec, label=f"{name} (PR-AUC = {prauc:.5f})", color=col, linewidth=2.0)
        
    ax_roc.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Chance')
    ax_roc.set_title('Out-of-Fold Receiver Operating Characteristic (ROC)', fontsize=12, fontweight='bold')
    ax_roc.set_xlabel('False Positive Rate', fontsize=11)
    ax_roc.set_ylabel('True Positive Rate', fontsize=11)
    ax_roc.legend(loc='lower right', frameon=True)
    ax_roc.grid(True, linestyle=':', alpha=0.6)
    
    base_rate = y_true.mean()
    ax_pr.axhline(base_rate, color='k', linestyle='--', alpha=0.5, label=f'Baseline Rate ({base_rate:.2%})')
    ax_pr.set_title('Out-of-Fold Precision-Recall (PR) Curves', fontsize=12, fontweight='bold')
    ax_pr.set_xlabel('Recall (Default Coverage)', fontsize=11)
    ax_pr.set_ylabel('Precision (Positive Predictive Value)', fontsize=11)
    ax_pr.legend(loc='upper right', frameon=True)
    ax_pr.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    p2 = plots_dir / 'fig16_roc_and_pr_curves_ablation.png'
    plt.savefig(p2, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved {p2}")

# 3. Probability Calibration and Defaulter Risk Separation
if oof_path.exists():
    from sklearn.calibration import calibration_curve
    fig, (ax_cal, ax_dist) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
    
    p_blend = df_oof['oof_ensemble_blend'].values
    prob_true, prob_pred = calibration_curve(y_true, p_blend, n_bins=10)
    
    ax_cal.plot(prob_pred, prob_true, marker='o', linewidth=2, color='#10b981', label='Calibrated Rank Blend')
    ax_cal.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect Calibration')
    ax_cal.set_title('Reliability Calibration Curve (10 Bins)', fontsize=12, fontweight='bold')
    ax_cal.set_xlabel('Mean Predicted Probability', fontsize=11)
    ax_cal.set_ylabel('Empirical Default Rate', fontsize=11)
    ax_cal.legend(loc='upper left', frameon=True)
    ax_cal.grid(True, linestyle=':', alpha=0.6)
    
    sns.kdeplot(p_blend[y_true == 0], ax=ax_dist, label='Non-Defaulters (Target=0)', color='#3b82f6', fill=True, alpha=0.3, bw_adjust=1.5)
    sns.kdeplot(p_blend[y_true == 1], ax=ax_dist, label='Defaulters (Target=1)', color='#ef4444', fill=True, alpha=0.3, bw_adjust=1.5)
    ax_dist.set_title('Predicted Probability Density by Actual Class', fontsize=12, fontweight='bold')
    ax_dist.set_xlabel('Ensemble Risk Score', fontsize=11)
    ax_dist.set_ylabel('Density', fontsize=11)
    ax_dist.legend(loc='upper right', frameon=True)
    ax_dist.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    p3 = plots_dir / 'fig17_calibration_and_risk_distributions.png'
    plt.savefig(p3, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved {p3}")

print("All diagnostic plots generated successfully!")
