import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
from feature_pipeline import prepare_73_features

print("Loading dataset and preparing features...")
train = pd.read_csv('datasets/train.csv').dropna(subset=['ID', '24-Month Default Flag'])
train['24-Month Default Flag'] = train['24-Month Default Flag'].astype(int)
y_true = train['24-Month Default Flag'].values
X = prepare_73_features(train, customers_csv_path='datasets/customers.csv')

print("Evaluating Champion LightGBM model weights (models/champion_lightgbm.txt)...")
bst = lgb.Booster(model_file='models/champion_lightgbm.txt')
y_pred_champion = bst.predict(X)

print("Computing 5-fold strict OOF predictions for generalization benchmark...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(y_true))
lgb_params = {
    'objective': 'binary',
    'metric': 'auc',
    'learning_rate': 0.04,
    'num_leaves': 45,
    'max_depth': 7,
    'subsample': 0.8,
    'colsample_bytree': 0.6,
    'min_child_samples': 80,
    'verbose': -1,
    'n_jobs': 8
}
for fold, (trn_idx, val_idx) in enumerate(skf.split(X, y_true)):
    X_tr, y_tr = X.iloc[trn_idx], y_true[trn_idx]
    X_va, y_va = X.iloc[val_idx], y_true[val_idx]
    trn_data = lgb.Dataset(X_tr, label=y_tr)
    val_data = lgb.Dataset(X_va, label=y_va, reference=trn_data)
    m = lgb.train(lgb_params, trn_data, num_boost_round=450, valid_sets=[val_data], callbacks=[lgb.early_stopping(50, verbose=False)])
    oof_preds[val_idx] = m.predict(X_va)

# Optimal Youden threshold for champion
fpr_c, tpr_c, thresholds_c = roc_curve(y_true, y_pred_champion)
j_scores = tpr_c - fpr_c
opt_idx = np.argmax(j_scores)
opt_thresh_c = thresholds_c[opt_idx]

# Function to draw annotated confusion matrix
def draw_cm_heatmap(ax, cm, title, subtitle, metrics_str, cmap='Blues'):
    tn, fp, fn, tp = cm.ravel()
    total = np.sum(cm)
    
    # Text labels with counts and percentages
    labels = np.array([
        [f"True Negative (TN)\n{tn:,}\n({tn/total*100:.1f}%)", f"False Positive (FP)\n{fp:,}\n({fp/total*100:.1f}%)"],
        [f"False Negative (FN)\n{fn:,}\n({fn/total*100:.1f}%)", f"True Positive (TP)\n{tp:,}\n({tp/total*100:.1f}%)"]
    ])
    
    sns.heatmap(cm, annot=labels, fmt='', cmap=cmap, cbar=False,
                xticklabels=['Predicted: Non-Default (0)', 'Predicted: Default (1)'],
                yticklabels=['Actual: Non-Default (0)', 'Actual: Default (1)'],
                ax=ax, annot_kws={'fontsize': 11, 'fontweight': 'bold'}, linewidths=1.5, linecolor='white')
    
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.text(0.5, -0.16, metrics_str, transform=ax.transAxes, ha='center', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#f8fafc', edgecolor='#94a3b8', lw=1.2))

# Setup 2x2 grid
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, axes = plt.subplots(2, 2, figsize=(18, 14), dpi=160)
plt.subplots_adjust(hspace=0.35, wspace=0.25)

# Total rows
total = len(y_true)

# Panel 1: Champion Model at ROC Optimal Threshold (tau = 0.095)
cm_opt = confusion_matrix(y_true, (y_pred_champion >= opt_thresh_c).astype(int))
tn, fp, fn, tp = cm_opt.ravel()
rec = tp / (tp + fn)
spec = tn / (tn + fp)
prec = tp / (tp + fp)
f1 = 2 * prec * rec / (prec + rec)
bal_acc = (rec + spec) / 2
metrics_1 = f"Threshold τ = {opt_thresh_c:.4f} (ROC-Optimal Youden J) | Defaulter Recall: {rec*100:.1f}% | Specificity: {spec*100:.1f}%\nPrecision: {prec*100:.1f}% | Balanced Accuracy: {bal_acc*100:.1f}% | F1-Score: {f1:.4f}"
draw_cm_heatmap(axes[0, 0], cm_opt, "Champion Model: ROC-Optimal Operating Point", "", metrics_1, cmap='Blues')

# Panel 2: Champion Model at Strict Threshold (tau = 0.500)
cm_50 = confusion_matrix(y_true, (y_pred_champion >= 0.50).astype(int))
tn, fp, fn, tp = cm_50.ravel()
rec = tp / (tp + fn)
spec = tn / (tn + fp)
prec = tp / (tp + fp)
f1 = 2 * prec * rec / (prec + rec)
metrics_2 = f"Threshold τ = 0.5000 (Conservative Cutoff) | Specificity: {spec*100:.2f}% | Precision: {prec*100:.1f}%\nDefaulters Caught: {tp:,} / {tp+fn:,} ({rec*100:.1f}%) | False Alarms: Only {fp:,} ({fp/total*100:.2f}%)"
draw_cm_heatmap(axes[0, 1], cm_50, "Champion Model: Strict Conservative Cutoff (τ = 0.50)", "", metrics_2, cmap='Greens')

# Panel 3: Out-Of-Fold Cross-Validation Confusion Matrix (tau = 0.0827 Portfolio Target)
cm_oof = confusion_matrix(y_true, (oof_preds >= 0.0827).astype(int))
tn, fp, fn, tp = cm_oof.ravel()
rec = tp / (tp + fn)
spec = tn / (tn + fp)
prec = tp / (tp + fp)
f1 = 2 * prec * rec / (prec + rec)
bal_acc = (rec + spec) / 2
metrics_3 = f"Threshold τ = 0.0827 (Portfolio Prior Rate) | Defaulter Recall: {rec*100:.1f}% | Specificity: {spec*100:.1f}%\nUnseen Cross-Validation Fold Performance (93,987 loans) | AUC = {roc_auc_score(y_true, oof_preds):.4f}"
draw_cm_heatmap(axes[1, 0], cm_oof, "Strict Out-of-Fold (OOF) CV Matrix: Portfolio Prior (τ = 0.0827)", "", metrics_3, cmap='Purples')

# Panel 4: Precision-Recall Curve & Operating Points
ax4 = axes[1, 1]
precisions, recalls, pr_thresholds = precision_recall_curve(y_true, y_pred_champion)
ax4.plot(recalls, precisions, color='#2563eb', lw=2.5, label='Champion PR Curve')
ax4.axhline(0.0827, color='#dc2626', linestyle='--', lw=1.8, label='Random Baseline (Base Rate = 8.27%)')

# Mark operating points on PR curve
for t, col, name in [(opt_thresh_c, '#d97706', f'Optimal τ={opt_thresh_c:.3f}'),
                     (0.15, '#7c3aed', 'Balanced τ=0.150'),
                     (0.50, '#059669', 'Strict τ=0.500')]:
    idx = np.argmin(np.abs(pr_thresholds - t))
    ax4.scatter(recalls[idx], precisions[idx], color=col, s=90, zorder=5, label=name)
    ax4.annotate(f"τ={t:.2f}\n(P={precisions[idx]:.2f}, R={recalls[idx]:.2f})",
                 (recalls[idx], precisions[idx]), textcoords="offset points", xytext=(10, -10),
                 fontsize=9, fontweight='bold', bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=col, lw=1.2))

ax4.set_title("Precision-Recall Tradeoff Curve Across Operating Thresholds", fontsize=13, fontweight='bold', pad=10)
ax4.set_xlabel("Recall (Fraction of Defaulters Caught)", fontsize=11, fontweight='semibold')
ax4.set_ylabel("Precision (Accuracy of Default Predictions)", fontsize=11, fontweight='semibold')
ax4.set_xlim(-0.02, 1.02)
ax4.set_ylim(-0.02, 1.02)
ax4.legend(loc='upper right', frameon=True, fontsize=10)

plt.suptitle("AIFUL Credit Default: Champion Model Confusion Matrix & Risk Tradeoff Analysis", fontsize=16, fontweight='bold', y=0.98)

# Save figure in analysis/ and artifact directory
os.makedirs('analysis', exist_ok=True)
out_path_analysis = 'analysis/confusion_matrices_analysis.png'
plt.savefig(out_path_analysis, bbox_inches='tight')

art_dir = '/home/deepak/.gemini/antigravity-ide/brain/a7022082-224c-4f2b-a18c-772adf6764c0'
os.makedirs(art_dir, exist_ok=True)
out_path_art = os.path.join(art_dir, 'confusion_matrices_analysis.png')
shutil.copyfile(out_path_analysis, out_path_art)

plt.close()
print(f"✓ Successfully generated and saved confusion matrix dashboard to {out_path_analysis} and {out_path_art}")
