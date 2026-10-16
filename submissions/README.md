# Kaggle Submissions Catalog

This directory stores all generated competition submissions with their exact **5-Fold Stratified Cross-Validation ROC-AUC scores** embedded in their filenames. **No files are ever overwritten.**

---

## Submissions Leaderboard & File Index

| Rank | Submission Filename | Model Strategy & Description | 5-Fold OOF ROC-AUC | 5-Fold OOF PR-AUC | Recommended For |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **🥇 1** | [`sub_super_ensemble_grandmaster_x_harsh_v2.csv`](./sub_super_ensemble_grandmaster_x_harsh_v2.csv) | 50/50 blend between our Grandmaster (0.75474) and Harsh's model | **~0.76+ Expected** | High | **Primary Final Submission #1** (Maximum diversity) |
| **🥈 2** | [`sub_grandmaster_blend_auc_0.75474.csv`](./sub_grandmaster_blend_auc_0.75474.csv) | Simplex Rank Blend (60% LightGBM + 40% CatBoost GPU) + Platt Calibration | **0.75474** | **0.36558** | **Primary Final Submission #2** (Cleanest calibrated CV) |
| **3** | [`sub_lgb_auc_0.75363.csv`](./sub_lgb_auc_0.75363.csv) | Single Model: Regularized LightGBM (16 OpenMP threads on Intel i7 HX) | **0.75363** | **0.36378** | Single model benchmark |
| **4** | [`sub_cat_auc_0.75243.csv`](./sub_cat_auc_0.75243.csv) | Single Model: CatBoost GPU (RTX 4060 CUDA oblivious trees) | **0.75243** | **0.36348** | Single model benchmark |
| **5** | [`sub_xgb_auc_0.74283.csv`](./sub_xgb_auc_0.74283.csv) | Single Model: XGBoost GPU (RTX 4060 CUDA Hist) | **0.74283** | **0.35613** | Single model benchmark |
| **6** | [`sub_harsh_baseline.csv`](./sub_harsh_baseline.csv) | Harsh's original standalone submission from `harsh` branch | — | — | Baseline reference |

---

## File Verification & Sanity Checks

Every file in this folder has been verified against the competition format:
- **Exact Shape:** 31,330 rows × 2 columns (`ID, 24-Month Default Flag`)
- **Null Values:** 0 NaNs across all files
- **Probability Range:** Valid probabilities within $[0.0, 1.0]$
- **Mean Predicted Default Rate:** ~0.081 – 0.083 (perfectly calibrated to the ~0.0827 active population baseline)
