# Teammate Ensembling Guide & Weight Specification

This document provides the exact ensemble weights, model benchmarks, and blending scripts for our team in the **AIFUL Credit Default Prediction Hackathon**.

---

## 1. Official Ensemble Weights

### Configuration A: Primary Grandmaster Blend (OOF ROC-AUC: `0.75474`)
This configuration blends our three tree architectures trained on the **171 unified feature matrix** (combining our domain features with Harsh's decoded date and flat-balance arrears signals):

| Model Component | Framework & Hardware | 5-Fold OOF ROC-AUC | Optimal Simplex Weight | Component File |
| :--- | :--- | :---: | :---: | :--- |
| **Model 1: LightGBM** | 16 OpenMP threads (Intel Core i7 HX) | `0.75363` | **`0.60` (60%)** | [`submissions/sub_lgb_auc_0.75363.csv`](./submissions/sub_lgb_auc_0.75363.csv) |
| **Model 2: CatBoost** | NVIDIA GeForce RTX 4060 GPU | `0.75243` | **`0.40` (40%)** | [`submissions/sub_cat_auc_0.75243.csv`](./submissions/sub_cat_auc_0.75243.csv) |
| **Model 3: XGBoost** | NVIDIA RTX 4060 GPU (CUDA Hist) | `0.74283` | **`0.00` (0%)** | [`submissions/sub_xgb_auc_0.74283.csv`](./submissions/sub_xgb_auc_0.74283.csv) |

$$\text{Rank Blend} = 0.60 \times \text{Rank}(\text{LightGBM}) + 0.40 \times \text{Rank}(\text{CatBoost})$$

---

### Configuration B: Cross-Branch Super-Ensemble (Expected ROC-AUC: `~0.760+`)
This configuration maximizes model diversity by ensembling our Grandmaster blend with Harsh's model from the `harsh` branch:

| Component | Strategy & Features | Weight | File Path |
| :--- | :--- | :---: | :--- |
| **Component 1** | Grandmaster Blend (171 unified features) | **`0.50` (50%)** | [`submissions/sub_grandmaster_blend_auc_0.75474.csv`](./submissions/sub_grandmaster_blend_auc_0.75474.csv) |
| **Component 2** | Harsh Branch Submission | **`0.50` (50%)** | [`submissions/sub_harsh_baseline.csv`](./submissions/sub_harsh_baseline.csv) |

$$\text{Super Prediction} = 0.50 \times P_{\text{Grandmaster}} + 0.50 \times P_{\text{Harsh}}$$

---

## 2. Machine-Readable Weights File: [`ensemble_weights.json`](./ensemble_weights.json)

For automated pipelines or CI/CD, the weights and validation statistics are stored in JSON:

```json
{
  "competition": "AIFUL Credit Default Prediction Hackathon",
  "target": "24-Month Default Flag",
  "evaluation_metric": "ROC-AUC",
  "ensemble_configurations": {
    "config_1_grandmaster_rank_blend": {
      "model_weights": {
        "LightGBM": 0.60,
        "CatBoost": 0.40,
        "XGBoost": 0.00
      },
      "validation_scores": {
        "oof_roc_auc": 0.75474,
        "oof_pr_auc": 0.36558,
        "oof_log_loss": 0.23924
      }
    },
    "config_2_super_ensemble_x_harsh": {
      "component_weights": {
        "Grandmaster_Blend": 0.50,
        "Harsh_Branch": 0.50
      }
    }
  }
}
```

---

## 3. How to Generate Blends Using [`ensemble_toolkit.py`](./ensemble_toolkit.py)

We built a plug-and-play CLI tool so any teammate can generate submissions in one line:

### Command 1: Generate Configuration A (Grandmaster Rank-Average)
```bash
python3 ensemble_toolkit.py --method rank --output submissions/final_grandmaster_blend.csv
```

### Command 2: Generate Configuration B (Super-Ensemble with Harsh)
```bash
python3 ensemble_toolkit.py --method super-harsh --output submissions/final_super_ensemble.csv
```

### Command 3: Add Your Own Model to the Blend (Custom Weights)
If you trained a new model (e.g., `my_neural_net.csv` or `my_catboost.csv`), you can blend it with our models:
```bash
python3 ensemble_toolkit.py \
  --custom \
  submissions/sub_grandmaster_blend_auc_0.75474.csv:0.40 \
  harsh/submission.csv:0.40 \
  my_new_model.csv:0.20 \
  --output submissions/custom_team_submission.csv
```

---

## 4. Why We Use Rank Averaging for Ensembling

1. **Probability Distortion Immunity:** Different algorithms (e.g. LightGBM vs CatBoost) output probabilities with different shapes and calibrations. Direct linear averaging can pull probabilities towards the model with larger variance.
2. **ROC-AUC Invariance:** Competition evaluation is based purely on rank ordering (ROC-AUC). Converting each model's predictions into uniform rank percentiles $\in [0, 1]$ before weighting preserves pure ordering power and eliminates scale mismatches.

---

## 5. Pre-Submission Checklist

Before submitting any CSV to Kaggle, ensure:
- [x] **Row count:** Exactly `31,330` rows (excluding header).
- [x] **Column names:** Exactly `ID,24-Month Default Flag`.
- [x] **No missing values:** `0` NaNs.
- [x] **ID alignment:** Matches `datasets/sample_submission.csv` sequence.
