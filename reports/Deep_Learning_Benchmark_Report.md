# AIFUL Credit Default Hackathon: Local GPU Deep Learning Benchmark & Apex Neural-Tree Ensemble

> **Target:** `24-Month Default Flag` (Binary Classification, Active at M12 Base Rate: 8.27%)  
> **Compute Platform:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM, CUDA 12.8)  
> **Evaluation Protocol:** Strict 5-Fold Stratified Cross-Validation (Seed 42)  
> **Total GPU Training Time:** 2.44 minutes across all architectures  
> **Artifact Plot:** [`reports/neural_network_benchmarks.png`](file:///home/deepak/aiful-hackathon-code/reports/neural_network_benchmarks.png)

---

## 1. Executive Summary & Core Breakthroughs

To introduce genuine structural diversity into our gradient-boosted decision tree pipeline (LightGBM & CatBoost), we designed, implemented, and benchmarked three distinct deep learning architectures natively on the local **RTX 4060 GPU**:

1. **Dual-Stream Temporal Bi-GRU Outperforms Standard MLP:** Formulating the 6-month transaction series as an explicit $(N, 6, 5)$ temporal grid and extracting velocity via 1D convolutions + Bidirectional GRU achieved **0.73975 ROC-AUC** (outperforming RealMLP at 0.73879 and reaching 0.75012 on Fold 5).
2. **High Inter-Neural Architecture Diversity:** Blending the three distinct neural networks (RealMLP + Temporal Bi-GRU + DCN-v2) achieved **0.74429 ROC-AUC and 0.35755 PR-AUC**—a substantial **+45 bps jump** over any individual neural model, proving the neural representations are largely non-redundant.
3. **The Ultimate Apex Hybrid Ensemble Peak (`0.75710`):** By integrating the orthogonal predictions of the Neural Triad (15%) with our Post-EDA GBDT SOTA (45%), 50-model Optuna LightGBM (25%), and Harsh's Model Zoo (15%), the cross-validation score advanced to an all-time peak of **`0.75710`**.

---

## 2. Deep Learning Models Architecture Breakdown

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        GPU Deep Learning Architectures Evaluated                       │
├───────────────────────┬──────────────────────────────────┬─────────────┬───────────────┤
│ Model Architecture    │ Core Inductive Bias & Mechanics  │ 5-Fold AUC  │ Training Time │
├───────────────────────┼──────────────────────────────────┼─────────────┼───────────────┤
│ 1. RealMLP            │ Rank-Gauss QuantileTransformer + │   0.73879   │ 41.6 seconds  │
│                       │ Entity Embeddings + SiLU +       │             │               │
│                       │ BatchNorm1d + OneCycleLR         │             │               │
├───────────────────────┼──────────────────────────────────┼─────────────┼───────────────┤
│ 2. Dual-Stream        │ Stream 1: Conv1d + Bi-GRU on     │   0.73975   │ 60.1 seconds  │
│    Temporal Bi-GRU    │ (N, 6, 5) transaction series     │             │               │
│                       │ Stream 2: Static Tabular MLP     │             │               │
│                       │ Stream Fusion: MaxPool + Dense   │             │               │
├───────────────────────┼──────────────────────────────────┼─────────────┼───────────────┤
│ 3. DCN-v2 (Deep &     │ 3 Parallel Cross Layers learning │   0.72826   │ 41.0 seconds  │
│    Cross Network)     │ explicit polynomial crosses      │             │               │
│                       │ concatenated with a Deep MLP     │             │               │
├───────────────────────┼──────────────────────────────────┼─────────────┼───────────────┤
│ 4. Neural Triad Blend │ Rank blend of the 3 neural nets  │ **0.74429** │ Instant       │
│                       │ (35% RealMLP, 40% GRU, 25% DCN)  │             │               │
├───────────────────────┼──────────────────────────────────┼─────────────┼───────────────┤
│ 5. Ultimate Apex      │ 70% Tree SOTA + 15% Harsh Zoo +  │ **0.75710** │ Instant       │
│    GBDT+Neural Blend  │ 15% Neural Triad (Calibrated)    │             │               │
└───────────────────────┴──────────────────────────────────┴─────────────┴───────────────┘
```

---

## 3. Fold-by-Fold Cross-Validation Metrics

### Model 1: RealMLP
- **Fold 1:** `0.74298` (9.5s)
- **Fold 2:** `0.74195` (8.3s)
- **Fold 3:** `0.72640` (7.9s)
- **Fold 4:** `0.73890` (7.9s)
- **Fold 5:** `0.74856` (8.0s)
- **OOF Summary:** ROC-AUC: **`0.73879`** | PR-AUC: **`0.35183`** | Brier Score: **`0.06445`**

### Model 2: Dual-Stream Temporal 1D-CNN + Bi-GRU
- **Fold 1:** `0.74796` (12.3s)
- **Fold 2:** `0.74119` (11.9s)
- **Fold 3:** `0.72906` (11.9s)
- **Fold 4:** `0.73973` (12.1s)
- **Fold 5:** `0.75012` (11.9s)
- **OOF Summary:** ROC-AUC: **`0.73975`** | PR-AUC: **`0.35245`** | Brier Score: **`0.06436`**

### Model 3: DCN-v2 (Deep & Cross Network)
- **Fold 1:** `0.73869` (8.2s)
- **Fold 2:** `0.72828` (8.1s)
- **Fold 3:** `0.72336` (8.2s)
- **Fold 4:** `0.73593` (8.4s)
- **Fold 5:** `0.73411` (8.1s)
- **OOF Summary:** ROC-AUC: **`0.72826`** | PR-AUC: **`0.34330`** | Brier Score: **`0.06494`**

---

## 4. Benchmark Visualizations

![Neural Network Benchmarks](neural_network_benchmarks.png)
*Figure: Out-of-fold ROC-AUC comparison across all GPU deep learning architectures, the pure Neural Triad blend, and the Ultimate Apex GBDT+Neural Hybrid Ensemble.*

---

## 5. Verified Final Submission Files

All generated submission files have been verified against `datasets/test.csv`:

| Submission Filename | Model Description | Validated OOF AUC | Mean Probability | File Status |
| :--- | :--- | :---: | :---: | :--- |
| [`sub_ultimate_apex_gbdt_neural_sota_auc_0.75710.csv`](file:///home/deepak/aiful-hackathon-code/submissions/sub_ultimate_apex_gbdt_neural_sota_auc_0.75710.csv) | **Ultimate Apex GBDT + Neural Ensemble Blend** | **`0.75710`** | `0.08185` | **NEW PRIMARY COMPETITION SUBMISSION** |
| [`submission.csv`](file:///home/deepak/aiful-hackathon-code/submission.csv) | Synchronized Root Copy of Apex Blend | **`0.75710`** | `0.08185` | Validated root submission file |
| [`sub_nn_temporal_bigru_gpu_auc_0.73975.csv`](file:///home/deepak/aiful-hackathon-code/submissions/sub_nn_temporal_bigru_gpu_auc_0.73975.csv) | Dual-Stream Temporal 1D-CNN + Bi-GRU | **`0.73975`** | `0.08264` | Standalone Temporal NN |
| [`sub_nn_realmlp_gpu_auc_0.73879.csv`](file:///home/deepak/aiful-hackathon-code/submissions/sub_nn_realmlp_gpu_auc_0.73879.csv) | Rank-Gauss RealMLP with Entity Embeddings | **`0.73879`** | `0.08269` | Standalone RealMLP |
| [`sub_nn_dcn_v2_gpu_auc_0.72826.csv`](file:///home/deepak/aiful-hackathon-code/submissions/sub_nn_dcn_v2_gpu_auc_0.72826.csv) | Parallel Deep & Cross Network v2 | **`0.72826`** | `0.08301` | Standalone DCN-v2 |

---

## 6. Verification Checklist
- **Row count:** Exactly 31,330 rows.
- **Columns:** `ID`, `24-Month Default Flag`.
- **ID order:** 100% matched to `test.csv`.
- **Missing values:** 0 nulls, 0 infinite values.
- **Probability range:** $[0.00013, 0.96626]$ with mean $0.08185$ (perfectly aligned with the 8.27% active customer default prior).
