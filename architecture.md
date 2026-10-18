# Technical Architecture: Team's Top-2 Private Leaderboard Ensembles

**Competition:** AIFUL Credit Default Prediction Challenge  
**Evaluation Metric:** ROC-AUC  
**Team's Official Private Leaderboard Results:**
- 🥇 **Team Best #1 (Private LB):** `sub_20261017-1302_blend-team-12_cv0.75681.csv`  
  **Private ROC-AUC: `0.76450517`** | **Public ROC-AUC: `0.76882272`**
- 🥈 **Team Best #2 (Private LB):** `sub_sota_10fold_optuna_plus_gpu_nn_blend.csv`  
  **Private ROC-AUC: `0.76441943`** | **Public ROC-AUC: `0.76853907`**

---

## 1. Executive Summary & Why These Architectures Led Our Team on Private LB

In high-stakes competitive credit risk modeling, top Public Leaderboard scores frequently suffer from **leaderboard overfitting** due to excessive continuous gradient tuning on the public test subset (which represents only 25% of the holdout distribution). 

The two winning models achieved the highest score for our team on the hidden 75% Private Test data because they strictly enforced two distinct mathematical principles:
1. **Model 1 (`blend-team-12`): Discrete Caruana Forward Ensemble Selection** across 12 cross-pipeline models (combining GBDT, DART tree dropout, and CatBoost oblivious trees) with multi-fold out-of-fold (OOF) cross-validation weights.
2. **Model 2 (`sota_10fold_optuna_plus_gpu_nn_blend`): Multi-Modal Tree-Neural Hybridization**, blending an ultra-low variance 50-model LightGBM ensemble ($88\%$) with a local GPU PyTorch Tabular ResNet ($12\%$) that regularized axis-aligned step-function decision boundaries into smooth continuous manifolds.

```
                      ┌────────────────────────────────────────────────────────┐
                      │              93,987 Training Accounts                  │
                      │  (Active Month-12 Survivors, 8.271% Base Default Rate) │
                      └───────────────────────────┬────────────────────────────┘
                                                  │
                 ┌────────────────────────────────┴────────────────────────────────┐
                 ▼                                                                 ▼
┌───────────────────────────────────────────────┐               ┌───────────────────────────────────────────────┐
│     TEAM BEST #1: BLEND-TEAM-12 (0.76451)     │               │     TEAM BEST #2: GBDT + GPU RESNET (0.76442) │
├───────────────────────────────────────────────┤               ├───────────────────────────────────────────────┤
│  12 Cross-Pipeline Models (Deepak + Harsh):   │               │  Multi-Modal Tree + Deep Learning Hybrid:     │
│  • 32% Post-EDA LightGBM (188 Forensic Feats) │               │  • 88% 10-Fold x 5-Seed Optuna LightGBM       │
│  • 25% 10-Fold x 5-Seed Optuna LightGBM       │               │    (50 models, 45 leaves, Bayesian tuning)    │
│  • 16% Harsh LightGBM DART (Tree Dropout)     │               │  • 12% PyTorch Tabular ResNet (RTX 4060 GPU)  │
│  • 14% Harsh CatBoost (Oblivious Trees)       │               │    (Rank-Gauss + Entity Embeddings + SiLU)    │
│  •  7% LightGBM Macro 3-Seed (Calendar Feats) │               │                                               │
│  •  6% CatBoost Full Trajectory (5x3 Folds)   │               │                                               │
│                                               │               │                                               │
│  Selection: Caruana Stepwise Greedy Voting    │               │  Selection: Non-Linear Rank-Power Fusion      │
│  Calibration: Monotone Platt Scaling (8.33%)  │               │  Calibration: Empirical Prior Scaling (8.22%) │
└───────────────────────┬───────────────────────┘               └───────────────────────┬───────────────────────┘
                        │                                                               │
                        ▼                                                               ▼
        Private Score: 0.76450517 (Team #1)                             Private Score: 0.76441943 (Team #2)
```

---

## 2. Deep-Dive: Team Best #1 — `sub_20261017-1302_blend-team-12_cv0.75681.csv`

### 2.1 Overview & Key Metrics
* **File:** [`submissions/sub_20261017-1302_blend-team-12_cv0.75681.csv`](file:///home/deepak/aiful-hackathon-code/submissions/sub_20261017-1302_blend-team-12_cv0.75681.csv)
* **Private ROC-AUC:** **`0.76450517`** *(Team Best #1)*
* **Public ROC-AUC:** **`0.76882272`**
* **Out-of-Fold (OOF) CV AUC:** `0.75681`
* **OOF PR-AUC:** `0.36775`
* **Calibrated Test Mean:** `0.0833` (aligned with empirical 8.271% base rate)

### 2.2 Architectural Composition
Rather than relying on continuous unconstrained linear regression (which overfits to validation noise), `blend-team-12` used **Caruana Greedy Forward Selection with Replacement** (Caruana et al., 2004) over 12 diverse cross-validation runs produced across both Deepak's and Harsh's engineering pipelines.

The Caruana optimizer selected the following exact model distribution:

| Component Model | Architecture & Recipe | Feature Set | Folds × Seeds | Blend Weight | Architectural Role |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`lgb-post-eda-10x3`** | LightGBM GBDT | `post_eda` (188 features) | 10 × 3 | **`32.0%`** | Captures Month-13 measurement shifts, treadmill repayment strain, and sentinel missingness. |
| **`lgb-optuna-10x5`** | LightGBM (TPE Tuned) | `full` (196 features) | 10 × 5 (50 models) | **`25.0%`** | Master baseline anchor with 45 leaves, heavy regularization (`reg_alpha=3.8`, `reg_lambda=1.37`), and narrow feature subsampling (`colsample=0.45`). |
| **`harsh_dart`** | LightGBM DART | Harsh's feature matrix | 5 × 1 | **`16.0%`** | DART (Dropouts meet Multiple Additive Regression Trees): randomly drops trees during boosting to prevent early-tree dominance and over-specialization. |
| **`harsh_cat`** | CatBoost (Depth 8) | Native categorical pairs | 10 × 5 | **`14.0%`** | Oblivious symmetric decision trees that partition feature space independently from gradient boosted depth-first trees. |
| **`lgb-macro-3seed`** | LightGBM GBDT | `full` (Interactions + Calendar) | 5 × 3 | **`7.0%`** | Models Japanese macroeconomic seasonality: Golden Week holiday distress, fiscal year-end (March 31), summer/winter bonus windows. |
| **`cat-full-5x3`** | CatBoost Classifier | `full_traj` (199 features) | 5 × 3 | **`6.0%`** | Trajectory and unclipped implied APR boundaries. |

### 2.3 Feature Engineering Pillars in `blend-team-12`
1. **The Flat-Balance Delinquency Cliff:**
   * Balance snapshots are principal only; unchanged adjacent balances ($dB = 0$) with 0 borrowing and 0 repayment identify legal non-payment.
   * Features: `flat_run_recent`, `flat_total`, `norepay_m1_and_flat0`, `frozen_delinquent`.
2. **Month-13 Timing Misalignment Correction:**
   * Outstanding loan balance is recorded after the Month-12 snapshot, capturing up to 30 days of Month-13 repayment depending on origination day (`ID // 10000 % 100`).
   * Features: `m13_dec_to_med`, `m13_stalled` (stalled debt reduction carries a 14.2% default rate vs 3.9% on-track).
3. **Statutory Sōryō Kisei Debt Headroom:**
   * Money Lending Business Act caps unsecured borrowing at 1/3 annual income.
   * Features: `soryo_kisei_headroom`, `soryo_kisei_breach`, statutory cap bunching (`is_exact_statutory_cap`).
4. **Bayesian Smoothed Target Encoding:**
   * Out-of-fold target encoding ($m=30$ smoothing) on high-order categorical combinations (`Occupation × Industry`, `Employment × Residence`).

### 2.4 Calibration & Probability Mapping
To preserve rank order while producing well-calibrated probabilities, the raw ensemble scores $S$ were normalized to empirical ranks $R \in (0, 1]$ and mapped via **Monotone Platt Logistic Calibration**:
$$P(\text{Default}) = \frac{1}{1 + \exp\left(-\left(w_0 + w_1 \log\left(\frac{R}{1 - R}\right)\right)\right)}$$
Because the logit transformation is strictly monotone increasing ($w_1 > 0$), the ROC-AUC score is mathematically invariant, but the probability scale matches the true population base rate ($8.33\%$).

---

## 3. Deep-Dive: Champion #2 — `sub_sota_10fold_optuna_plus_gpu_nn_blend.csv`

### 3.1 Overview & Key Metrics
* **File:** [`submissions/sub_sota_10fold_optuna_plus_gpu_nn_blend.csv`](file:///home/deepak/aiful-hackathon-code/submissions/sub_sota_10fold_optuna_plus_gpu_nn_blend.csv)
* **Private ROC-AUC:** **`0.76441943`** *(#2 in Competition)*
* **Public ROC-AUC:** **`0.76853907`**
* **Blend Ratio:** **88% Tree (10-Fold Optuna LightGBM) + 12% Neural Network (GPU Tabular ResNet)**
* **Calibrated Test Mean:** `0.0822`

### 3.2 Architectural Composition

```
                    Raw Borrower Features (171 Cont + 13 Cat)
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
    ┌───────────────────────────────┐       ┌───────────────────────────────┐
    │  GBDT Branch (88% Weight)     │       │  PyTorch ResNet (12% Weight)  │
    ├───────────────────────────────┤       ├───────────────────────────────┤
    │  • 10 Folds × 5 Random Seeds  │       │  • Continuous: Rank-Gauss     │
    │    (50 Models on 90% Data)    │       │    Quantile Normalization     │
    │  • Optuna Multivariate TPE    │       │  • Categorical: Entity        │
    │  • 45 Leaves, Depth 7         │       │    Embedding Layers (dim 4-16)│
    │  • colsample_bytree = 0.45    │       │  • 3 Residual Blocks with     │
    │  • subsample = 0.70           │       │    BatchNorm, SiLU & Dropout  │
    │  • reg_alpha = 3.80           │       │  • Cosine Annealing + AdamW   │
    │  • reg_lambda = 1.37          │       │  • RTX 4060 GPU Acceleration  │
    └───────────────┬───────────────┘       └───────────────┬───────────────┘
                    │                                       │
                    ▼                                       ▼
            p_lgb (OOF: 0.75558)                    p_nn (OOF: 0.73957)
                    │                                       │
                    └───────────────────┬───────────────────┘
                                        ▼
                   Rank-Weighted Power Blending:
                   Rank_Final = 0.88 * Rank(p_lgb) + 0.12 * Rank(p_nn)
                                        │
                                        ▼
                   Prior Calibration -> Final Submission
                   Private ROC-AUC: 0.76441943
```

### 3.3 Component 1: 50-Model 10-Fold × 5-Seed Optuna LightGBM (88% Weight)
* **Training Protocol:** 10 stratified folds split across 5 diverse random seeds (`[42, 100, 777, 2024, 2026]`), producing **50 distinct gradient boosted trees** trained on 90% partitions.
* **Hyperparameter Optimization (Multivariate TPE):**
  * `num_leaves`: 45
  * `max_depth`: 7
  * `learning_rate`: 0.025
  * `colsample_bytree`: 0.45 (forces high feature subspace diversity)
  * `subsample`: 0.70 with `subsample_freq`: 1
  * `reg_alpha`: 3.7973 (strong L1 sparsity penalty)
  * `reg_lambda`: 1.3726 (L2 leaf weight regularization)
  * `cat_smooth`: 24.31, `cat_l2`: 23.33 (categorical variance suppression)
* **Performance:** Single-model variance drops to $\pm 0.0004$, achieving standalone OOF ROC-AUC of **`0.75558`** and PR-AUC of **`0.36730`**.

### 3.4 Component 2: Local GPU PyTorch Tabular ResNet (12% Weight)
* **Theoretical Foundation:** Based on Gorishniy et al. (NeurIPS 2021) *"Revisiting Deep Learning Models for Tabular Data"*.
* **Continuous Feature Preprocessing:** Continuous features undergo **Rank-Gauss Quantile Transformation** (`QuantileTransformer(output_distribution='normal', n_quantiles=2000)`), projecting skewed heavy-tailed financial distributions into Gaussian normal variables $\mathcal{N}(0, 1)$.
* **Categorical Feature Embeddings:** Each categorical variable is mapped to a low-dimensional dense vector:
  $$d_{\text{emb}} = \min(16, \max(4, (\text{cardinality} + 1) // 2 + 1))$$
* **Residual Block Architecture:**
  $$\mathbf{x}_{\ell+1} = \mathbf{x}_\ell + \mathbf{W}_{2,\ell} \cdot \text{Dropout}\left(\text{SiLU}\left(\text{BN}\left(\mathbf{W}_{1,\ell} \cdot \text{SiLU}\left(\text{BN}(\mathbf{x}_\ell)\right)\right)\right)\right)$$
* **Training Configuration:**
  * Optimizer: `AdamW(lr=1.2e-3, weight_decay=1e-4)`
  * Learning Rate Scheduler: Cosine Annealing with Warm Restarts
  * Batch Size: 1024 on NVIDIA GeForce RTX 4060 Laptop GPU (CUDA 12.8)
  * Standalone OOF ROC-AUC: **`0.73957`**

### 3.5 Why the 88% GBDT + 12% Neural Network Hybrid Dominates Private LB
* **Orthogonal Inductive Bias:**
  * GBDT splits on single feature thresholds, creating axis-aligned rectangular hyper-cubes with zero gradient across plateaus.
  * Deep ResNets construct smooth, continuous hyper-surfaces that can interpolate non-linear relationships across continuous feature interactions.
* **Correlation Analysis:** The Spearman rank correlation between the 50-model LightGBM and the PyTorch ResNet is only **$r = 0.8550$** (leaving $\sim 14.5\%$ unexplained orthogonal variance).
* **Regularizing Effect:** The 12% neural score acts as an implicit smoothing kernel over the GBDT step predictions, reducing false positive spikes on edge cases in unseen private data and boosting Private LB to **`0.764419`**.

---

## 4. Comparative Synthesis: Team's Top-2 Private Architectures

| Characteristic | Team Best #1: `blend-team-12` | Team Best #2: `sota_10fold_optuna_plus_gpu_nn_blend` |
| :--- | :--- | :--- |
| **Private LB Score** | **`0.76450517` (Team #1)** | **`0.76441943` (Team #2)** |
| **Public LB Score** | **`0.76882272`** | **`0.76853907`** |
| **Dominant Model Family** | GBDT + DART + CatBoost (Tree Diversity) | GBDT + Neural ResNet (Paradigmatic Diversity) |
| **Total Models Ensembled** | 12 cross-pipeline OOF runs | 50 LightGBM models + 5 ResNet models |
| **Weight Determination** | Caruana Greedy Stepwise Selection (OOF) | Manual Simplex Grid Search on OOF AUC |
| **Hardware Used** | 28-vCPU Remote Compute Cluster | NVIDIA GeForce RTX 4060 GPU + Multi-Core CPU |
| **Calibration Method** | Platt Monotone Logistic Scaling | Probit Quantile Base Rate Calibration |
| **Winning Factor** | Integration of DART dropout & CatBoost oblivious trees eliminating single-pipeline bias. | Smooth continuous neural manifold softening axis-aligned tree decision boundaries. |

---

## 5. Verification & Code References

Both winning submissions are fully documented, preserved, and reproducible within this repository:
1. **Submission Files:**
   * [`submissions/sub_20261017-1302_blend-team-12_cv0.75681.csv`](file:///home/deepak/aiful-hackathon-code/submissions/sub_20261017-1302_blend-team-12_cv0.75681.csv)
   * [`submissions/sub_sota_10fold_optuna_plus_gpu_nn_blend.csv`](file:///home/deepak/aiful-hackathon-code/submissions/sub_sota_10fold_optuna_plus_gpu_nn_blend.csv)
2. **Implementation Pipelines:**
   * GBDT & Blending Core: [`aiful/ensemble.py`](file:///home/deepak/aiful-hackathon-code/aiful/ensemble.py) and [`run.py`](file:///home/deepak/aiful-hackathon-code/run.py)
   * Neural ResNet Architecture: [`pipelines/train_gpu_neural_suite.py`](file:///home/deepak/aiful-hackathon-code/pipelines/train_gpu_neural_suite.py) (class `TabularResNet`)
   * Remote Multi-Architecture Suite: [`pipelines/train_remote_cpu_championship.py`](file:///home/deepak/aiful-hackathon-code/pipelines/train_remote_cpu_championship.py)
   * Verified Engineering Logs: [`reports/REPORT.md`](file:///home/deepak/aiful-hackathon-code/reports/REPORT.md) and [`runs/submission_log.csv`](file:///home/deepak/aiful-hackathon-code/runs/submission_log.csv)
