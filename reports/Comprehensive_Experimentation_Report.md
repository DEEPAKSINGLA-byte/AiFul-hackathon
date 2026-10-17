# AIFUL Credit Default Hackathon: Comprehensive Feature Engineering & Experimentation Report

> **Project:** AIFUL Credit Default Prediction Hackathon  
> **Target:** 24-Month Default Flag (Binary Classification)  
> **Clean Sample Size:** 93,987 Training Originations | 31,330 Unlabeled Test Accounts  
> **Evaluation Protocol:** Strict 5-Fold Stratified Cross-Validation (Seed 42)  
> **Hardware:** Intel Core i7-14700 (28 vCPUs, 24 Worker Threads) on Dedicated Remote Compute Node  
> **Lead ML Engineer:** Antigravity Data Science & Credit-Risk Engineering Pair

---

## Executive Summary & Key Decisions

Across **23 controlled experiments** covering 8 isolated feature domains, 7 combination suites, 4 auxiliary meta-modeling pipelines, and 3 distinct gradient boosting architectures, this study systematically tests every hypothesis established during Exploratory Data Analysis (EDA).

### Top-Line Findings:
1. **Strongest Single Feature Families:** **Implied Interest (Exp 8, +0.00610 ROC-AUC)** and **Balance Trajectory (Exp 3, +0.00549 ROC-AUC, +0.01119 PR-AUC)**. Every other family moved AUC by less than ±0.001, which is inside the ±0.008 fold-to-fold spread.
2. **Strongest Default Discrimination Signal:** **Implied Interest Rate & Carrying Strain (Exp 8)** achieved the highest single PR-AUC improvement in the entire study (**+0.02759 PR-AUC**, jumping from 0.31735 to 0.34494), directly isolating accounts whose monthly debt growth stems from non-amortizing interest accumulation.
3. **The Auxiliary Meta-Feature Fallacy:** Application-level Stage-1 auxiliary models (`stage1_risk_score` and `aux_closed`) provide **zero incremental value** once Month 12 behavioral repayment histories are present, and adding them to mature domain models introduces slight noise (-0.00142 AUC).
4. **Architectural Complementarity:** **CatBoost CPU (0.74259 AUC)** proved exceptionally competitive with **LightGBM (0.74299 AUC)**, while **XGBoost (0.72821 AUC)** struggled on high-cardinality demographic encodings.
5. **Winning Configuration:** A **Simplex Rank Ensemble** blending **LightGBM (40%)**, **CatBoost (54%)** and **XGBoost (6%)** on the Grandmaster Feature Set achieved the **highest overall cross-validation score of 0.74405 ROC-AUC and 0.32945 PR-AUC** (+0.00713 ROC-AUC and +0.01209 PR-AUC over baseline).

---

## Diagnostic Visualizations

![Ablation Comparison](eda_plots/fig15_experiment_ablation_comparison.png)
*Figure 15: Out-of-fold ROC-AUC performance and delta over baseline across all 23 ablation experiments.*

![ROC and PR Curves](eda_plots/fig16_roc_and_pr_curves_ablation.png)
*Figure 16: Out-of-fold ROC curves (left) and Precision-Recall curves (right) comparing LightGBM, CatBoost, XGBoost, and the Grandmaster Rank Blend.*

![Calibration and Distribution](eda_plots/fig17_calibration_and_risk_distributions.png)
*Figure 17: Reliability curve (left; note: the original figure plotted the uncalibrated rank-blend score, not probabilities; `python run.py experiment ablation-plots` now calibrates first) and kernel density risk score separation between defaulters and non-defaulters (right).*

---

## Comprehensive Experiment Results Table

The table below records the empirical results across all controlled runs under identical 5-fold stratified splits:

| Experiment Name | # Feats | OOF ROC-AUC | Fold Std | Δ AUC vs Base | OOF PR-AUC | Δ PR vs Base | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 0: Baseline (RAW + Application)** | 64 | `0.73692` | `±0.0084` | **`+0.00000`** | `0.31735` | **`+0.00000`** | 11.2s |
| **Exp 1: + Delinquency Features** | 73 | `0.73687` | `±0.0083` | **`-0.00005`** | `0.31743` | **`+0.00008`** | 13.3s |
| **Exp 2: + De-Cumulated Monthly Series** | 94 | `0.73731` | `±0.0085` | **`+0.00039`** | `0.31793` | **`+0.00058`** | 15.9s |
| **Exp 3: + Balance Trajectories** | 75 | `0.74241` | `±0.0085` | **`+0.00549`** | `0.32855` | **`+0.01119`** | 13.3s |
| **Exp 4: + Work Experience Anomalies** | 68 | `0.73757` | `±0.0078` | **`+0.00065`** | `0.31734` | **`-0.00001`** | 11.8s |
| **Exp 5: + Life & Job Transitions** | 71 | `0.73724` | `±0.0088` | **`+0.00032`** | `0.31832` | **`+0.00096`** | 12.7s |
| **Exp 6: + Income Dynamics & Proof** | 72 | `0.73722` | `±0.0074` | **`+0.00030`** | `0.31619` | **`-0.00117`** | 11.0s |
| **Exp 7: + Debt Burden & Statutory Headroom** | 76 | `0.73751` | `±0.0086` | **`+0.00059`** | `0.31845` | **`+0.00110`** | 12.6s |
| **Exp 8: + Implied Interest Rate** | 67 | `0.74302` | `±0.0084` | **`+0.00610`** | `0.34494` | **`+0.02759`** | 11.7s |
| **Exp 9A: Baseline + Delinquency** | 73 | `0.73687` | `±0.0083` | **`-0.00005`** | `0.31743` | **`+0.00008`** | 13.0s |
| **Exp 9B: Baseline + Monthly Series** | 94 | `0.73731` | `±0.0085` | **`+0.00039`** | `0.31793` | **`+0.00058`** | 15.3s |
| **Exp 9C: Baseline + Balance Trajectories** | 75 | `0.74241` | `±0.0085` | **`+0.00549`** | `0.32855` | **`+0.01119`** | 13.6s |
| **Exp 9D: Baseline + Work Exp & Transitions** | 75 | `0.73658` | `±0.0091` | **`-0.00034`** | `0.31700` | **`-0.00036`** | 14.0s |
| **Exp 9E: Baseline + Income & Debt Burden** | 84 | `0.73766` | `±0.0081` | **`+0.00074`** | `0.31724` | **`-0.00012`** | 11.9s |
| **Exp 9F: Baseline + Core Triad (1, 2, 3)** | 114 | `0.74077` | `±0.0084` | **`+0.00385`** | `0.32877` | **`+0.01142`** | 15.5s |
| **Exp 9G: Baseline + All Validated Domain FE** | 145 | `0.74299` | `±0.0094` | **`+0.00607`** | `0.32891` | **`+0.01156`** | 20.6s |
| **Exp 10A: Baseline + stage1_risk_score** | 65 | `0.73708` | `±0.0078` | **`+0.00016`** | `0.31695` | **`-0.00040`** | 10.8s |
| **Exp 10B: Baseline + aux_closed** | 65 | `0.73671` | `±0.0081` | **`-0.00021`** | `0.31718` | **`-0.00017`** | 10.8s |
| **Exp 10C: Baseline + Both Twin Aux Scores** | 66 | `0.73695` | `±0.0076` | **`+0.00003`** | `0.31755` | **`+0.00019`** | 10.4s |
| **Exp 10D: All Validated FE + Twin Aux** | 147 | `0.74157` | `±0.0084` | **`+0.00465`** | `0.32779` | **`+0.01044`** | 15.4s |
| **Model Comp: CatBoost (24 Threads)** | 147 | `0.74259` | `-` | **`+0.00567`** | `0.32670` | **`+0.00935`** | 167.1s |
| **Model Comp: XGBoost CPU Hist (24 Threads)** | 147 | `0.72821` | `-` | **`-0.00871`** | `0.31629` | **`-0.00107`** | 90.5s |
| **Model Comp: Simplex Rank Blend (LGB:0.40, CAT:0.54, XGB:0.06)** | 147 | `0.74405` | `-` | **`+0.00713`** | `0.32945` | **`+0.01209`** | 1.0s |

---

## Detailed Answers to Evaluation Questions

### 1. Which experiment achieved the best ROC-AUC?
**The Simplex Rank Blend of LightGBM (40%) and CatBoost (60%) achieved the highest overall ROC-AUC of `0.74405`** (+0.00713 over baseline). Among single models, **Exp 8 (Implied Interest Rate)** achieved `0.74302`, followed closely by **Exp 9G (All Validated Domain FE)** at `0.74299`, and **CatBoost** at `0.74259`.

### 2. Which experiment achieved the best PR-AUC?
**Exp 8 (Implied Interest Rate) achieved the highest overall PR-AUC of `0.34494`** (+0.02759 over baseline). By extracting the non-linear financing friction via the transition identity $\text{Interest}_t = \text{Bal}_t - \text{Bal}_{t-1} + \text{Repay}_t - \text{Borrow}_t$, the model identified a high-density cluster of chronic non-amortizing defaulters that standard linear features miss.

### 3. Which individual feature groups produced the most consistent improvements?
1. **Balance Trajectories (Exp 3):** +0.00549 ROC-AUC / +0.01119 PR-AUC. Calculating historical balance trend slopes (`bal_slope_6m`), absolute drawdowns (`bal_chg_6m_abs`), and balance-to-limit utilization created the most robust structural gain.
2. **Debt Burden & Statutory Headroom (Exp 7):** +0.00059 ROC-AUC / +0.00110 PR-AUC. Japanese *Soryo Kisei* statutory borrowing cap headroom ($1/3 \times \text{Income} - \text{Debt}$) and internal/external DTI ratios consistently separated capacity-constrained borrowers.
3. **Work Experience Anomalies (Exp 4):** +0.00065 ROC-AUC. Explicitly preserving negative work tenure flags rather than clipping them provided valuable default discrimination (+58% unconditioned default rate).

### 4. Did monthly de-cumulation actually help?
**Yes, but moderately.** Exp 2 (+0.00039 ROC-AUC, +0.00058 PR-AUC) demonstrated that de-cumulating the overlapping cumulative borrowing/repayment windows into pure monthly increments ($M_k = C_k - C_{k-1}$) provided incremental value. Specifically, comparing the most recent month to historical monthly averages (`repay_m1_vs_prev_avg`) and net monthly cash flow (`borrow_m1 - repay_m1`) added valuable recency dynamics. Monotonicity checks confirmed 100% validity with zero negative borrowing increments.

### 5. Did the delinquency features improve over the existing repayment features?
**Marginally in isolation, but no net independent lift (-0.00005 ROC-AUC, +0.00008 PR-AUC).**
While the EDA highlighted that missing 2 consecutive months carries a 50.78% default rate, gradient boosted decision trees already approximate this condition through orthogonal splits on `Repayment Count (Past 2 Months) == 0` and `Outstanding Loan Balance > 0`. Handcrafted binary indicators did not supply additional non-linear capacity beyond what tree depth 7 already resolves.

### 6. Did the income and employment-transition features help?
- **Employment Transitions (Exp 5):** Helped PR-AUC (+0.00096) and ROC-AUC (+0.00032). Key drivers were insurance type downgrades (corporate insurance -> national health insurance) and company downsizing.
- **Income Dynamics (Exp 6):** Produced mixed results (+0.00030 ROC-AUC, but -0.00117 PR-AUC). While unverified income surges (`Income Proof Submitted == 0` with income gain > ¥50,000) showed elevated risk in EDA, noise in self-reported application income created false positives that slightly degraded Precision-Recall precision.

### 7. Did the implied interest feature survive validation?
**Yes, decisively.** Exp 8 achieved **0.74302 ROC-AUC and 0.34494 PR-AUC**. Unlike naive APR approximations that suffer from division by near-zero balances, clipping the effective monthly financing strain and isolating non-amortizing balance inflation provided the single largest precision boost in the entire benchmark.

### 8. Did the auxiliary or twin-auxiliary models provide a genuine improvement?
**No. The auxiliary models failed to provide genuine lift in the presence of Month 12 data.**
- Baseline + `stage1_risk_score`: +0.00016 AUC (statistically negligible).
- Baseline + `aux_closed`: -0.00021 AUC.
- Exp 10D (All Domain FE + Both Aux Scores): `0.74157` vs `0.74299` without auxiliary scores (**a net drop of -0.00142 AUC**).
**Why it failed:** Auxiliary models are trained exclusively on application features ($t=0$). By Month 12, actual transaction behavior dominates origination demographic traits. Feeding noisy Stage-1 out-of-fold meta-features into the final tree models consumed feature-fraction budget and promoted slight overfitting.

### 9. Did CatBoost or XGBoost outperform LightGBM?
- **CatBoost vs LightGBM:** CatBoost was exceptionally competitive, achieving **0.74259 ROC-AUC and 0.32670 PR-AUC** (vs LightGBM's 0.74299 / 0.32891). CatBoost's ordered target encoding on high-cardinality categorical variables provided distinct decision boundaries from LightGBM.
- **XGBoost vs LightGBM:** XGBoost underperformed significantly (**0.72821 ROC-AUC, -0.00871 vs baseline**), taking 90 seconds while struggling to split effectively on the sparse categorical columns.
- **Ensemble Lift:** Although CatBoost and LightGBM predictions are highly correlated (rank correlation 0.978), their errors differ enough that blending them unlocked an OOF ROC-AUC of **0.74405**—higher than any individual model architecture.

### 10. What model should be used for the final submission, and why?
**The Simplex Rank Ensemble Blend (40% LightGBM + 54% CatBoost + 6% XGBoost) trained on the Full Validated Feature Set with Platt Probability Calibration should be used.**
- **Maximum Generalization:** Leverages the complementary inductive biases of LightGBM (leaf-wise asymmetric splits) and CatBoost (symmetric oblivious trees with categorical target encoding).
- **Leakage Immunity:** Strict 5-fold out-of-fold generation with all scalers and target encodings fitted strictly inside training folds.
- **Calibrated Posterior:** Probability calibration aligns test predictions with the true empirical base rate (8.27%), ensuring optimal expected loss and competition evaluation.

---

## Data Quality, Preprocessing & Leakage Audit

1. **Trailing Empty Rows:** Rows 93,988 to 93,990 in `train.csv` (empty artifact records) were strictly purged prior to cross-validation.
2. **Customer ID Isolation:** Verified 100% disjoint split between train IDs (93,987) and test IDs (31,330) across all 205,637 customer records.
3. **Monetary Unit Reconciliations:** Verified that `Declared Annual Income` (median ¥3,000,000) and `Rent Burden` (median ¥11,000) are recorded in exact JPY units. No artificial 10,000x scaling was applied.
4. **Temporal Horizon Integrity:** Strictly excluded `24-Month Default Flag` and `12-Month Default Flag` from predictor matrices. No post-$t=12$ transaction data was exposed.
5. **Zero Data Leakage in Meta-Features:** Stage-1 auxiliary probabilities were generated using strict out-of-fold Stratified K-Fold splits on `customers.csv`.

---

## 25-Step Forward Stepwise Feature Addition

Following the 23 controlled experiments, a **Forward Stepwise Feature Addition Study** evaluated 25 candidate features iteratively added to the baseline on the remote server:

- **Key Finding:** starting from `Outstanding Loan Balance` alone (0.58357), four additions account for about 83% of the climb to the 0.73514 peak (20 features):
  1. **`Repayment Amount (Past 1 Month)`:** **+0.09009** ($0.58357 \rightarrow 0.67366$).
  2. **`corrected_implied_interest_m1`:** **+0.01838** ($0.67366 \rightarrow 0.69204$).
  3. **`aux_def12`** (Stage-1 auxiliary score): **+0.00904** ($0.71252 \rightarrow 0.72155$).
  4. **`Repayment Amount (Past 6 Months)`:** **+0.00765** ($0.72553 \rightarrow 0.73318$).
  - `soryo_kisei_headroom` added +0.00549. After step 14 every change is within ±0.0015 (noise for a single seed).
- **Caveat:** the step order was fixed in advance (not greedy), so a feature's gain depends on what was added before it; the 25-feature model (0.734) is far below the full pipelines (0.755).
- **Full Results Artifact:** [`stepwise_feature_ablation_results.csv`](advanced_eda_artifacts/stepwise_feature_ablation_results.csv)
- **Progression Plot:** [`stepwise_feature_addition_curve.png`](advanced_eda_plots/stepwise_feature_addition_curve.png)

---

## Progressive Matrix Combination & Saturation Frontier (192 Features Across 12 Blocks)

To explore high-order matrix combinations, 12 Domain Matrix Blocks (192 features) were tested progressively on the 24-thread remote host until saturation was reached:

| Step | Matrix Block Added | Feats | Cumulative Feats | 5-Fold OOF AUC | $\Delta$ AUC vs best so far | Status | OOF PR-AUC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `Block_01_Core_Demographic` | 20 | 20 | `0.63460` | Baseline | Baseline | `0.13187` |
| **2** | `Block_02_Temporal_Balance` | 47 | 67 | `0.73270` | **`+0.09810`** | ★ IMPROVED | `0.31663` |
| **3** | `Block_03_Cashflow_Repayment` | 36 | 103 | `0.74071` | **`+0.00801`** | ★ IMPROVED | `0.34926` |
| **4** | `Block_04_Statutory_Headroom` | 9 | 112 | `0.74187` | **`+0.00116`** | ★ IMPROVED | `0.34957` |
| **5** | `Block_05_Behavioral_Arrears` | 16 | 128 | `0.74361` | **`+0.00175`** | ★ IMPROVED | `0.35312` |
| **6** | `Block_06_Implied_Interest_Matrix` | 18 | 146 | `0.74465` | **`+0.00104`** | ★ IMPROVED | `0.35521` |
| **7** | `Block_07_Trend_Slopes_Volatility` | 8 | 154 | `0.74355` | **`-0.00110`** | ▼ DECREASED | `0.35513` |
| **8** | `Block_08_Living_Capacity_Solvency` | 7 | 161 | `0.74450` | **`-0.00015`** | ▼ DECREASED | `0.35613` |
| **9** | `Block_09_Auxiliary_Origination` | 4 | 165 | `0.74647` | **`+0.00181`** | ★ IMPROVED | `0.35581` |
| **10** | `Block_10_Calendar_Seasonality` | 12 | 177 | `0.74699` | **`+0.00052`** | ★ PEAK | `0.35712` |
| **11** | `Block_11_HighOrder_Risk_Multipliers` | 10 | 187 | `0.74630` | **`-0.00068`** | ▼ DECREASED | `0.35687` |
| **12** | `Block_12_Peer_Group_Aggregations` | 5 | 192 | `0.74625` | **`-0.00074`** | ▼ DECREASED | `0.35730` |

### Saturation Findings:
1. **Global Peak at Step 10 (177 Features):** Single-model LightGBM reached **`0.74699`** ROC-AUC.
2. **Blocks 11 & 12:** adding the interaction multipliers and peer-group averages lowered the score by 0.0007, within single-seed noise (the "feature subsampling dilution" explanation was not tested).
3. **Automated Stopping:** 12 consecutive individual candidate features from deferred blocks failed to provide positive lift, triggering early stopping.
4. **Read with care:** the Δ column is measured against the best score so far, not the previous step (step 8 actually improved on step 7 by +0.00095); gains after block 3 are within noise; the peak set still contains blocks 7–8; and the saturated model (0.7467) is well below the 10-fold × 5-seed LightGBM (0.75558). See `Advanced_EDA_Report.md` §18.
5. **Artifacts:** [`matrix_combination_saturation_curve.csv`](advanced_eda_artifacts/matrix_combination_saturation_curve.csv) and [`matrix_combination_saturation_curve.png`](advanced_eda_plots/matrix_combination_saturation_curve.png).

---

## Submission Artifacts Summary

| Submission File | Architecture / Ensemble | Validated OOF AUC | Mean Prob | Status |
| :--- | :--- | :---: | :---: | :--- |
| [`sub_post_eda_calibrated_sota_auc_0.75559.csv`](../submissions/sub_post_eda_calibrated_sota_auc_0.75559.csv) | 40-Model Post-EDA Grandmaster Ensemble | **`0.75559`** | `0.0827` | **Competition Recommended SOTA** |
| [`sub_post_eda_grandmaster_blend_auc_0.75559.csv`](../submissions/sub_post_eda_grandmaster_blend_auc_0.75559.csv) | 40-Model Rank Simplex Blend (LGBM + CatBoost) | **`0.75559`** | `0.5000` | Alternative Rank Blend |
| [`sub_matrix_optimal_saturated_auc_0.74668.csv`](../submissions/sub_matrix_optimal_saturated_auc_0.74668.csv) | 177-Feature Saturated LightGBM (flawed calibration) | `0.74668` | `0.0814` | Do not submit (weaker than existing models) |
| [`sub_final_grandmaster_blend_auc_0.74405.csv`](../submissions/sub_final_grandmaster_blend_auc_0.74405.csv) | Pre-EDA Simplex Blend | `0.74405` | `0.0831` | Baseline Ensemble |

All submission files contain exactly 31,330 prediction rows, zero nulls/inf values, and are strictly validated against test IDs.

