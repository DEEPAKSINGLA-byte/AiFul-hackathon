# AIFUL Credit Default Prediction Hackathon
## Grandmaster Exploratory Data Analysis Report: Modules 1 to 3
**Author:** Grandmaster Data Scientist  
**Repository:** `Pranay9565/aiful-hackathon-code`  
**Datasets Analyzed:** `customers.csv`, `train.csv`, `test.csv`  
**Associated Notebook:** [`EDA_Modules_1_to_3.ipynb`](./EDA_Modules_1_to_3.ipynb)  
**Saved Visualizations:** [`eda_plots/`](./eda_plots/)

---

## Executive Summary & Critical Schema Revelations

1. **The Scale Trap Disproven Empirically:**
   - **Data Dictionary Ambiguity:** The data dictionary notes that `Declared Annual Income` is in units of ¥10,000 and `Rent Burden` is in units of ¥1,000.
   - **Empirical Reality:** Inspecting the raw distributions shows that `Declared Annual Income` in `customers.csv` has a median of **¥3,000,000** (5th percentile = ¥1,000,000, 95th percentile = ¥6,900,000) and `Rent Burden` has a median of **¥11,000** (mean = ¥54,708). **Both are already scaled in standard JPY.** Multiplying `Declared Annual Income` by 10,000 would erroneously produce an astronomical median income of ¥30 Billion.
2. **Strict Survivorship Architecture ($t=0 \to t=12 \to t=24$):**
   - The total borrower universe consists of **205,637** customers who originated loans in 2018.
   - **19,900 customers (9.68%)** defaulted within the first 12 months (`12-Month Default Flag == 1`).
   - **60,420 customers (29.38%)** exited prior to Month 12 via full repayment or voluntary closure.
   - The remaining **125,317 active survivors** at Month 12 are cleanly partitioned into:
     - **`train.csv`:** 93,987 accounts (75.000%) with target `24-Month Default Flag` (default rate = **8.27%**).
     - **`test.csv`:** 31,330 accounts (25.000%).
3. **The Auxiliary Stage-1 Model Hypothesis Validated:**
   - Risk drivers of 12-Month Default and 24-Month Default share a **Spearman rank correlation of $\rho = 0.684$ ($p = 2.26 \times 10^{-4}$)** across application features. Training an auxiliary Stage-1 LightGBM on all 205,637 customers to predict 12-Month default produces a high-leverage out-of-fold risk meta-feature for Stage-2 modeling.
4. **Massive Risk Spikes in Feature Transitions & Data Anomalies:**
   - **Negative Work Experience (-1 to -19 months):** Found in 5,717 train rows and 1,871 test rows. The default rate for negative tenure is **12.63% vs. 7.99%** for non-negative tenure (**+58.1% relative increase**).
   - **Marital Status Transition ($2 \to 1$, Divorce):** Default rate jumps from 7.42% to **13.15%**.
   - **Insurance Transition ($1 \to 3$, Loss of Corporate Social Insurance):** Default rate jumps to **12.11%**.
   - **Unverified Income Surges:** When `Income Proof Submitted == 0` and income is reported higher by >¥50,000 at Month 12, default rate is **11.20%**.

---

## Module 1: Schema Audit, Join Integrity & Survivorship Analysis

### 1.1 Dataset Schema & Memory Audit
| Dataset | Row Count | Column Count | Memory Footprint | Duplicate IDs | Target Present |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`customers.csv`** | 205,637 | 27 | 42.36 MB | 0 | `12-Month Default Flag` |
| **`train.csv`** | 93,987 | 41 | 29.41 MB | 0 | `24-Month Default Flag` |
| **`test.csv`** | 31,330 | 40 | 9.56 MB | 0 | None (Predict Target) |

### 1.2 Join Integrity
- **100% of `train.csv` IDs (93,987 / 93,987)** exist in `customers.csv`.
- **100% of `test.csv` IDs (31,330 / 31,330)** exist in `customers.csv`.
- **Zero overlap** between `train.csv` and `test.csv` IDs (`len(train_ids ∩ test_ids) == 0`).
- **100% of train and test accounts** have `12-Month Default Flag == 0` in `customers.csv`.

### 1.3 Population Survivorship & Cohort Breakdown
The borrower universe was segmented into 4 mutually exclusive cohorts:

| Cohort | Description | Count ($n$) | Population Share (%) | Default Rate (%) |
| :--- | :--- | :--- | :--- | :--- |
| **Cohort 1** | Early Default by Month 12 (`12M Default == 1`) | 19,900 | 9.68% | 100.0% (at 12M) |
| **Cohort 2** | Early Exit / Voluntary Closure / Full Repayment | 60,420 | 29.38% | 0.00% (at 12M) |
| **Cohort 3a** | Active at 12M, Survived to 24M (`train.csv`, `y=0`) | 86,216 | 41.93% (91.73% of train) | 0.00% (at 24M) |
| **Cohort 3b** | Active at 12M, Defaulted by 24M (`train.csv`, `y=1`) | 7,771 | 3.78% (8.27% of train) | 100.0% (at 24M) |
| **Cohort 4** | Active at 12M, Test Set Evaluation (`test.csv`) | 31,330 | 15.24% (25.0% of active) | Hidden |
| **Total** | **Full 2018 Origination Universe** | **205,637** | **100.00%** | — |

*Visual reference:* Saved in [`eda_plots/fig1_cohort_survivorship.png`](./eda_plots/fig1_cohort_survivorship.png).

### 1.4 Missing Values & Disguised Missing Audit
- **Standard `np.nan` values:** Exactly **0** missing values across all columns in all three files.
- **Disguised Missing Categorical Values:**
  - `Insurance Type == 0` ("Unknown"): 3,480 rows in customers (**1.69%**).
  - `Business Entity Type == 0` ("Unknown"): 61,417 rows in customers (**29.87%**).
  - `Residence Ownership Status == 0` ("Unknown"): 114,693 rows in customers (**55.77%**).
  - `Industry Category == 99` ("Other"): 60,171 rows in customers (**29.26%**).
- **Zero Values in Financial Fields:**
  - `Declared Annual Income == 0`: 24 rows in customers, 51 rows in train, 18 rows in test.
  - `Rent Burden == 0`: 69,152 rows in customers (33.63%, representing borrowers living with parents, spouse-owned, or debt-free home).
- **Negative Values:**
  - Found strictly in `Work Experience (months)`: 5,717 rows in train (**6.08%**), 1,871 rows in test (**5.97%**), spanning values from `-1` to `-19` months.

---

## Module 2: Target Variable & Early vs. Late Default Comparison

### 2.1 Target Variable Class Imbalances
- **`customers.csv` (12-Month Default):**
  - Non-Default (`0`): 185,737 (**90.32%**)
  - Default (`1`): 19,900 (**9.68%**)
  - Imbalance Ratio: **9.33 : 1**
- **`train.csv` (24-Month Default):**
  - Non-Default (`0`): 86,216 (**91.73%**)
  - Default (`1`): 7,771 (**8.27%**)
  - Imbalance Ratio: **11.09 : 1**

*Visual reference:* Saved in [`eda_plots/fig2_target_imbalance.png`](./eda_plots/fig2_target_imbalance.png).

### 2.2 Feature Distributions Across Cohorts ($t=0$)

| Feature | Cohort 1 (12M Default) | Cohort 2 (Early Exit) | Cohort 3a (24M Non-Def) | Cohort 3b (24M Default) |
| :--- | :--- | :--- | :--- | :--- |
| **Age (Median, yrs)** | 27.5 yrs (330 mo) | 29.8 yrs (357 mo) | **32.8 yrs (394 mo)** | **30.1 yrs (361 mo)** |
| **Residence (Median, yrs)** | 4.5 yrs (54 mo) | 6.2 yrs (74 mo) | **7.3 yrs (88 mo)** | **5.3 yrs (64 mo)** |
| **Declared Income (Median)** | ¥3,000,000 | ¥3,000,000 | ¥3,000,000 | ¥3,000,000 |
| **Declared Debt Count (Mean)** | **1.29 loans** | 1.08 loans | **1.05 loans** | **1.25 loans** |
| **Declared Borrowing (Median)** | ¥300,000 | ¥300,000 | ¥250,000 | ¥300,000 |
| **Desired Credit Limit (Median)** | **¥300,000** | ¥250,000 | **¥200,000** | **¥200,000** |
| **Rent Burden (Median)** | **¥20,000** | ¥10,000 | **¥10,000** | **¥25,000** |

*Visual references:* [`eda_plots/fig3_demographic_distributions_by_cohort.png`](./eda_plots/fig3_demographic_distributions_by_cohort.png).

### 2.3 Categorical Risk Factors
- **Application Channel:**
  - `17` (iPhone): Comprises **48.75%** of Cohort 1 and **44.91%** of Cohort 3b, but only **39.35%** of healthy survivors (Cohort 3a). 24M default rate is **9.44%**.
  - `20` (Contract Office): Comprises **31.49%** of healthy survivors, but only **24.57%** of defaulters. 24M default rate is **6.45%** (-22% below average).
- **Marital Status:**
  - Single applicants (`1`) have a **69.75%** share among 24M defaulters (default rate = **8.64%**), whereas married applicants (`2`) default at **7.51%**.

*Visual reference:* [`eda_plots/fig4_application_channel_and_marital_risk.png`](./eda_plots/fig4_application_channel_and_marital_risk.png).

### 2.4 Statistical Consistency Between 12M and 24M Risk Drivers

To assess whether early defaults (12M) and late defaults (24M) share common structural risk drivers, univariate ROC-AUC was computed for all 24 baseline attributes against both targets:

| Feature | Univariate AUC (12M Default) | Univariate AUC (24M Default) | Risk Trend |
| :--- | :--- | :--- | :--- |
| **`Age (in months)`** | **0.5651** | **0.5422** | Younger $\to$ Higher Risk |
| **`Residence Period (in months)`** | **0.5560** | **0.5464** | Shorter Tenancy $\to$ Higher Risk |
| **`Declared Number of Borrowings`** | **0.5493** | **0.5498** | More Existing Loans $\to$ Higher Risk |
| **`Residence Type`** | **0.5466** | **0.5328** | Rental/Dorm $\to$ Higher Risk |
| **`Residence Ownership Status`** | **0.5452** | **0.5364** | Non-Owner $\to$ Higher Risk |
| **`Application Channel`** | **0.5370** | **0.5326** | Mobile (iPhone) $\to$ Higher Risk |
| **`Home Phone Available`** | **0.5362** | **0.5298** | No Landline $\to$ Higher Risk |
| **`Business Entity Type`** | **0.5340** | **0.5339** | Sole Proprietorship $\to$ Higher Risk |
| **`Declared Borrowing Amount`** | **0.5281** | **0.5407** | Higher Debt $\to$ Higher Risk |
| **`Rent Burden`** | 0.5083 | **0.5196** | Higher Rent $\to$ Higher Risk |
| **`Total / Declared Income`** | 0.5048 | **0.5181** | Lower Income $\to$ Higher Risk |

- **Spearman Rank Correlation:** **$\rho = 0.6843$, $p = 2.259 \times 10^{-4}$**.
- **Conclusion:** The rank order of risk drivers between 12-month and 24-month defaults is statistically indistinguishable at $p < 0.001$. This strongly validates the **Stage-1 Auxiliary Model Hypothesis**:
  - We can train an auxiliary model on all 205,637 customers using 5-fold cross-validation to predict `12-Month Default Flag`.
  - The resulting out-of-fold probability `oof_pred_12m` acts as an anchor risk score / credit rating for `train.csv` and `test.csv`.

*Visual reference:* [`eda_plots/fig5_risk_driver_correlation_12m_vs_24m.png`](./eda_plots/fig5_risk_driver_correlation_12m_vs_24m.png).

---

## Module 3: Static ($t=0$) vs. Dynamic ($t=12$) Feature Transitions

### 3.1 Overlapping Feature Transitions
Four attributes exist in both `customers.csv` ($t=0$) and `train.csv`/`test.csv` ($t=12$):

#### 1. Marital Status Transition ($t=0 \to t=12$)
| Transition ($t0 \to t12$) | Meaning | Record Count | Cohort Share | 24-Month Default Rate |
| :--- | :--- | :--- | :--- | :--- |
| `1 -> 1` | Remained Single | 62,164 | 66.14% | 8.63% |
| `2 -> 2` | Remained Married | 30,760 | 32.73% | 7.42% |
| `1 -> 2` | Got Married | 546 | 0.58% | 10.44% |
| **`2 -> 1`** | **Divorce / Separation** | **517** | **0.55%** | **13.15% (Risk Spike +77%)** |

#### 2. Insurance Type Transition ($t=0 \to t=12$)
| Transition ($t0 \to t12$) | Meaning | Record Count | Cohort Share | 24-Month Default Rate |
| :--- | :--- | :--- | :--- | :--- |
| `1 -> 1` | Retained Company Social Insurance | 58,383 | 62.12% | 8.29% |
| `3 -> 3` | Retained Company National Insurance | 23,330 | 24.82% | 7.84% |
| `4 -> 4` | Retained Self-Employed Insurance | 5,365 | 5.71% | 7.40% |
| **`1 -> 3`** | **Lost Corporate Job $\to$ National Insurance** | **1,726** | **1.84%** | **12.11% (Risk Spike +46%)** |
| **`1 -> 4`** | **Corporate Job $\to$ Self-Employed** | **246** | **0.26%** | **12.60% (Risk Spike +52%)** |
| `3 -> 1` | National $\to$ Corporate Social Insurance | 2,587 | 2.75% | 10.20% |

#### 3. Company Size Trajectory ($t=0 \to t=12$)
- **Stable Size:** 85,504 accounts (90.97%) $\to$ Default Rate = **7.92%**.
- **Downsized Company:** 3,778 accounts (4.02%) $\to$ Default Rate = **11.86%** (+50% increase).
- **Upgraded Company:** 4,705 accounts (5.01%) $\to$ Default Rate = **11.63%** (+47% increase).
- *Insight:* Any change in employer size is a proxy for job instability, probation risk, and cashflow disruption.

*Visual reference:* [`eda_plots/fig6_transition_heatmaps.png`](./eda_plots/fig6_transition_heatmaps.png).

### 3.2 Income Dynamics & Verification Interaction
Comparing `Total Annual Income` ($t=12$) with `Declared Annual Income` ($t=0$), segmented by `Income Proof Submitted`:

| `Income Proof Submitted` | Income Trend ($t0 \to t12$) | Account Count | Default Rate |
| :--- | :--- | :--- | :--- |
| **Proof NOT Submitted (`0`)** | Income Dropped (< -¥50k) | 4,681 | 10.25% |
| **Proof NOT Submitted (`0`)** | **Income Increased (> +¥50k)** | **8,954** | **11.20% (Maximum Risk)** |
| **Proof NOT Submitted (`0`)** | Income Stable (±¥50k) | 37,072 | 7.84% |
| **Proof Submitted (`1`)** | Income Dropped (< -¥50k) | 14,905 | 7.92% |
| **Proof Submitted (`1`)** | Income Increased (> +¥50k) | 17,717 | 7.92% |
| **Proof Submitted (`1`)** | Income Stable (±¥50k) | 10,658 | 7.48% |

- *Insight:* When borrowers claim higher income without submitting proof documents, their default rate surges to **11.20%**—a clear signal of adverse selection and unverified optimism.

*Visual reference:* [`eda_plots/fig7_income_dynamics_and_proof.png`](./eda_plots/fig7_income_dynamics_and_proof.png).

### 3.3 Temporal Consistency & Work Experience Anomalies
1. **Residence Period > Age:** **0 violations** (100% physically consistent).
2. **Work Experience > (Age - 180 months):** 88 accounts (0.09%) report work experience starting before age 15. Default rate is **10.23%**.
3. **Negative Work Experience:**
   - **Train Count:** 5,717 accounts (**6.08%** of train).
   - **Test Count:** 1,871 accounts (**5.97%** of test).
   - **Range:** `-1` to `-19` months.
   - **Default Rate:** **12.63%** when `Work Experience < 0` vs. **7.99%** when $\ge 0$.
   - **Risk Multiplier:** **+58.1% relative increase in default probability**.
   - *Domain Interpretation:* In Japanese loan servicing, negative tenure values often represent scheduled future start dates, probationary periods, or gaps between employment contracts.

*Visual reference:* [`eda_plots/fig8_negative_work_exp_and_temporal_anomalies.png`](./eda_plots/fig8_negative_work_exp_and_temporal_anomalies.png).

---

## Prioritized Feature Engineering Blueprint (Ready for Stage 2 Modeling)

The findings in Modules 1 to 3 directly yield the following high-priority engineered features:

| Priority | Feature Name | Formula / Definition | Rationale & Expected Gain |
| :---: | :--- | :--- | :--- |
| **P1** | `is_negative_work_experience` | `(Work Experience < 0).astype(int)` | Flags +58.1% relative risk spike (12.63% vs 7.99%). |
| **P1** | `stage1_auxiliary_risk_score` | 5-Fold OOF prediction of `12-Month Default Flag` trained on all 205k customers | Captures static application creditworthiness ($\rho = 0.684$ with 24M default). |
| **P1** | `marital_divorce_flag` | `(Marital_t0 == 2) & (Marital_t12 == 1)` | Captures divorce shock (13.15% default rate vs 7.42% baseline). |
| **P2** | `lost_corporate_insurance_flag` | `(Insurance_t0 == 1) & (Insurance_t12.isin([3, 4]))` | Captures loss of full-time corporate employment (12.11% - 12.60% default rate). |
| **P2** | `company_size_churn_flag` | `(Company_Size_t0 != Company_Size_t12).astype(int)` | Flags employment turnover instability (~11.75% default rate vs 7.92% stable). |
| **P2** | `unverified_income_surge` | `(Income_Proof == 0) & (Income_t12 > Income_t0 + 50000)` | Adverse selection flag (11.20% default rate). |
| **P3** | `rent_to_income_ratio` | `Rent_Burden / (Total_Annual_Income / 12 + 1)` | Direct measure of housing expense burden. |
| **P3** | `external_debt_to_income_ratio` | `Declared_Borrowing_Amount / (Declared_Annual_Income + 1)` | Measures pre-existing debt burden before AIFUL borrowing. |
| **P3** | `application_channel_risk_weight` | Target encoding / WoE on `Application Channel` | Differentiates iPhone (9.44%) from Contract Office (6.45%). |
| **P3** | `tenure_to_age_ratio` | `max(0, Work_Experience) / (Age_t12 - 180)` | Normalized career stability index. |

---

## Next Steps
In the subsequent modules (Modules 4, 5, and 6), we will explore:
1. De-cumulation of the 6-month borrowing and repayment sequences ($M_1 \dots M_6$).
2. Hidden delinquency detection at Month 12 (`Repayment Count == 0`).
3. Adversarial validation between `train.csv` and `test.csv`.
4. Full pipeline training using Stratified K-Fold LightGBM / CatBoost / XGBoost.
