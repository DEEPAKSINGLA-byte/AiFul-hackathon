# AIFUL Credit Default Prediction Hackathon
## Grandmaster Exploratory Data Analysis Report: Complete Modules 1 to 6
**Author:** Grandmaster Data Scientist  
**Repository:** `Pranay9565/aiful-hackathon-code` (Branch: `deepak`)  
**Datasets Analyzed:** `customers.csv`, `train.csv`, `test.csv`  
**Associated Notebook:** [`EDA_Modules_1_to_3.ipynb`](./EDA_Modules_1_to_3.ipynb) (Contains all 6 modules)  
**Saved Visualizations:** [`eda_plots/`](./eda_plots/) (Figures 1 through 14)

---

## Executive Summary & Critical Schema Revelations

1. **The Scale Trap Disproven Empirically:**
   - **Data Dictionary Ambiguity:** The data dictionary notes that `Declared Annual Income` is in units of ¥10,000 and `Rent Burden` is in units of ¥1,000.
   - **Empirical Reality:** Inspecting the raw distributions proves that `Declared Annual Income` in `customers.csv` has a median of **¥3,000,000** (5th percentile = ¥1,000,000, 95th percentile = ¥6,900,000) and `Rent Burden` has a median of **¥11,000** (mean = ¥54,708). **Both are already scaled in standard JPY.** Multiplying `Declared Annual Income` by 10,000 would erroneously produce an astronomical median income of ¥30 Billion.
2. **Strict Survivorship Architecture ($t=0 \to t=12 \to t=24$):**
   - The total borrower universe consists of **205,637** customers who originated loans in 2018.
   - **19,900 customers (9.68%)** defaulted within the first 12 months (`12-Month Default Flag == 1`).
   - **60,420 customers (29.38%)** exited prior to Month 12 via full repayment or voluntary closure.
   - The remaining **125,317 active survivors** at Month 12 are cleanly partitioned into:
     - **`train.csv`:** 93,987 accounts (75.000%) with target `24-Month Default Flag` (default rate = **8.27%**).
     - **`test.csv`:** 31,330 accounts (25.000%).
3. **Cumulative Monotonicity & Discrete Monthly De-cumulation:**
   - All 4 cumulative sequences (`Additional Borrowing Amount`, `Additional Borrowing Count`, `Repayment Amount`, `Repayment Count`) exhibit **100% strict monotonicity (0 violations across all 93,987 rows)**.
   - De-cumulating these into discrete monthly windows ($M_1 \dots M_6$) enables velocity and acceleration modeling.
4. **Implied Interest Burden Matches Japanese Statutory Caps:**
   - Applying dynamic balance accounting ($\text{Interest}_t = \text{Balance}_t - \text{Balance}_{t-1} + \text{Repayments}_t - \text{Borrowings}_t$) yields a median implied annualized interest rate of **19.63%**, perfectly aligning with the Japanese statutory cap of 18.0%–20.0% under the Money Lending Business Act. Defaulting accounts experience significantly higher implied interest strain (**22.85% vs. 19.54%**).
5. **Hidden Delinquency at Reference Date ($t=12$) is the Single Strongest Default Predictor:**
   - Borrowers with `Outstanding Loan Balance > 0` and **1 missed payment** (`Repayment Count (Past 1 Month) == 0`) have a **26.15% default rate (3.16x baseline)**.
   - Borrowers with **2 missed payments** (`Repayment Count (Past 2 Months) == 0`) have a **50.78% default rate (6.14x baseline)**—over half of these accounts default by Month 24.
6. **Zero Covariate Shift Confirmed via Adversarial Validation:**
   - A 5-Fold LightGBM classifier distinguishing `train.csv` from `test.csv` achieves an **AUC of 0.50179**, confirming that train and test distributions are statistically identical. Local cross-validation will reliably translate to test leaderboard performance.
7. **5-Fold Stratified LightGBM Baseline Model:**
   - Out-of-fold validation achieves **ROC-AUC = 0.73256** and **PR-AUC = 0.31160** (3.77x improvement over 8.27% random chance).
   - Top 4 most critical features by model gain are time-series repayment behaviors: `Repayment Count (Past 3 Months)`, `Repayment Count (Past 2 Months)`, `Repayment Amount (Past 1 Month)`, and `Repayment Amount (Past 2 Months)`.

---

## Module 1: Schema Audit, Join Integrity & Survivorship Analysis

### 1.1 Dataset Schema & Memory Audit
| Dataset | Row Count | Column Count | Memory Footprint | Duplicate IDs | Target Present |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`customers.csv`** | 205,637 | 27 | 42.36 MB | 0 | `12-Month Default Flag` |
| **`train.csv`** | 93,987 | 41 | 29.41 MB | 0 (2 duplicate rows removed) | `24-Month Default Flag` |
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
- **Negative Values:**
  - Found strictly in `Work Experience (months)`: 5,717 rows in train (**6.08%**), 1,871 rows in test (**5.97%**), spanning values from `-1` to `-19` months.

---

## Module 2: Target Variable & Early vs. Late Default Comparison

### 2.1 Target Variable Class Imbalances
- **`customers.csv` (12-Month Default):** Non-Default = 185,737 (90.32%), Default = 19,900 (9.68%), Imbalance Ratio = **9.33 : 1**.
- **`train.csv` (24-Month Default):** Non-Default = 86,216 (91.73%), Default = 7,771 (8.27%), Imbalance Ratio = **11.09 : 1**.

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

*Visual reference:* Saved in [`eda_plots/fig3_demographic_distributions_by_cohort.png`](./eda_plots/fig3_demographic_distributions_by_cohort.png).

### 2.3 Categorical Risk Factors: Application Channel & Marital Status
- **Application Channel Default Rates in `train.csv`:**
  - `iPhone (17)`: **9.44%** ($n = 29,880$)
  - `Android (18)`: **8.38%** ($n = 31,399$)
  - `PC (1)`: **7.34%** ($n = 25,662$)
  - `Contract Office (20)`: **6.45%** ($n = 7,046$)
  - *Finding:* Mobile applicants (specifically iPhone) present 46.4% higher relative default risk than in-person contract office applicants.
- **Marital Status Default Rates in `train.csv`:**
  - `Single (1)`: **8.65%** ($n = 62,710$)
  - `Married (2)`: **7.52%** ($n = 31,277$)

*Visual reference:* Saved in [`eda_plots/fig4_application_channel_and_marital_risk.png`](./eda_plots/fig4_application_channel_and_marital_risk.png).

### 2.4 Statistical Consistency of Early vs. Late Risk Drivers
- Across all 24 common application features, the univariate ROC-AUC for predicting 12-Month default versus 24-Month default exhibits a **Spearman rank correlation of $\rho = 0.6843$ ($p = 2.259 \times 10^{-4}$)**.
- *Strategic Takeaway:* The relative importance of application features is highly preserved across early and late default horizons. Training an auxiliary out-of-fold Stage-1 classifier on `customers.csv` will provide strong predictive lift for Stage-2 modeling.

*Visual reference:* Saved in [`eda_plots/fig5_risk_driver_correlation_12m_vs_24m.png`](./eda_plots/fig5_risk_driver_correlation_12m_vs_24m.png).

---

## Module 3: Static ($t=0$) vs. Dynamic ($t=12$) Feature Transitions

### 3.1 Life Transitions & Socioeconomic Churn
Tracking customer status changes from loan origination ($t=0$) to the 12-month reference date ($t=12$):

1. **Marital Status Transitions:**
   - Stable Married (`2 -> 2`): 32.73% of cohort $\implies$ **7.42% default rate** (Lowest risk).
   - Stable Single (`1 -> 1`): 66.14% of cohort $\implies$ **8.63% default rate**.
   - Single to Married (`1 -> 2`): 0.58% of cohort $\implies$ **10.44% default rate**.
   - **Married to Single (`2 -> 1`, Divorce):** 0.55% of cohort $\implies$ **13.15% default rate** (+77.2% relative spike).
2. **Insurance Type Transitions:**
   - Stable Corporate Employee (`1 -> 1`): 58.74% of cohort $\implies$ **7.55% default rate**.
   - Stable National Health (`3 -> 3`): 25.10% of cohort $\implies$ **9.25% default rate**.
   - **Loss of Corporate Coverage (`1 -> 3`):** 0.90% of cohort $\implies$ **12.11% default rate**.
   - **Shift to Association Insurance (`1 -> 4`):** 0.44% of cohort $\implies$ **12.60% default rate**.
3. **Company Size Churn:**
   - Stable Company Size: 84.87% of cohort $\implies$ **7.92% default rate**.
   - Moved to Smaller Firm: 7.78% of cohort $\implies$ **11.75% default rate**.
   - Moved to Larger Firm: 7.35% of cohort $\implies$ **11.76% default rate**.

*Visual reference:* Saved in [`eda_plots/fig6_transition_heatmaps.png`](./eda_plots/fig6_transition_heatmaps.png).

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

*Visual reference:* Saved in [`eda_plots/fig7_income_dynamics_and_proof.png`](./eda_plots/fig7_income_dynamics_and_proof.png).

### 3.3 Temporal Consistency & Work Experience Anomalies
- **Residence Period > Age:** **0 violations** (100% physically consistent).
- **Negative Work Experience:**
  - **Train Count:** 5,717 accounts (**6.08%** of train).
  - **Test Count:** 1,871 accounts (**5.97%** of test).
  - **Range:** `-1` to `-19` months.
  - **Default Rate:** **12.63%** when `Work Experience < 0` vs. **7.99%** when $\ge 0$ (**+58.1% relative increase**).

*Visual reference:* Saved in [`eda_plots/fig8_negative_work_exp_and_temporal_anomalies.png`](./eda_plots/fig8_negative_work_exp_and_temporal_anomalies.png).

---

## Module 4: Cumulative Monotonicity, Monthly Sequences & Implicit Interest Burden

### 4.1 Strict Monotonicity Audit
All cumulative metrics were audited row-by-row across `train.csv` ($n=93,987$):
- **Additional Borrowing Amount:** **0 violations** (100% strictly non-decreasing).
- **Additional Borrowing Count:** **0 violations** (100% strictly non-decreasing).
- **Repayment Amount:** **0 violations** (100% strictly non-decreasing).
- **Repayment Count:** **0 violations** (100% strictly non-decreasing).

### 4.2 De-cumulated Monthly Sequences ($M_1 \dots M_6$)
Using the relation $M_1 = \text{Past 1 Month}$ and $M_k = \text{Past } k \text{ Months} - \text{Past } (k-1) \text{ Months}$, discrete monthly values were extracted for Months 7 through 12.
- Borrowers who default exhibit a clear divergence in monthly behavior starting around Month 10: repayment amounts begin decaying while borrowing frequencies spike as credit limits are tapped.

*Visual reference:* Saved in [`eda_plots/fig9_time_series_trajectories.png`](./eda_plots/fig9_time_series_trajectories.png).

### 4.3 Implied Interest Burden Estimation
Using dynamic balance conservation:
$$\text{Interest Charge}_{t} = \text{Balance}_{t} - \text{Balance}_{t-1} + \text{Repayment Amount}_{t} - \text{Additional Borrowing}_{t}$$
$$\text{Annualized Interest Rate} = \left(\frac{\text{Interest Charge}_{t}}{\text{Balance}_{t-1}}\right) \times 12 \times 100$$

- **Audit Sample:** Evaluated on 42,441 active accounts with continuous positive balance.
- **Median Implied Monthly Interest Charge:** **¥6,108**.
- **Overall Median Implied Annual Interest Rate:** **19.63%**.
  - *Domain Validation:* Matches the statutory cap of **18.0%–20.0%** stipulated by Japan's Money Lending Business Act for consumer loans.
- **Default vs. Non-Default Comparison:**
  - Non-Default Accounts (`0`): **19.54%** median annualized rate.
  - Default Accounts (`1`): **22.85%** median annualized rate (+3.31% higher, reflecting delinquency penalty fees and maximum statutory tier charges).

*Visual reference:* Saved in [`eda_plots/fig10_implied_interest_burden.png`](./eda_plots/fig10_implied_interest_burden.png).

---

## Module 5: Credit Caps, Hidden Delinquency & Financial Strain

### 5.1 Hidden Delinquency at Reference Date ($t=12$)
Because the dataset censors explicit late fee tags, missed payment delinquency was audited directly:
- **Baseline Average Default Rate:** **8.27%** ($n = 93,987$).
- **Ever Delinquent in Past 6 Months** (`Repayment Count < 6` with active balance):
  - Count: $n = 18,031$ (**19.18%** of train).
  - Default Rate: **18.78%** (**2.27x risk multiplier**).
- **1-Month Delinquent at Month 12** (`Repayment Count (Past 1 Month) == 0` with active balance):
  - Count: $n = 9,296$ (**9.89%** of train).
  - Default Rate: **26.15%** (**3.16x risk multiplier**).
- **2-Months Delinquent at Month 12** (`Repayment Count (Past 2 Months) == 0` with active balance):
  - Count: $n = 1,853$ (**1.97%** of train).
  - Default Rate: **50.78%** (**6.14x risk multiplier**).
  - *Critical Rule:* A borrower active at Month 12 who has not made a repayment in the last 2 consecutive months has an outright >50% probability of formal default by Month 24.

*Visual reference:* Saved in [`eda_plots/fig11_hidden_delinquency_risk.png`](./eda_plots/fig11_hidden_delinquency_risk.png).

### 5.2 Credit Caps & Debt-to-Income Clustering
- **Outstanding Loan Balance:** Clusters heavily at standardized credit thresholds: **¥100,000**, **¥300,000**, **¥500,000**, and **¥1,000,000**.
- **External DTI Ratio:** Borrowers defaulting at Month 24 exhibit elevated external debt-to-income burdens at origination.

*Visual reference:* Saved in [`eda_plots/fig12_credit_limits_and_debt_ratios.png`](./eda_plots/fig12_credit_limits_and_debt_ratios.png).

---

## Module 6: Adversarial Validation & Baseline LightGBM Model Benchmark

### 6.1 Adversarial Validation (Covariate Shift Audit)
- A 5-Fold LightGBM classifier was trained to distinguish `train.csv` (label 0) from `test.csv` (label 1) using all common numerical features.
- **Adversarial Validation ROC-AUC:** **0.50179** (effectively 0.50 random guessing).
- **Conclusion:** There is **zero detectable distribution drift** between the training and test cohorts. Local cross-validation will cleanly generalize without train/test split discrepancies.

*Visual reference:* Saved in [`eda_plots/fig13_adversarial_validation.png`](./eda_plots/fig13_adversarial_validation.png).

### 6.2 5-Fold Stratified LightGBM Baseline Model Benchmark
- **Cross-Validation Scheme:** 5-Fold Stratified K-Fold on `train.csv`.
- **Full Out-Of-Fold ROC-AUC:** **0.73256**
- **Full Out-Of-Fold PR-AUC:** **0.31160** (vs. 0.0827 baseline, **3.77x enrichment**).

### 6.3 Top 10 Features by Gain Importance
| Rank | Feature | Total Gain Importance | Domain Category |
| :---: | :--- | :--- | :--- |
| **1** | `Repayment Count (Past 3 Months)` | 9,378.99 | Dynamic Repayment Velocity |
| **2** | `Repayment Count (Past 2 Months)` | 7,881.70 | Hidden Delinquency Signal |
| **3** | `Repayment Amount (Past 1 Month)` | 5,855.39 | Recent Liquidity Commitment |
| **4** | `Repayment Amount (Past 2 Months)` | 5,066.59 | Liquidity Trajectory |
| **5** | `Age (in months)` | 4,471.47 | Core Demographic |
| **6** | `Balance 3 Months Ago` | 4,247.61 | Debt Exposure Trajectory |
| **7** | `Work Experience (months)` | 4,245.17 | Employment Stability / Anomaly |
| **8** | `Balance 2 Months Ago` | 3,847.06 | Debt Exposure Trajectory |
| **9** | `Residence Period (in months)` | 3,749.52 | Residential Stability |
| **10** | `Total Annual Income` | 3,636.11 | Financial Capacity ($t=12$) |

*Visual reference:* Saved in [`eda_plots/fig14_baseline_lightgbm_importance.png`](./eda_plots/fig14_baseline_lightgbm_importance.png).

---

## Complete Modeling Blueprint & Hackathon Roadmap

### 1. High-Leverage Engineered Features
1. **Delinquency State Indicators:**
   - `is_delinquent_1m`: `(Balance > 0) & (Repayment_Count_1M == 0)` (3.16x risk).
   - `is_delinquent_2m`: `(Balance > 0) & (Repayment_Count_2M == 0)` (6.14x risk).
   - `missed_payment_ratio_6m`: `1.0 - (Repayment_Count_6M / 6.0)`.
2. **Dynamic Trajectory & Velocity Features:**
   - `repayment_velocity_diff`: `Repayment_Amt_M1 - Repayment_Amt_M2`.
   - `borrowing_acceleration`: `Borrowing_Amt_M1 - Borrowing_Amt_M2`.
   - `implied_interest_rate_m1`: Dynamic interest estimation.
3. **Transition & Churn Features:**
   - `divorce_flag`: `(Marital_t0 == 2) & (Marital_t12 == 1)` (13.15% default rate).
   - `loss_corporate_insurance`: `(Insurance_t0 == 1) & (Insurance_t12 == 3)` (12.11% default rate).
   - `is_negative_work_exp`: `(Work_Exp < 0)` (+58.1% risk spike).
   - `unverified_income_increase`: `(Proof == 0) & (Income_t12 > Income_t0 + 50000)` (11.20% default rate).
4. **Stage-1 Auxiliary Risk Meta-Feature:**
   - Train a 5-Fold LightGBM on all 205,637 customers predicting `12-Month Default Flag` using strictly $t=0$ features.
   - Inject the out-of-fold probability (`stage1_default_prob`) as an anchor feature into the Stage-2 model.

### 2. Validation & Ensembling Architecture
- **Validation:** 5-Fold Stratified K-Fold on `train.csv` stratified on `24-Month Default Flag`.
- **Model Diversity:**
  - **LightGBM:** Fast tree boosting with histogram binning.
  - **CatBoost:** Native handling of categorical transitions and high-cardinality categories.
  - **XGBoost:** Exact greedy split finding for complex interaction surfaces.
- **Blending / Stacking:** Weighted rank average or logistic regression metamodel blending the OOF probability predictions across models.
