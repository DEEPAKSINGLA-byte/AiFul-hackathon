# AIFUL 24-Month Default Prediction — EDA Plot Report

This report summarizes only the EDA plots shared in the conversation. Values read from chart labels or visually estimated from lines are marked as approximate. These plots show associations and diagnostics; they do not by themselves prove causation or that a feature improves out-of-fold model performance.

## 1. `fig01_population_funnel_selection_bias(2).png`

**Population funnel and selection bias**

- Original cohort: 205,637 customers.
- Active and eligible at Month 12: 125,317 (60.9%); these form the train/test population.
- Early paid, closed, or exited: 60,420 (29.4%).
- Defaulted in the first 12 months: 19,900 (9.7%).
- The active-at-Month-12 cohort appears older by median age than the early-exit and early-default cohorts.

**Interpretation:** The model estimates later default risk among customers still eligible at Month 12, not default risk for every original applicant. Application-time patterns estimated on the full cohort may not transfer unchanged to the eligible population.

## 2. `fig02_missingness_sentinel_risk_profiles(1).png`

**Sentinel/missing-value groups and work experience**

- The left panel compares default rates for sentinel/missing-value groups with non-sentinel groups. Some features show visible differences, but the direction varies by feature.
- The report/plot does not establish from the image alone how every sentinel category was encoded. Verify the legend and exact code before interpreting individual bars.
- In the work-experience panel, observed default risk is highest for negative work-experience values (about 12.6%), then generally decreases as non-negative work experience increases (to about 6.7% for over 120 months).

**Interpretation:** Preserve original work-experience values and test a separate negative-value indicator. Do not automatically convert negative values to zero or missing. For sentinel features, check counts, raw values, definitions, and default rates before feature engineering.

## 3. `fig04_univariate_risk_curves_with_ci(1).png`

**Univariate risk curves with 95% Wilson confidence intervals**

- **Age:** Observed default rate generally declines with age; the curve is around 9–10% among younger customers and lower among older groups.
- **Outstanding balance:** The curve is irregular at low balance values and settles around 8.6–8.7% at higher displayed balances. Sparse bins may explain some spikes.
- **Total annual income:** Extreme values stretch the x-axis and make the low-income region difficult to interpret. Units and outliers need auditing.
- **Repayment amount in the past month:** Several higher repayment amounts correspond to lower observed default rates. The very high rate at a low repayment amount may depend on a small or unusual group; sample counts are not displayed in this plot.

**Interpretation:** Age and recent repayment amount appear informative, but the chart bins need counts and ideally confidence intervals with adequate sample sizes. Audit income units and outliers before drawing conclusions. Univariate associations do not guarantee an AUC improvement.

## 4. `fig05_feature_correlation_heatmap.png`

**Spearman rank correlation among selected predictors**

- Current and historical balance snapshots are highly correlated with one another.
- Total annual income and declared annual income are almost perfectly rank-correlated.
- One- and six-month repayment amounts are positively correlated with each other and with balance measures.
- Age and work experience are positively correlated.
- Declared borrowing amount has weaker relationships with many of the other displayed features.

**Interpretation:** Several inputs carry overlapping information, but correlation alone is not a reason to delete them from LightGBM. Temporal changes, slopes, volatility, and flat-balance runs may carry information not captured by snapshot levels. This heatmap is predictor-to-predictor correlation; it does not show correlation with the default target.

## 5. `fig06_2d_interaction_heatmaps.png`

**Balance or debt-to-income group × recent repayment trajectory**

- In the balance interaction chart, the `Repay_Drop` column has high observed default rates across balance quintiles (about 12.6–18.5%).
- Within the highest balance quintile, the displayed rate is about 18.5% for `Repay_Drop` versus 6.9% for `Repay_Surge`.
- In the debt-to-income interaction chart, `Repay_Drop` rates range from about 14.2% to 19.6%; the highest displayed cell is 19.6% for `Exceeds_1/3 (Q5)`.
- Some cells have relatively low sample counts, and confidence intervals are not shown.

**Interpretation:** Recent repayment deterioration may be more informative when considered together with balance or debt burden. Verify the definitions and directions of the repayment trajectory groups. Treat the smallest cells cautiously; test interactions with matched cross-validation folds rather than assuming they improve the model.

## 6. `fig07_temporal_balance_repayment_trajectories(1).png`

**Six-month balance trajectories and net debt flow**

- The median balance for defaulters is above the non-defaulter median through the displayed months.
- Both groups' median balances increase by roughly ¥40,000 from Month −6 to Month 0; the chart does not show that defaulters' balances rise dramatically faster.
- The right panel defines net flow as borrowing minus repayments. Both groups have negative displayed median net flow.
- Near Month −1, the median is approximately −¥2,000 for defaulters versus −¥5,000 for non-defaulters.

**Interpretation:** The flow plot suggests repayments exceed borrowing for both groups, with a smaller net repayment margin among defaulters near the reference point. The title “Draw More Than Repay” conflicts with the negative plotted values. Verify signs, units, monthly alignment, and whether borrowing/repayment columns are monthly increments or overlapping cumulative windows.

## 7. `fig08_forensic_implied_interest_and_apr_audit.png`

**Inferred APR distribution and clipping artifact**

- The unclipped inferred-rate distribution has a concentration around 18–20%, but also negative values and a long right tail extending beyond 50%.
- The second panel clips values to the range [0, 50]. This causes artificial spikes at 0% and 50% because every out-of-range value is mapped to a boundary.

**Interpretation:** The feature is inferred from balance flows, not directly observed contractual APR. Extreme or negative rates can arise from timing misalignment, missing transactions, fees, small starting balances, inconsistent units, or formula errors. Audit the formula and timing before trusting it. If clipping is tested, compare it with raw values and explicit below-zero/above-cap indicators using the same validation folds.

## 8. `fig09_credit_limits_and_soryo_kisei_headroom.png`

**Balance clustering and debt-to-income regulatory proxy**

- The balance histogram shows clusters near round thresholds, especially ¥100,000 (5,544 accounts) and ¥500,000 (3,735 accounts), using the plotted ±¥2,000 bands.
- The chart does not prove these thresholds are actual approved credit limits; balances and credit limits are different quantities.
- The displayed default rate is 7.86% for the “within 1/3 limit” group and 9.61% for the “exceeds 1/3 limit” group, compared with a portfolio rate of 8.27%.
- The debt-to-income/headroom variable is a proxy, not a definitive legal assessment. The graph does not display group counts.

**Interpretation:** Inferred-limit and debt-burden features are candidates for controlled tests, not verified facts about approved limits or legal eligibility. Check monetary units, group definitions, counts, and whether the feature uses only permitted information.

## 9. `fig10_adversarial_validation_and_id_decoding.png`

**Origination-month distribution and train/test KS statistics**

- Train and test percentages by decoded origination month appear very similar.
- Most displayed per-feature Kolmogorov–Smirnov statistics are below the chart's 0.01 reference line, although a few appear to exceed it.
- The KS chart checks one feature at a time; it cannot establish that all multivariate relationships are identical.
- The conclusion depends on the ID-to-date decoding being correct. Similar month proportions do not prove the exact sampling procedure was random or stratified.

**Interpretation:** The plots suggest limited broad univariate train/test shift under the tested features, but they do not prove the absence of distribution shift. Reproduce the date decoding and calculate adversarial validation under a documented, leakage-safe setup.

## 10. `fig11_model_calibration_and_reliability_diagrams.png`

**Reliability diagram and confusion matrix**

- The raw blend and cross-calibrated curve both lie broadly near the ideal calibration diagonal.
- Both displayed Brier scores are 0.0635 to four decimals, so the figure does not show a measurable improvement from calibration at that precision.
- At the probability threshold 0.0827, the chart reports: TN 66,026; FP 20,190; TP 4,674; FN 3,097.
- From those counts, approximate recall is 60.1%, precision 18.8%, false-negative rate 39.9%, and false-positive rate 23.4% among actual non-defaulters.

**Interpretation:** Calibration and discrimination are different. The threshold is not automatically optimal just because it equals the portfolio default rate. Choose thresholds based on the costs of false positives and false negatives. Verify that calibration curves use genuinely held-out predictions and that calibration fitting does not leak validation labels.

## 11. `fig12_feature_importance_fold_stability.png`

**LightGBM five-fold gain importance**

- `Repayment Amount (Past 1 Month)` has the largest displayed gain importance by a substantial margin.
- `implied_interest_m1` is the second-largest feature.
- Repayment amount over six months, borrowing in the past month, work experience, age, income, historical balances, and the headroom proxy also appear among the leading features.
- The chart reports rank concordance of 0.982 across five folds, suggesting similar importance ordering between folds under the displayed statistic.

**Interpretation:** Gain importance shows how the model used features in its splits; it does not establish causality or the AUC loss from removing a feature. Correlated predictors may share importance, and leakage can also produce stable importance. Audit temporal validity, then perform ablations or held-out permutation tests.

## 12. `fig13_subgroup_performance_and_fairness.png`

**Subgroup ROC-AUC and calibration bias**

- The displayed subgroup ROC-AUC ranges from approximately 0.694 for negative work experience to about 0.773 for low-income customers; the portfolio benchmark shown is 0.755.
- The “debt exceeds limit” subgroup has an AUC around 0.720, and the high-income subgroup around 0.736.
- The calibration-bias panel shows overprediction for some groups and underprediction for others.
- The bias axis and plotted values require verification: values shown around ±0.15 would represent ±15 percentage points if they are raw probability differences, whereas the title/axis uses “% points.”
- Sample counts and uncertainty intervals are not displayed.

**Interpretation:** Performance differs across displayed subgroups and deserves investigation, but this plot alone does not establish a statistically reliable or legally meaningful fairness problem. Verify group definitions, sample counts, confidence intervals, and calibration-bias units before interpreting or acting on the result.

## 13. `matrix_combination_saturation_curve.png`

**Cumulative matrix-block addition and marginal AUC gain**

- The displayed OOF ROC-AUC rises from 0.6346 at B1 to 0.7327 at B2, then improves more gradually.
- The best plotted point is B10 at approximately 0.7470.
- B7, B11, and B12 reduce the cumulative score in the displayed sequence; several later gains are small.
- The plot does not define the content of each B1–B12 block, so individual blocks cannot be linked to specific feature families from this image alone.

**Interpretation:** The tested sequence shows diminishing returns and a possible saturation point around B9–B10. The small difference between the last few blocks may be validation noise. Repeatedly choosing blocks using the same folds can overfit model selection; confirm the chosen set on an independent holdout or with nested cross-validation.

## 14. `stepwise_feature_addition_curve.png`

**Forward stepwise feature addition**

- The displayed peak is ROC-AUC 0.73514 at 20 features.
- Adding repayment amount in the past month gives the largest early improvement in the displayed sequence.
- The corrected inferred-interest feature and later features provide smaller, mixed gains.
- Some steps reduce the score, and the curve broadly plateaus after the peak.

**Interpretation:** The graph identifies a promising shortlist in this particular experiment, not a universally optimal 20-feature set. Forward selection on repeated folds can overfit the validation data. Compare the selected subset against the full feature set using an independent evaluation. Do not compare its AUC directly with the matrix-block curve or other reports unless their data rows, folds, feature pipelines, and model settings match.

## Overall EDA conclusions

1. The target cohort is selected: the model concerns accounts still eligible at Month 12, not the entire original applicant population.
2. Recent repayment behavior, especially repayment deterioration combined with balance or debt burden, is a strong candidate signal in the plotted group rates.
3. Balance history contains overlapping information, but trajectories and flat-balance patterns may still provide useful signals.
4. The inferred-interest feature requires a formula and timing audit; clipping creates artificial boundary spikes.
5. Balance clusters do not prove actual credit limits, and the statutory headroom variable is only a proxy.
6. The displayed train/test diagnostics suggest similar univariate distributions, but do not prove no distribution shift.
7. Feature-importance, subgroup, calibration, and feature-selection results require validation checks before being treated as reliable conclusions.
8. The potential use of balance information recorded after the Month 12 cutoff remains a critical unresolved issue. Separate strict-cutoff and competition-permitted analyses until the rules and timestamps are confirmed.
9. Reported scores across these plots belong to different experiments unless identical rows, folds, features, seeds, and model configurations are verified. Do not compare them directly by visual inspection alone.
