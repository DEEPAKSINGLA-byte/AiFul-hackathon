# AIFUL 24-Month Default — Insights & Architecture Report (Harsh)

What was tried, what the data showed, what each model scored, and what did **not** work. All CV numbers are
out-of-fold (OOF) ROC-AUC on the 93,987 training rows; public scores are the Kaggle public leaderboard.
Only submissions made by **HARSHRAJ372008** are listed.

---

## 1. Headline results

| | Value |
|---|---|
| Best public score | **0.76736** — NN + LightGBM + CatBoost + DART blend (CV 0.75507) |
| Best CV | **0.75507** (same submission) |
| Raw-column LightGBM baseline | CV 0.72415 |
| Total CV gain from EDA-driven features + application data + ensembling | **+0.031** |
| Team best public (Deepak's 3-seed LightGBM, section 7) | 0.76836 — team rank **#7** |
| Leaderboard leader at last check | 0.76966 |

**CV tracks the public LB.** Across the blends the CV ordering and public ordering agree
(0.75456 → 0.76625, 0.75481 → 0.76712, 0.75507 → 0.76736), so CV is a trustworthy guide. The public LB itself is
noisy (≈ ±0.005 for an AUC on ~9k rows): gaps of a few 0.0001 between submissions are not meaningful.

---

## 2. Problem and data

- Revolving unsecured credit (AIFUL, Japan). Default = 3 consecutive missed monthly payments.
- Population: accounts opened in 2018, healthy at month 12. Target: `24-Month Default Flag` (default by month 24).
- `train.csv` 93,987 × 41 (8.27 % positive, 11 : 1), `test.csv` 31,330 × 40, `customers.csv` 205,637 × 27
  (application data for the **whole** 2018 cohort, including accounts excluded from train/test).
- Clean data: no missing values, no duplicate rows, all integer columns.

---

## 3. EDA — findings, ranked by impact

### 3.1 `ID` encodes the exact origination date
- `ID // 10000` takes exactly **365** values (21185…21549) → `day_of_year = ID // 10000 − 21184`.
  `ID % 10000` is a gap-free 1…N application counter within the day.
- Calendar check: Jan 1 (holiday) is the quietest day (85 applications), weekends are low, Mondays highest (36,463).
- Default rate by origination **day-of-month**: ≈ 7.6 % (days 1–10) vs ≈ 8.8 % (days 16–31).
  By month: Sep–Nov lower (7.3–7.8 %) than Jan–Aug (8.3–9.0 %).
- Most important consequence: day-of-month decides what the balance columns measure (3.2).

### 3.2 `Outstanding Loan Balance` is the month-end *after* the reference date (dictionary is wrong)
Correlation of each calendar-month balance change with each borrowing/repayment window:

| Loans opened on day | `Bal1M − Bal2M` vs window m1 | `Outstanding − Bal1M` vs window m1 |
|---|---|---|
| 1–3 | **0.93** | 0.20 (matches nothing observable) |
| 28–31 | — | **0.87** |

The only consistent reading: `Outstanding Loan Balance` is taken at the month-end **after** the reference date.
For a loan opened early in the month it contains up to ~30 days of **month-13 behaviour** that no other column shows.
It is present in both train and test, so it is usable for the competition score.

**Policy caveat:** a model meant to decide *exactly* at month 12 should not use a month-13 observation. If the
competition rules prohibit post-month-12 information (Deepak's report states this constraint), every pipeline that
uses `Outstanding Loan Balance` — ours and his (his "implied interest" and "balance trajectory" features are built on
`Outstanding − Bal1M`) — is affected equally. Confirm with the organisers before the final pick.

### 3.3 The balance is principal only → a flat balance means nothing was repaid
Repayments pay interest first and unpaid interest is not capitalised, so an unchanged balance = no principal repaid
and nothing drawn: a direct observation of delinquency.

| Situation | Default rate |
|---|---|
| No repayment in window m1 **and** flat balance | **46–66 %** (by day-of-month group) |
| No repayment in window m1, balance moved | 9–14 % |
| Repaid in m1 and balance moved | 5–6 % |
| Current flat-balance run = 0 months (n = 84,250) | 6.2 % |
| = 1 month (n = 8,035) | 17.1 % |
| = 2 months (n = 1,075) | **66.2 %** |
| = 3 months (n = 470) | **82.1 %** |
| No repayment in last 3 windows: flat vs moving | **85.7 %** vs 8.8 % |

"No repayment last month" (`Repayment Count (Past 1 Month) == 0`: n = 9,296, **26.2 %** vs 6.3 %, verified on the
data — the first EDA notebook's "31.3 % vs 7.2 %" was wrong) is ambiguous because of window timing; the flat-balance
flag resolves it. Zero repayments in the past **2** months: n = 1,853, **50.78 %**; fewer than 6 repayments in 6
months: n = 18,031, 18.78 %.

Caveat: flatness is strong *evidence* of a missed payment, not proof — equal snapshots can also come from offsetting
borrowing and repayment. The strongest features combine flatness with transaction counts and recent runs.

### 3.4 Balance/flow reconciliation recovers the interest rate
`interest ≈ Δbalance − (borrowed − repaid)`. On clean accounts the implied annual rate clusters at **18.3 %** with a
secondary mode at **15.4 %** — Japan's Interest Rate Restriction Act caps (20 % < ¥100k, 18 % ¥100k–1M, 15 % > ¥1M).
The rate tier is effectively a credit-limit tier.

### 3.5 Minimum-payment tiers
Modal single repayments step with balance: ¥4,000 (≤ ¥100k), ¥8,000 (≤ ¥200k), ¥11,000 (≤ ¥400k), ¥13,000 (≤ ¥500k),
~¥26,000 (¥700k–1M). 99.3 % of repayments are round thousands. Encoded as `min_pay()` for pay-to-minimum features.

### 3.6 Inferred credit limit (not a column, but recoverable)
Max balance bunches just under ¥100k / 300k / 500k / 1M.

| Max balance within 3 % below | n | Default rate |
|---|---|---|
| ¥100k | 11,708 | 11.7 % |
| ¥300k | 4,009 | 12.4 % |
| ¥500k | 11,637 | 9.8 % |
| ¥1M | 2,921 | 10.7 % |
| ¥200k (not a limit value) | 1,189 | 6.1 % |
| ¥400k (not a limit value) | 1,338 | 6.6 % |

Accounts sitting at their limit are riskier.

### 3.7 Data-dictionary errors
- `Declared Annual Income` is documented in ¥10,000 units but is stored in **JPY**: its ratio to month-12
  `Total Annual Income` has median exactly 1.00.
- `Rent Burden` is plain JPY too (median ¥45,000 for rental apartments), not ¥1,000 units.
- Values like ¥94.8 billion declared income are keying errors.

### 3.8 Negative `Work Experience` = a recent job change, not noise
5,717 rows (6.1 %). 73.3 % of them changed employer-size category since application (vs 4.9 % otherwise).
Default rate 12.63 % (negative) vs 7.99 % (non-negative); 9.0 % for 0–12 months, 7.7 % for > 12. Keep the value and
flag it — do not null it (the first EDA notebook nulled it). Clipping to ≥ 0 plus a flag is a separate ablation, not
the default; the exact semantics (future start date, probation, gap) remain unproven.

### 3.9 Changes between application and month 12
| Attribute changed | Share | Default changed vs unchanged |
|---|---|---|
| Marital status | 1.1 % | 11.8 % vs 8.2 % |
| Insurance type | 7.4 % | 10.2 % vs 8.1 % |
| Company size category | 9.0 % | 11.7 % vs 7.9 % |

Specific transitions (from the team EDA report — all re-verified on our data, exact match):

| Transition | n | 24-month default | Reference |
|---|---|---|---|
| Married → single (2 → 1) | 517 | **13.15 %** | persistently married 7.42 % |
| Corporate → national insurance (1 → 3) | 1,726 | 12.11 % | |
| Corporate → self-employed insurance (1 → 4) | 246 | 12.60 % | |
| Employer size code up (smaller firm) | 3,778 | 11.86 % | stable 7.92 % |
| Employer size code down (larger firm) | 4,705 | 11.63 % | stable 7.92 % |
| Income +> ¥50k, **unverified** | 8,954 | **11.20 %** | verified increase 7.92 % (n = 17,717) |

Any employer change — up *or* down — carries the risk, so a general churn flag beats a "downsizing" flag. Income growth
is risky only when unverified: test the interaction with `Income Proof Submitted`. These are observational rates; a
category transition is not proof of the life event (divorce, job loss) it suggests.

### 3.10 The 111k accounts excluded from train/test still carry signal
An auxiliary LightGBM trained on application fields to predict **12-month** default over all 205k accounts
(out-of-fold) scores **AUC 0.5976 on the 24-month target** without seeing a single 24-month label — as good as an
application-only model trained on the target itself (0.5995), with correlation only 0.625 between the two.
The team EDA report explains why it transfers: univariate application-feature risk rankings for 12-month default
(full cohort) and 24-month default (survivors) correlate at Spearman **ρ = 0.6843** (p = 2.3 × 10⁻⁴) — early and
late default share most of their application-time drivers. (ρ is a correlation between feature rankings, not a
model AUC.) Scores for downstream training rows must always be out-of-fold. Whether they add value on top of the
full behavioural feature set is disputed — see 7.3.

### 3.11 Round-2 behavioural patterns (credit-risk practice)
- **Borrowing to pay is *protective* here** (counter to the textbook): 0 such months → 9.5 % default, 4+ → 4.9 %.
  Active revolvers are healthy; the risky customers are the ones who *stopped* drawing (maxed out / cut off).
- Repayment trend (recent vs older repayments) is the strongest new univariate signal (AUC 0.584).
- Interest-only months (4 → 30 % default, n = 20) and repayments below the interest due (17.2 %, n = 320) are strong but rare.
- Chained month-13 reconstruction beats the simple estimate univariately (AUC 0.561 vs 0.501).
- **None of these improved the model** (section 6) — the trees already derive them from the monthly columns.

### 3.12 Domain ratio: Japan's *Sōryō Kisei* (total-volume regulation)
Under the 2010 Money Lending Business Act amendment, consumer lenders may not lend beyond **1/3 of annual income**
across all money lenders. The team report builds `soryo_kisei_headroom = income/3 − balance − declared external debt`
and a breach flag (+0.00059 AUC in its ablation). The law is real; whether it binds each account here (exemptions,
the bank-loan exclusion, which income figure the lender used) is not observable — treat it as an empirical ratio.

### 3.13 Things that are *not* there (negative results)
| Check | Result |
|---|---|
| Neighbouring IDs share outcomes (batch / fraud ring) | No — lag-1 target autocorrelation 0.0025; neighbour-rate AUC 0.496 |
| Duplicate customers | None in train/test |
| Train/test shift | None — adversarial-validation AUC **0.5009**; max KS 0.0134, nothing survives Bonferroni |
| Payday vs origination timing | No signal |
| Trailing empty rows in `train.csv` (team report: 93,990 rows incl. 3 with missing `ID`) | Not in our copy — 93,987 rows, 0 missing IDs. Keep a "drop rows with missing ID" step in loaders anyway |
| Grouped CV by origination-ID quintile (first EDA notebook) | 0.74558 vs 0.74581 stratified — gap 0.00023 |

The team report quotes adversarial AUC 0.5075 against our 0.5009 (different feature sets); both mean "no usable
shift" — but an AUC near 0.5 shows low distinguishability, it does not guarantee CV = leaderboard.

→ Random stratified K-fold is the right validation scheme.

---

## 4. Feature engineering (`features.py`, 157 model columns)

| Family | Examples |
|---|---|
| Raw month-12 columns (39) | balances, cumulative borrowing/repayment windows |
| Application columns (22) | prefixed `app_` where they overlap with month-12 columns |
| Decoded date | `orig_doy`, `orig_dom`, `orig_dow`, `orig_month`, `post_ref_days` |
| Monthly increments | de-nested borrow/repay amount & count per month (m1…m6) |
| Flat-balance delinquency | `flat_k0…k5`, `flat_run_recent`, `norepay_run_recent`, `norepay_m1_and_flat0` |
| Post-reference (month 13) | `post_ref_netflow_est/rel`, `flat0_x_postdays`, `missed_run_unified`, chained `m13_flow_chain` |
| Payment timing | `pay_late_share_m1…m3`, `chain_abs_err` |
| Interest reconciliation | `interest_implied_5m`, `rate_implied` |
| Minimum payment | `pay_to_min_m1…m3`, `months_below_min`, `months_at_min` |
| Inferred limit | `limit_inferred`, `util_inferred`, `headroom`, `at_limit` |
| Trajectory | `bal_slope`, `bal_std`, `bal_chg_6m_rel` |
| App vs month-12 | `chg_*`, `we_negative`, `inc_ratio_m12_vs_app`, debt/income ratios |
| Cohort auxiliary scores | `aux_def12`, `aux_closed` (out-of-fold models on all 205k accounts) |

### Feature-family ablation (5-fold LightGBM, fixed folds, single seed)

| Feature set | OOF AUC | Δ vs base |
|---|---|---|
| Raw train columns | 0.72415 | −0.01327 |
| + application columns (**BASE**) | 0.73742 | 0 |
| BASE + date | 0.73852 | +0.00111 |
| BASE + monthly increments | 0.73704 | −0.00037 |
| BASE + **flat-balance delinquency** | **0.74921** | **+0.01179** |
| BASE + **post-reference month 13** | **0.74544** | **+0.00803** |
| BASE + interest reconciliation | 0.73913 | +0.00171 |
| BASE + minimum payment | 0.73781 | +0.00039 |
| BASE + inferred limit | 0.73831 | +0.00089 |
| BASE + trajectory | 0.73868 | +0.00126 |
| BASE + app vs m12 changes / ratios | 0.73804 | +0.00062 |
| BASE + all families | 0.75069 | +0.01327 |
| BASE + all families + cohort aux scores | **0.75134** | **+0.01393** |

The two discoveries about the balance columns (3.2, 3.3) deliver most of the gain.

---

## 5. Model architecture

```
train/test ──┐
             ├─ join customers.csv (app_ prefixes) ──┐
customers ───┤                                       ├─ features.build() → 157 columns
             └─ aux LightGBMs on 205k cohort (OOF) ──┘
                                │
          fixed StratifiedKFold (5 folds local / 10 folds Kaggle, seed 42)
                                │
   ┌──────────┬──────────┬──────┴─────┬──────────┬──────────────┐
 LightGBM   XGBoost   CatBoost      DART     PyTorch MLP   (RealMLP — prepared)
 (GBDT)     (hist)    (cat feats)  (LGBM)   (embeddings)
   └──────────┴──────────┴────────────┴──────────┴──────────────┘
                 OOF + test predictions per model, seed-averaged
                                │
          rank-normalise → weight search on OOF → monotone Platt calibration
                                │
                    submissions/<timestamp>_<mix>_cv<score>.csv
```

### Model configurations and scores

| Model | Key settings | OOF AUC |
|---|---|---|
| LightGBM (local, 5-fold) | lr 0.01, 63 leaves, depth 8, min_child 300, colsample 0.3, λ 10, 5 seeds | **0.75423** |
| XGBoost (local) | lr 0.02, depth 5, min_child_weight 10, colsample 0.4, λ 5, γ 0.5, 3 seeds | 0.75328 |
| CatBoost (local) | lr 0.03, depth 6, l2 5, rsm 0.5, 11 native categoricals, 3 seeds | 0.75296 |
| DART (LightGBM) | lr 0.05, drop 0.1, skip 0.5, 1,500 trees, 2 seeds | 0.75074 |
| LightGBM (Kaggle, 10-fold, Optuna) | tuned shape, lr 0.01, 5 seeds | **0.75588** ¹ |
| XGBoost (Kaggle, 10-fold, Optuna, GPU) | tuned, 3 seeds | **0.75520** ¹ |
| CatBoost (Kaggle, 10-fold, Optuna, GPU) | tuned, 3 seeds | **0.75445** ¹ |
| Deepak's 3-seed LightGBM, ported (`model/train_deepak.py`) | his recipe + 11 interaction features + native categoricals, per-seed folds, on our 157 features | 0.75408 |
| PyTorch MLP (Kaggle GPU) | 512-256-128, BatchNorm, SiLU, dropout 0.3, categorical embeddings, per-fold quantile→normal scaling + re-standardisation, AdamW + OneCycle, early stopping on AUC, 5 seeds | 0.74662 |
| WOE scorecard + logistic regression | 20 quantile bins/feature fitted in-fold, L2 C = 0.05 | 0.74019 |

¹ 10-fold models train on 90 % of rows per fold, so their OOF is not strictly comparable with 5-fold numbers.

### Hyperparameter scan (LightGBM, 5-fold, lr 0.02)

| Config | OOF AUC |
|---|---|
| 31 leaves, min_child 80, colsample 0.5 | 0.75251 |
| 15 leaves, min_child 200, colsample 0.3 | 0.75335 |
| 7 leaves, min_child 300 | 0.75258 |
| **63 leaves, depth 8, min_child 300, colsample 0.3, λ 10** | **0.75382** |
| 31 leaves, colsample 0.2, L1 2 | 0.75253 |
| 15 leaves, path_smooth 10 | 0.75192 |
| Chosen config at lr 0.01 | 0.75374 (vs 0.75316 at lr 0.02, same seed) |

Model correlations (OOF ranks): LightGBM–XGBoost 0.990, LightGBM–CatBoost 0.973, LightGBM–DART 0.959,
CatBoost–DART 0.923. The more two models disagree, the more blending them helps — which is why DART and the NN earn
weight despite lower individual scores.

---

## 6. Experiments that did **not** help (all on fixed folds)

| Experiment | Result | Verdict |
|---|---|---|
| Drop redundant cumulative-window columns | 0.75235 vs 0.75316 | worse |
| Chained month-13 / payment-timing features | 0.75316 vs 0.75316–0.75382 | neutral (trees already recover it) |
| WOE scorecard in the blend | +0.00001 at 5 % weight, worse beyond | no value (corr 0.88 with LightGBM) |
| DART alone | 0.75013 | weaker alone; useful only as a blend member |
| Round-2 behavioural features, all (3 seeds) | 0.75384 vs 0.75451 | worse |
| Round-2 behavioural features, top 10 (3 seeds) | 0.75389 vs 0.75451 | worse |
| `extra_trees` (3 seeds) | 0.75280 vs 0.75451 | worse |
| Feature selection, keep top 60 % (in-fold importance) | 0.75239 | worse |
| Feature selection, keep top 80 % | 0.75402 | worse |
| Heavier regularisation (31 leaves, min_child 800, λ 50) | 0.75407 | worse |
| Data augmentation (SMOTE / mixup / pseudo-labels) | not run — little evidence it helps GBDT AUC; risk of inflated CV | skipped |

**Conclusion:** the tree models are saturated on this feature set — adding, removing or regularising features moves
CV by ±0.0005 (noise). The remaining lever is **model diversity** in the ensemble.

---

## 7. Team pipeline comparison — Deepak's report (`REPORT.md`, merged here)

Deepak's pipeline (run on a 28-vCPU remote host) reached the **team's best public score, 0.76836**, putting the team at
**#7**. It builds on this repo's features ("Harsh + domain features", 171 columns) plus its own domain set.

### 7.1 His 23-experiment ablation (5-fold stratified, seed 42, LightGBM)

| Experiment | # feats | OOF AUC | Δ vs base | OOF PR-AUC |
|---|---|---|---|---|
| 0 Baseline (raw + application) | 64 | 0.73692 | 0 | 0.31735 |
| 1 + Delinquency flags (`delinq_1m/2m/3m`, `ever_delinq_6m`) | 73 | 0.73687 | −0.00005 | 0.31743 |
| 2 + De-cumulated monthly series | 94 | 0.73731 | +0.00039 | 0.31793 |
| 3 + **Balance trajectories** (`bal_slope_6m`, `bal_chg_6m`, `bal_to_max`, `bal_to_desired_limit`) | 75 | **0.74241** | **+0.00549** | 0.32855 |
| 4 + Work-experience anomalies | 68 | 0.73757 | +0.00065 | 0.31734 |
| 5 + Life & job transitions | 71 | 0.73724 | +0.00032 | 0.31832 |
| 6 + Income dynamics & proof | 72 | 0.73722 | +0.00030 | 0.31619 |
| 7 + Debt burden & *Sōryō Kisei* headroom | 76 | 0.73751 | +0.00059 | 0.31845 |
| 8 + **Implied interest rate** (`Bal0 − Bal1 + Repay1 − Borrow1`) | 67 | **0.74302** | **+0.00610** | **0.34494** |
| 9F Core triad (1 + 2 + 3) | 114 | 0.74077 | +0.00385 | 0.32877 |
| 9G All validated domain FE | 145 | 0.74299 | +0.00607 | 0.32891 |
| 10A–C + stage-1 aux scores only | 65–66 | 0.73671–0.73708 | −0.0002…+0.0002 | — |
| 10D All FE + both aux scores | 147 | 0.74157 | +0.00465 (−0.00142 vs 9G) | 0.32779 |
| CatBoost (147 feats) | 147 | 0.74259 | +0.00567 | 0.32670 |
| XGBoost CPU hist | 147 | 0.72821 | −0.00871 | 0.31629 |
| Rank blend LGB .40 / CAT .54 / XGB .06 | 147 | 0.74405 | +0.00713 | 0.32945 |

### 7.2 His models

| Model | Settings | OOF AUC | Public |
|---|---|---|---|
| **3-seed LightGBM** (`seed_blend_experiment.py`) | depth 7, 40 leaves, min_child 80, colsample 0.50, λ 2, lr 0.025, subsample 0.8, early stop 200; seeds 42/100/2026, **different fold split per seed**; native LightGBM categoricals (13 cols incl. Auto-Debit, Income Proof); 171 + 11 interaction features (payday distance, repay/borrow-to-income, 1/3-income utilisation, delinquency × overleverage / unverified income / negative work exp., delinquency momentum) | **0.75456** (PR-AUC 0.36645) | **0.76836** |
| CatBoost | depth 6, l2 5, lr 0.03, 2,500 iters | 0.75180 | — |
| Bayesian target-encoded pipeline | OOF smoothed TE (m = 30) on 6 categorical pairs | 0.74817 | 0.76660 (× Harsh blend) |
| Apex blend | 0.45 LGB-3seed + 0.35 TE + 0.20 CatBoost, Platt-calibrated | — | 0.76779 |

Rank correlations (his report): LGB-3seed vs Harsh base 0.980, vs CatBoost 0.978, vs TE pipeline 0.943.

Ported onto our feature cache (`model/train_deepak.py`, original in `Deepak's Codebase/` (clone of branch `deepak`, git-ignored)), his recipe scores
**0.75408** OOF (vs 0.75456 on his own 171 features) and receives ~5 % weight in the 9-model ensemble.

### 7.3 Reading the two pipelines together

1. **Both pipelines' biggest wins are the same hidden signal.** His "implied interest" (+0.0061) and "balance
   trajectory" (+0.0055) features use `Outstanding − Bal1M` — the month-13 observation (3.2). Our flat-balance (+0.0118)
   and post-reference (+0.0080) families exploit it explicitly. His handcrafted delinquency flags on repayment
   *windows* alone add nothing (−0.00005) — consistent with our finding that windows are ambiguous without the balance.
2. **Auxiliary cohort scores: the two pipelines disagree** — he measured −0.00142 (on top of 145 features), we measured
   +0.00065 to +0.0015. Both are single-seed and within noise; treat the aux scores as neutral, not as a key feature.
3. **Why his 3-seed LightGBM scores higher on public with a slightly lower CV** (0.75456 vs our blend 0.75507):
   0.001 public is within leaderboard noise, but it is also a genuinely *different* model — native categorical
   splits, wider column sampling (0.50 vs our 0.30), lighter L2 (2 vs 10), depth 7, different folds per seed. That
   makes it the best blend partner we have (rank correlation 0.980 with our pipeline).
4. **XGBoost underperformed in his setup (0.728)** — ours reaches 0.7533 local / 0.7552 tuned, so the gap is
   configuration, not the algorithm.
5. Native LightGBM categoricals and per-seed fold reshuffling are the two ideas worth porting into our pipeline.

---

## 8. Submissions (HARSHRAJ372008 only)

| # | File | Composition | CV OOF AUC | Public LB |
|---|---|---|---|---|
| 1 | `submission.csv` (first) | LightGBM 70 % + XGBoost 30 % | 0.75432 | 0.76670 |
| 2 | `submission.csv` → `1016_2142_cat25-lgb65-xgb10_cv0.75456.csv` | LightGBM 65 / CatBoost 25 / XGBoost 10 | 0.75456 | 0.76625 |
| 3 | `1016_2304_lgb45-cat35-dart20_foldavg_cv0.75481.csv` | LightGBM 45 / CatBoost 35 / DART 20, fold-averaged test preds | 0.75481 | 0.76712 |
| 4 | `1016_2305_lgbfull45-cat35-dart20_fullrefit_cv0.75481.csv` | same, LightGBM refit on 100 % of train | 0.75481 | 0.76693 |
| 5 | `1016_1822_nn100_nnonly_cv0.74662.csv` | PyTorch MLP only | 0.74662 | 0.76004 |
| 6 | `1016_1824_nn15-cat25-lgb35-dart25_blend_cv0.75507.csv` | MLP 15 / CatBoost 25 / LightGBM 35 / DART 25 | 0.75507 | **0.76736** |
| 7 | **`1017_0122_ens-all_k10_lgb47-k10_cat25-k10_xgb11-loc_dart7-knn_nn6_cv0.75640.csv`** | **Bagged ensemble selection over 9 models:** Kaggle-10fold LightGBM 47 / CatBoost 25 / XGBoost 11, local DART 7, MLP 6, Deepak-port LightGBM 5 | **0.75640** | *pending* |

Notes:
- #1 → #2: CV +0.0002 but public −0.0005 — a direct example of public-LB noise.
- #3 vs #4: fold-averaged vs full-data refit are near-identical (rank correlation 0.99945); averaging them would not help.
- #6: a weaker standalone model (MLP, 0.7466) still lifts the blend because its errors differ from the trees'.
- All submitted files are probabilities calibrated on OOF (mean ≈ 8.3 %), so they are safe if the metric were log-loss.

---

## 9. Tooling and reproducibility

| Path | Purpose |
|---|---|
| `features.py` | all feature engineering (`build(df)`) |
| `advanced_eda.ipynb` | evidence for every EDA finding + ablation, executed |
| `model/prep.py` → `model/cache.pkl` | assembles matrices + OOF auxiliary scores |
| `model/train.py <lgb\|xgb\|cat\|dart\|woe>[full] <seeds>` | trains a family on fixed folds, saves OOF/test `.npy` |
| `model/blend.py [tag] [models]` | grid-weighted rank blend → new file in `submissions/` + `LOG.csv` row |
| `model/blend_multi.py` | Caruana ensemble selection (bagged) across local + Kaggle prediction sets |
| `kaggle_train.ipynb` | GBDT pipeline for Kaggle: 10-fold, Optuna, XGBoost/CatBoost on GPU first |
| `kaggle_nn.ipynb` | PyTorch MLP (+ RealMLP) on GPU, blends with attached GBDT predictions |
| `model/build_kaggle.py` | regenerates both notebooks from `features.py` + `model/kaggle_*_body.py` |
| `submissions/LOG.csv` | every submission with CV and public score |

---

## 10. Next steps

0. ✅ Done: ensemble selection over 9 prediction sets → CV **0.75640** (submission #7). Part of the jump is the 10-fold
   models' slightly optimistic OOF (90 % training rows per fold) — validate on the public LB.
1. **Blend with Deepak's 3-seed LightGBM** (best public 0.76836, rank correlation 0.980 with ours). Needs his OOF
   predictions (`oof` + `test` arrays in train/test row order) so `model/blend_multi.py` can weight it on CV rather
   than guessing weights from the public LB.
2. **Port his two structural differences** into our LightGBM: native categorical features and a different fold split
   per seed — cheap, and they add diversity.
3. **Ensemble selection over all prediction sets** (local 5-fold LightGBM/XGBoost/CatBoost/DART + Kaggle 10-fold
   tuned LightGBM/XGBoost/CatBoost + MLP) with `model/blend_multi.py`. The Kaggle models are individually stronger
   (0.7559 / 0.7552) and trained on different folds/params — the most promising remaining gain.
4. **RealMLP** (NeurIPS 2024, `pytabkit`) in `kaggle_nn.ipynb` with Internet on — a second diverse neural model.
5. Confirm with the organisers whether `Outstanding Loan Balance` (month-13 information) is allowed (3.2).
6. Choose final submissions by **CV**, not public score; keep one tree-only and one NN-blend submission as a hedge for
   the private leaderboard.
