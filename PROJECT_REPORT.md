# Exchange Rate Volatility & Cambodian Export Risk
### Unified Final Project Report & Study Guide — AI101 (Artificial Intelligence) + AI102 (Machine Learning)

**Data Span:** February 2006 – August 2026 (243 monthly observations)  
**Instructor:** Chen Sovann  
**Project Folder:** [fx_exports_project](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project)  
**Interactive App:** [app.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/app.py)

---

## 1. Executive Summary & Plain-English Story

### What question does this project answer?
> **When global currency exchange rates become unstable or shift sharply against the US Dollar, do Cambodian exports slow down — and can we combine Machine Learning (AI102) and Classical AI (AI101) to predict export risk and run explainable "what-if" scenarios?**

Think of this project like a **weather forecast app — except for Cambodian exports instead of rain**:
- **Exchange rate** = the price of one currency in terms of another (e.g., how many Euros equal \$1 USD).
- **Volatility** = how wildly and unpredictably that rate bounces up and down from day to day. Low volatility means calm and predictable; high volatility means unstable and risky.
- **Export stress** = a month where Cambodia's year-over-year (YoY) export growth slows down sharply (below +5% YoY) or turns negative (contraction, below 0% YoY).

### Why do exchange rates matter if Cambodia exports in US Dollars?
Almost all Cambodian merchandise exports (garments, footwear, travel goods, bicycles, rice, rubber) are invoiced in **US Dollars (USD)**, and the National Bank of Cambodia (NBC) keeps **USD/KHR** tightly managed. Still, exchange-rate movements hit Cambodian exporters through **three real channels**:

1. **Buyer Currencies (`USD/EUR`, `USD/JPY`, `USD/CNY`):** A European jacket buyer earns **Euros**, not Dollars. Because Cambodian factories charge in **USD**, when `EUR` swings wildly or weakens against `USD`, Cambodian goods become unpredictable or more expensive in Euros — pushing buyers to delay or cut orders.
2. **Competitor Currencies (`USD/VND`, `USD/THB`, `USD/CNY`):** Cambodia competes directly with **Vietnam, Thailand, and China**. When those neighbors' currencies weaken against the USD, their factories become cheaper for foreign buyers, while dollarized Cambodia **cannot devalue** to stay competitive.
3. **Local Costs (`USD/KHR`):** Agricultural exporters (rice, cassava, rubber) often pay local farmers and transport in **Riel** while earning **USD** abroad, making any sudden Riel swing squeeze margins.

> [!NOTE]
> **Key takeaway from our real data:** Pure FX volatility alone is a weak standalone predictor of monthly export slowdowns (`ROC-AUC ≈ 0.42–0.55`), because big macroeconomic and policy shocks (like **COVID-19 lockdowns** and **2014 garment strikes**) move trade far more than exchange rates. When combined with **prior export momentum** (`exports_yoy_lag1`), simple regularized/probabilistic models reach **0.63–0.65 ROC-AUC** out-of-sample — beating a neural network on this small 243-row dataset. Meanwhile, our **Bayesian Network + Logic Rule engine** turns currency shocks into transparent, interactive "what-if" risk probabilities (`18.6%` calm → `30.8%` Euro shock → `56.9%` compound shock) and plain-English policy advice.

### System Architecture

```mermaid
flowchart LR
    IMF["IMF IMTS API<br/>(Monthly Exports, USD)"] --> PREP["prepare_data.py<br/>(Clean, Volatility, Lags)"]
    YF["Yahoo Finance API<br/>(Daily FX Rates)"] --> PREP
    PREP --> CSV["cambodia_fx_exports.csv<br/>(243 Months, 80 Cols)"]
    CSV --> ML["ml_models.py — AI102<br/>(5 Classifiers + TimeSeriesSplit)"]
    CSV --> AI["ai_reasoning.py — AI101<br/>(Bayesian Network + Logic Rules)"]
    ML --> APP["app.py<br/>(3-Tab Streamlit Dashboard)"]
    AI --> APP
```

---

## 2. Exact Concept Mapping to Both Classes

Every part of this project deliberately maps back to concepts taught in your two course folders (`ai/` and `ml/`):

| Course & Module | Course Concept | How It Is Implemented Here | Source File |
| :--- | :--- | :--- | :--- |
| **AI101** · [Module1.pdf](file:///Users/chanpanha/Desktop/ai-tgi-fp/ai/Module1.pdf) | Pandas data cleaning, EDA, and project workflow | Cleaning IMF + Yahoo Finance time series; Tab 1 visual EDA; structured baseline + error analysis | [prepare_data.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/prepare_data.py) |
| **AI101** · [Module 3.pdf](file:///Users/chanpanha/Desktop/ai-tgi-fp/ai/Module%203.pdf) | Propositional / First-Order Logic rules | 6 declarative rules (`R1`–`R6`) translating FX evidence & risk probabilities into policy recommendations | [ai_reasoning.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/ai_reasoning.py) |
| **AI101** · [Module 4.pdf](file:///Users/chanpanha/Desktop/ai-tgi-fp/ai/Module%204.pdf) | Probability axioms, Bayes' rule, inference by enumeration | Exact marginalization over all 324 discrete states supporting `"Unknown"` partial evidence | [ai_reasoning.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/ai_reasoning.py) |
| **AI101** · [Module 5.pdf](file:///Users/chanpanha/Desktop/ai-tgi-fp/ai/Module%205.pdf) | Bayesian Networks (DAG + CPTs + `NetworkX`) | 6-node causal DAG learned with Laplace smoothing (`α = 1.0`) and rendered via `NetworkX` | [ai_reasoning.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/ai_reasoning.py) |
| **AI102** · [Module1 (2).pdf](file:///Users/chanpanha/Desktop/ai-tgi-fp/ml/Module1%20%282%29.pdf) | Supervised framing, interpretability, production mindset | Clean binary stress targets; live dashboard; transparent data caveats and model limits | [app.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/app.py) |
| **AI102** · [Module2.pdf](file:///Users/chanpanha/Desktop/ai-tgi-fp/ml/Module2.pdf) | Logistic Regression, `Pipeline`, `TimeSeriesSplit`, ROC/PR/F1 | Leak-free `Pipeline(StandardScaler, Estimator)` evaluated on 5 chronological future folds | [ml_models.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/ml_models.py) |
| **AI102** · [Module3.pdf](file:///Users/chanpanha/Desktop/ai-tgi-fp/ml/Module3.pdf) | Naïve Bayes, Decision Trees (`ccp_alpha`), SVMs | Compares `GaussianNB`, pruned `DecisionTreeClassifier`, and calibrated RBF `SVC` | [ml_models.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/ml_models.py) |
| **AI102** · [Module4.pdf](file:///Users/chanpanha/Desktop/ai-tgi-fp/ml/Module4.pdf) | Bias–variance, L2 regularization, MLP, honest limits | Logistic L2 `alpha` sweep (`0.01 → 200`), `MLPClassifier(hidden_layer_sizes=(16,))`, honest small-data analysis | [ml_models.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/ml_models.py) |

---

## 3. Data Sources, Cleaning & Feature Engineering

All data is fetched automatically by [prepare_data.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/prepare_data.py) from two free public sources (no API keys required).

### 3.1 Source 1: IMF International Trade in Goods (IMTS)
- **File saved:** [imf_exports_raw.csv](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/data/imf_exports_raw.csv) (`260 rows × 8 cols`, `2005-01` to `2026-08`)
- **Metric:** Monthly merchandise exports of Cambodia, Free on Board (FOB), converted to **USD millions**
- **World exports range:** `\$216.2M` (min) · `\$866.1M` (median) · `\$4,017.7M` (max) per month
- **Missing data:** `0` missing values for World, USA, Euro Area, China, Vietnam, and Japan; `4` missing months for Thailand (`256` rows)

**Cambodia's Top Export Partners (2024–2026 monthly average):**

| Export Partner | Avg Monthly Exports (USD M) | Share of World Total |
| :--- | :---: | :---: |
| **World Total** | **\$2,541.2M** | **100.0%** |
| **USA** | \$1,058.8M | 41.7% |
| **Euro Area** | \$361.0M | 14.2% |
| **Vietnam** | \$305.3M | 12.0% |
| **China** | \$151.4M | 6.0% |
| **Japan** | \$131.1M | 5.2% |
| **Thailand** | \$64.9M | 2.6% |

### 3.2 Source 2: Yahoo Finance Daily Exchange Rates
- **File saved:** [fx_monthly_raw.csv](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/data/fx_monthly_raw.csv) (`264 rows × 20 cols`)
- **Daily coverage (`2005-01-03` to `2026-12-25`):** `EURUSD=X` (5,702 days), `CNY=X` (5,720), `THB=X` (5,701), `VND=X` (5,727), `KHR=X` (5,692), `JPY=X` (5,702)
- **Direction standardization:** `EURUSD=X` is inverted (`1 / close`) so **every** currency is expressed as **foreign currency per 1 USD**. That way, a *positive* MoM % change always means the foreign currency **weakened** against the USD (the USD got stronger).

### 3.3 How Monthly Realized Volatility Is Calculated
For each currency inside each calendar month (requiring at least 10 valid trading days), we compute daily log returns $r_t$ and annualize their standard deviation:

$$r_t = \ln\!\left(\frac{e_t}{e_{t-1}}\right), \qquad \sigma_{\text{annual}} = \text{std}(r_t) \times \sqrt{252} \times 100\%$$

Here, `252` is the standard number of trading days in a year. Multiplying by `100` expresses volatility as an easy-to-read **annualized percentage** (e.g., `7.5%` means typical annual swing amplitude of ~7.5%).

### 3.4 Data Cleaning & Quality Audit
Obvious single-day feed glitches (`|r_t| > 15%`) were removed before computing monthly volatility:
- **Glitch returns removed:** EUR `1`, CNY `0`, THB `0`, VND `16`, KHR `30`, JPY `2`
- Monthly exchange rate levels use the **monthly median** rather than the mean to prevent single-day price spikes from distorting MoM returns.

| Volatility Series | Min (%) | Median (%) | Max (%) | Modeling Status |
| :--- | :---: | :---: | :---: | :--- |
| `eur_vol` | 2.76 | 7.51 | 53.73 | Included |
| `cny_vol` | 0.16 | 2.52 | 48.21 | Included *(isolated `2011-07` spike)* |
| `thb_vol` | 1.74 | 7.41 | 40.59 | Included |
| `vnd_vol` | 0.29 | 8.24 | 51.05 | Included in `fx_vol_index` & BN |
| `jpy_vol` | 2.45 | 8.21 | 31.33 | Included |
| `khr_vol` | 1.96 | **15.36** | 61.27 | **Excluded** *(see warning below)* |
| `fx_vol_index` *(mean excl. KHR)* | 3.18 | 7.25 | 21.71 | Included |

> [!WARNING]
> **Critical Data Quality Finding (`KHR=X` Quote Noise):** Even after filtering `|r_t| > 15%` glitches, Yahoo Finance's `KHR=X` feed shows a **15.36% median annualized volatility** (rising to **22.36%** in 2025–2026). This is **not** real Cambodian macroeconomic instability — Cambodia's official NBC USD/KHR rate is tightly managed around 4,000–4,150. Thin liquidity causes Yahoo's retail quote feed to jump artificially between bid/ask/stale quotes. We intentionally display `khr_vol` in Tab 1 for transparency while **excluding it from `fx_vol_index` and ML training**. Similarly, `cny_vol` has an isolated spike of **48.21% in `2011-07`**, which later drives our largest false-alarm prediction error (Section 4.6).

### 3.5 Merged Modeling Dataset & Targets
- **File saved:** [cambodia_fx_exports.csv](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/data/cambodia_fx_exports.csv) (`243 rows × 80 cols`, `2006-02-01` to `2026-08-01`, **0 NaNs** in core columns)
- **Why YoY growth instead of raw USD exports?** Raw exports grow steadily from `~\$250M` in 2006 to `~\$3,000M+` in 2025–2026 and follow strong seasonal factory cycles. Measuring **Year-over-Year (YoY) % change** removes both the long-term upward trend and seasonal calendar spikes.
- **Why lagged features (`t-1`, `t-2`, `t-3`)?** Currency shocks don't cancel factory shipments the same afternoon — they show up in export data **1 to 3 months later**, once buyers react and new orders ship. Using only *past* information (`t-1` and earlier) also prevents look-ahead leakage.
- **Two binary classification targets:**
  - `export_slowdown` (**default**): `1` if `export_yoy_pct < 5.0%` else `0` → **73 stress months (30.0%)** vs. **170 normal months (70.0%)**
  - `export_contraction`: `1` if `export_yoy_pct < 0.0%` else `0` → **46 contraction months (18.9%)** vs. **197 normal months (81.1%)**

---

## 4. Part A — AI102 Machine Learning Methodology & Results

Implemented in [ml_models.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/ml_models.py).

### 4.1 Two Anti-Leakage Rules (From AI102 Module 2)
1. **Chronological `TimeSeriesSplit(n_splits=5)` — never random `KFold`:** With time-series data, shuffling rows randomly lets a model train on `2021` to "predict" `2020`, which artificially inflates accuracy. `TimeSeriesSplit` always trains strictly on the **past** and tests strictly on the **future**.
2. **`StandardScaler()` inside a `Pipeline`:** Computing mean and standard deviation on the whole dataset leaks future distribution information into training folds. Wrapping the scaler inside `Pipeline([("scaler", StandardScaler()), ("clf", ...)])` refits it separately inside every fold.

### 4.2 The Five Models Compared (Simple → Complex)
1. **Logistic Regression (Baseline):** Fits a weighted straight-line boundary converted to calibrated probabilities via the sigmoid function, with L2 regularization (`alpha=2.0`, `class_weight="balanced"`). Always the benchmark every complex model must beat.
2. **Gaussian Naïve Bayes:** Applies Bayes' theorem assuming each standardized feature follows a bell curve independently per class. Extremely data-efficient on small datasets.
3. **Pruned Decision Tree:** Learns simple human-readable `if/else` threshold splits, constrained by `max_depth=3`, `min_samples_leaf=8`, and cost-complexity pruning (`ccp_alpha=0.01`) to curb overfitting.
4. **SVM (RBF Kernel, Calibrated):** Finds a smooth maximum-margin nonlinear boundary in scaled space; wrapped with `CalibratedClassifierCV(..., cv=3, ensemble=False)` so it outputs proper probabilities (avoiding the deprecated `SVC(probability=True)` parameter in scikit-learn 1.10).
5. **Neural Network (`MLPClassifier`):** A single-hidden-layer network (`hidden_layer_sizes=(16,)`, L2 penalty `alpha=1.0`). Included to test whether a flexible neural network actually outperforms simpler classical models on 243 monthly rows.

### 4.3 Main Benchmark Results (5-Fold `TimeSeriesSplit`, FX + Export Momentum)

**Primary Target: `Export Slowdown` (`YoY < 5%`, 30.0% positive)**

| Model | ROC-AUC (mean ± std) | PR-AUC | F1 | Precision | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naïve Bayes** | **0.645 ± 0.107** | 0.504 | **0.470** | 0.403 | **0.596** | 0.640 |
| **Logistic Regression (Baseline)** | 0.629 ± 0.237 | 0.488 | 0.453 | **0.417** | 0.548 | 0.620 |
| **SVM (RBF, Calibrated)** | 0.605 ± 0.257 | **0.507** | 0.147 | 0.158 | 0.142 | 0.635 |
| **Neural Network (MLP)** | 0.582 ± 0.271 | 0.464 | 0.326 | 0.373 | 0.336 | **0.665** |
| **Decision Tree (Pruned)** | 0.579 ± 0.150 | 0.394 | 0.343 | 0.373 | 0.379 | 0.630 |

**Secondary Target: `Export Contraction` (`YoY < 0%`, 18.9% positive)**

| Model | ROC-AUC (mean ± std) | PR-AUC | F1 | Precision | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | **0.626 ± 0.187** | 0.375 | **0.357** | **0.283** | **0.616** | 0.570 |
| **Naïve Bayes** | 0.615 ± 0.148 | **0.395** | 0.323 | 0.281 | 0.454 | 0.680 |
| **SVM (RBF, Calibrated)** | 0.595 ± 0.182 | 0.361 | 0.000 | 0.000 | 0.000 | **0.800** |
| **Neural Network (MLP)** | 0.593 ± 0.169 | 0.342 | 0.174 | 0.259 | 0.152 | 0.765 |
| **Decision Tree (Pruned)** | 0.524 ± 0.078 | 0.248 | 0.210 | 0.236 | 0.276 | 0.595 |

> [!TIP]
> **Notice the classic imbalanced-data trap!** On `Export Contraction`, **SVM achieves the highest Accuracy (80.0%)** while having **F1 = 0.000** — it simply predicts "no contraction" every single time, and because 81% of months aren't contractions, accuracy looks deceptively great! That is exactly why AI102 Module 2 insists on reporting **ROC-AUC, PR-AUC, and F1** rather than accuracy alone.

### 4.4 Feature Ablation: FX Only vs. FX + Export Momentum
Comparing models trained **only** on FX volatility, FX returns, and seasonality against adding just one extra feature (`exports_yoy_lag1`):

**`Export Slowdown` (`YoY < 5%`):**

| Model | FX Only AUC | FX Only F1 | FX + Momentum AUC | FX + Momentum F1 | AUC Gain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Naïve Bayes** | 0.552 | 0.374 | **0.645** | **0.470** | **+0.093** |
| **Logistic Regression (Baseline)** | 0.458 | 0.347 | 0.629 | 0.453 | **+0.171** |
| **SVM (RBF, Calibrated)** | 0.442 | 0.000 | 0.605 | 0.147 | **+0.163** |
| **Neural Network (MLP)** | 0.415 | 0.129 | 0.582 | 0.326 | **+0.167** |
| **Decision Tree (Pruned)** | 0.449 | 0.298 | 0.579 | 0.343 | **+0.129** |

**What does this tell us honestly?**
- Using FX variables **alone** gives weak predictive power (near random `0.50` AUC, except Naïve Bayes at `0.552` on slowdown and `0.574` on contraction).
- Adding **export momentum (`exports_yoy_lag1`)** boosts every model by **+0.09 to +0.17 AUC**, showing that trade inertia (whether exports were already slowing down last month) is the strongest single signal, with currency movements acting as a secondary factor.

### 4.5 L2 Regularization Sweep (AI102 Module 4)
Sweeping Logistic Regression's L2 penalty `alpha` on `Export Slowdown` shows the classic bias–variance trade-off directly on real data:

| L2 Penalty (`alpha`) | Train ROC-AUC | CV ROC-AUC | Weight Norm `‖w‖₂` | Interpretation |
| :---: | :---: | :---: | :---: | :--- |
| `0.01` | 0.849 | 0.624 | 2.621 | Mild overfitting (largest weights) |
| `0.10` | 0.848 | 0.627 | 2.309 | Slight shrinkage |
| `0.50` | 0.848 | 0.626 | 1.960 | Balanced |
| `2.00` | 0.844 | 0.629 | 1.525 | Default baseline |
| **`10.00`** | **0.834** | **0.631** | **0.924** | **Best CV generalization** |
| `50.00` | 0.820 | 0.626 | 0.416 | Starting to underfit |
| `200.00` | 0.810 | 0.621 | 0.154 | Over-shrunk (high bias) |

As `alpha` grows, the weight vector shrinks smoothly from `2.621` down to `0.154` (suppressing noisy coefficients), Train AUC drops steadily, and **out-of-sample CV AUC peaks at `alpha = 10.0` (`0.631`)** before falling from underfitting.

### 4.6 What Drives the Prediction? (Standardized Logistic Weights)
Because all features are z-score standardized inside the `Pipeline`, the size of each coefficient shows its relative influence (positive = **higher** slowdown risk; negative = **lower** slowdown risk):

| Feature | Coefficient | Plain-English Reading |
| :--- | :---: | :--- |
| `Prior Export YoY Growth (t-1, %)` | **−1.122** | Strongest signal: fast export growth last month sharply lowers slowdown risk |
| `CNY Volatility (t-1, %)` | −0.497 | Affected by the `2011-07` spike coinciding with booming 2011 exports |
| `CNY/USD MoM % Change (t-1)` | **+0.291** | **Weaker Chinese Yuan → higher Cambodian slowdown risk** (cheaper rival & input shifts) |
| `EUR Volatility (t-1, %)` | −0.290 | High EUR volatility occurred in both 2008 downturn & strong rebounds |
| `JPY Volatility (t-1, %)` | **+0.276** | Unstable Japanese Yen → higher slowdown risk |
| `EUR/USD MoM % Change (t-1)` | **+0.194** | **Weaker Euro vs. USD → higher Cambodian slowdown risk** (EU buyers see pricier goods) |
| `THB/USD MoM % Change (t-1)` | −0.166 | Modest directional effect |
| `Seasonality (sin month)` | +0.150 | Mild annual calendar cycle |
| `Seasonality (cos month)` | +0.140 | Mild annual calendar cycle |
| `Composite FX Vol Index (3m avg)` | −0.042 | Near zero once individual currencies are included |
| `THB Volatility (t-1, %)` | +0.040 | Near zero standalone weight |

Notice the economically intuitive **direction-of-currency** result: **positive MoM changes in `CNY/USD` (+0.291) and `EUR/USD` (+0.194)** — meaning the **Euro or Yuan weakened against the US Dollar** — push Cambodian slowdown risk **up**, matching Cambodia's dollarized trade mechanics!

### 4.7 Error Analysis & Honest Limits
Across the 243 months, Cambodia's **worst actual YoY export drops** were:
- **2014 (`2014-09`: −38.3%, `2014-11`: −34.0%, `2014-12`: −32.6%, `2014-08`: −30.0%)** — major garment-sector wage strikes & post-election disruption (not an FX event).
- **2021 (`2021-07`: −29.8%, `2021-08`: −24.2%)** — Delta-variant COVID-19 factory & border lockdowns (not an FX event).

**Top Out-of-Fold Prediction Misses (`Export Slowdown`, Logistic Regression):**

| Month | Actual YoY | FX Vol Index | Actual | Pred Prob | Error Type | Context / Explanation |
| :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| `2011-08` | +29.2% | 10.81% | 0 | 1.000 | False Positive | Outlier `2011-07` `cny_vol` spike (48.2%) triggered extreme alarm |
| `2018-12` | +3.3% | 6.18% | 1 | 0.068 | False Negative | Mild slowdown after strong prior momentum; calm FX |
| `2012-08` | +20.7% | 9.92% | 0 | 0.927 | False Positive | Elevated post-2011 FX volatility while exports boomed |
| `2020-03` | −2.7% | 12.13% | 1 | 0.084 | False Negative | **COVID-19 onset** — sudden non-FX lockdown shock |
| `2012-11` | +39.4% | 9.83% | 0 | 0.879 | False Positive | High FX vol did not slow strong 2012 garment orders |
| `2013-04` | +30.7% | 14.03% | 0 | 0.872 | False Positive | Elevated THB/JPY vol while exports expanded rapidly |
| `2025-11` | −2.8% | 3.63% | 1 | 0.137 | False Negative | Calm FX environment; sudden non-FX contraction |

**Why didn't the Neural Network (MLP) win?**  
Directly echoing **AI102 Module 4 ("Honest Limits: when not to reach for a neural network")**, 243 monthly rows is very small tabular data. The MLP had lower ROC-AUC (`0.582`) and much higher fold-to-fold instability (`±0.271`) than **Naïve Bayes (`0.645 ± 0.107`)** and **Logistic Regression (`0.629`)**. Simple, well-regularized, explainable models are strictly better choices here.

---

## 5. Part B — AI101 Bayesian Network & Symbolic Logic Rules

Implemented in [ai_reasoning.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/ai_reasoning.py).

### 5.1 Why Add a Bayesian Network? (AI vs. ML)
- **ML models (`ml_models.py`)** are black- or gray-box predictors that require every input feature to be filled in to output a probability.
- A **Bayesian Network** encodes explicit **cause-and-effect structure** as a Directed Acyclic Graph (DAG), stores readable **Conditional Probability Tables (CPTs)** learned from history, and lets users leave any subset of inputs as **`"Unknown"`** — rigorously summing them out via **exact inference by enumeration**.

### 5.2 DAG Structure & Joint Factorization

```mermaid
flowchart TD
    E["EUR_Vol (t-1)<br/>Low / Med / High"] --> F["FX_Pressure (3m avg)<br/>Low / Med / High"]
    C["CNY_Vol (t-1)<br/>Low / Med / High"] --> F
    R["Regional_Vol: THB/VND (t-1)<br/>Low / Med / High"] --> F
    F --> S["Export_Slowdown (t)<br/>Normal / Slowdown"]
    M["Prior_Momentum (t-1)<br/>Weak / Strong"] --> S
```

By the conditional independence assumptions of this DAG, the full joint distribution factorizes cleanly as:

$$P(E, C, R, M, F, S) = P(E)\,P(C)\,P(R)\,P(M)\,P(F \mid E, C, R)\,P(S \mid F, M)$$

Every CPT row is learned directly from `cambodia_fx_exports.csv` with **Laplace smoothing (`α = 1.0`)** so rare combinations never collapse to a false `0%` probability. All `3 × 3 × 3 × 2 × 3 × 2 = 324` joint states are enumerated instantaneously (~1 ms) during every Streamlit click.

**Data-Driven Tertile Cutoffs (Annualized Volatility %):**

| Node | Low | Medium | High |
| :--- | :---: | :---: | :---: |
| `EUR_Vol` | ≤ 6.49% | 6.49% – 8.84% | > 8.84% |
| `CNY_Vol` | ≤ 1.84% | 1.84% – 3.51% | > 3.51% |
| `Regional_Vol` (`½·(THB+VND)`) | ≤ 5.88% | 5.88% – 10.17% | > 10.17% |
| `FX_Pressure` (`fx_vol_index_roll3`) | ≤ 6.51% | 6.51% – 8.48% | > 8.48% |

### 5.3 Verified "What-If" Scenario Results
Baseline historical probability (`Export Slowdown`): **30.0% raw** (`30.9%` BN prior with Laplace smoothing).

| Scenario | Evidence Set | `P(FX_Pressure)` (L / M / H) | `P(Slowdown \| Evidence)` | Rules Triggered |
| :--- | :--- | :---: | :---: | :--- |
| **Calm Regime** | EUR=Low, CNY=Low, Regional=Low, Momentum=Strong | `66.7% / 25.0% / 8.3%` | **18.6%** (−12.3% vs. prior) | `R6` (LOW) |
| **Euro Shock** | EUR=High, CNY=Med, Regional=Low, Momentum=**Unknown** | `33.3% / 33.3% / 33.3%` | **30.8%** (near prior) | `R5` (MEDIUM) |
| **Compound Shock** | EUR=High, CNY=High, Regional=High, Momentum=Weak | `14.3% / 14.3% / 71.4%` | **56.9%** (+26.0% vs. prior) | `R4`, `R1`, `R2`, `R3` |

### 5.4 Symbolic Logic Policy Advisor (AI101 Module 3)
A declarative rule engine translates both observed evidence and inferred posteriors into explainable recommendations:

| Rule | Severity | Formal Logic Formula | Actionable Advice |
| :---: | :---: | :--- | :--- |
| **R4** | HIGH | `HighVol(EUR) ∧ HighVol(CNY) ∧ HighVol(Regional) → SystemicShock` | Broad FX hedging across non-USD contracts; prioritize USD-invoiced US orders and liquidity buffers |
| **R1** | HIGH | `HighVol(EUR) ∧ HighRisk(Export) → HedgeEUR` | Hedge EUR receivables with forward contracts and shorten payment terms for EU shipments |
| **R3** | HIGH | `WeakMomentum(Exports) ∧ ¬LowPressure(FX) → CompoundRisk` | Delay aggressive capacity expansion; diversify buyers across ASEAN/North America |
| **R2** | MEDIUM | `HighVol(CNY) ∨ HighVol(Regional) → MonitorCompetitors` | Watch price competitiveness vs. Vietnam/Thailand/China and costs of imported Chinese textiles |
| **R5** | MEDIUM | `0.30 ≤ P(ExportStress) < 0.50 → Watchlist` | Review quarterly buyer contracts and request fresh FX quotes before fixing USD prices |
| **R6** | LOW | `LowRisk(Export) ∧ ¬FXShock → NormalOperations` | Routine monthly monitoring of partner exchange rates and export order pipelines |

---

## 6. Codebase & Streamlit Dashboard Walkthrough

### Project File Map
- [prepare_data.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/prepare_data.py) — Data ingestion, glitch filtering, volatility math, lag/rolling features, CSV export.
- [ml_models.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/ml_models.py) — AI102 models, `TimeSeriesSplit` evaluation, ablation, L2 sweep, error analysis, live predictor.
- [ai_reasoning.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/ai_reasoning.py) — AI101 Bayesian Network, Laplace CPTs, exact enumeration inference, `NetworkX` plot, logic rules.
- [app.py](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/app.py) — 3-tab Streamlit UI uniting everything interactively.
- [requirements.txt](file:///Users/chanpanha/Desktop/ai-tgi-fp/fx_exports_project/requirements.txt) — Python 3.12 dependency list (`pandas`, `numpy`, `scikit-learn`, `streamlit`, `plotly`, `matplotlib`, `networkx`, `requests`, `certifi`).

### How to Run & Demo in 2 Minutes
```bash
fx_exports_project/.venv/bin/streamlit run fx_exports_project/app.py
```
1. **Top KPI Bar + Explainer:** Open the plain-English expander to introduce the **dollarized export puzzle** right away.
2. **Tab 1 — Data & FX Explorer:** Show the 20-year export chart (pointing out the shaded 2008–09 GFC, 2014 strikes, and 2020–21 COVID dips), Cambodia's top partners bar chart, and the noisy `KHR=X` caveat.
3. **Tab 2 — ML Benchmark & Error Analysis (AI102):** Show why `Naïve Bayes` and `Logistic Regression` beat `MLP`, toggle the feature ablation expander (`FX Only` vs. `FX + Momentum`), show the L2 regularization curve peaking at `alpha = 10`, inspect the `2020-03` COVID error, and tweak the live prediction sliders.
4. **Tab 3 — Bayesian "What-If" & Policy Advisor (AI101):** Click **Calm Regime** (`18.6%`) → **Euro Shock** (`30.8%`) → **Global FX Storm** (`56.9%`) to watch the `NetworkX` DAG colors, posterior bars, and logic rules update live. Open the CPT expander if asked about the math.

---

## 7. Presentation Q&A Cheat Sheet

**Q1: "If Cambodia exports in USD, why did you analyze EUR, CNY, THB, and VND?"**  
> Because foreign buyers earn Euros/Yen and Cambodia's competitors earn Dong/Baht/Yuan. When `EUR` or `CNY` swings or weakens against the USD, Cambodian goods become unpredictable or pricier compared to Vietnam/Thailand, and our Logistic Regression confirms that weaker `CNY/USD` (+0.291) and `EUR/USD` (+0.194) both raise slowdown risk.

**Q2: "Why did you exclude Cambodian Riel (`KHR`) volatility from the ML models?"**  
> Yahoo Finance's `KHR=X` retail quote feed shows `15.4%` median annualized volatility due to thin-market quote noise, whereas the real National Bank of Cambodia rate is very stable around 4,000–4,150. Leaving it in would teach the models fake noise; excluding it and documenting why is better data science.

**Q3: "Why didn't you use regular `KFold` cross-validation?"**  
> Because this is time-series data. Random `KFold` leaks future months into training folds (e.g., training on 2021 to predict 2020). Using `TimeSeriesSplit` plus putting `StandardScaler` inside a `Pipeline` guarantees every score comes strictly from unseen future months.

**Q4: "Why is FX-only AUC around 0.50, and isn't that disappointing?"**  
> No — it's an honest empirical finding! Monthly exports are heavily driven by global demand, strikes (`2014`: −38.3%), and lockdowns (`2020–2021`: −29.8%), not FX volatility alone. Adding lagged export momentum jumps every model to `0.58–0.65` AUC, showing FX acts as a secondary amplifier rather than the sole driver.

**Q5: "Why did Naïve Bayes and Logistic Regression beat the Neural Network?"**  
> Just like AI102 Module 4 warns, neural networks are data-hungry and overfit on small tabular datasets. With only `243` monthly rows, `MLPClassifier` scored lower (`0.582`) and fluctuated wildly (`±0.271`), whereas `Naïve Bayes` (`0.645 ± 0.107`) and regularized `Logistic Regression` (`0.629`) generalized better and stayed interpretable.

**Q6: "How is your Bayesian Network different from Naïve Bayes?"**  
> Naïve Bayes assumes *all* features are conditionally independent given the target in one flat layer. Our Bayesian Network models an explicit 3-tier causal chain (`EUR`, `CNY`, `Regional` → `FX_Pressure` → `Export_Slowdown`, alongside `Prior_Momentum`), stores readable CPTs, and handles arbitrary `"Unknown"` inputs cleanly via exact enumeration.

**Q7: "What would you improve next if you had more time?"**  
> Three high-value upgrades: (1) pull official **NBC daily KHR reference rates** to replace noisy Yahoo Finance `KHR=X` quotes, (2) add global macro controls like **US/EU PMI, Brent oil prices, and GDP growth** to capture non-FX shocks, and (3) model **partner-specific exports** (e.g., Euro Area exports predicted specifically by `EUR/USD` volatility).

---

## 8. Turning This Into Your 1–2 Page Submission Paper

Both [ai/Module1.pdf](file:///Users/chanpanha/Desktop/ai-tgi-fp/ai/Module1.pdf) and [ml/Module1 (2).pdf](file:///Users/chanpanha/Desktop/ai-tgi-fp/ml/Module1%20%282%29.pdf) ask for a short 1–2 page paper covering five checkpoints. You already have every piece ready:
1. **Task Definition:** Copy Section 1 (the dollarized Cambodia export problem + two binary targets).
2. **Brief Literature Review (2–3 references):** Mention classic trade/FX-volatility ambiguity (e.g., Bahmani-Oskooee & Hegerty, 2007, *Exchange rate volatility and trade flows*) and Cambodia's dollarization context (National Bank of Cambodia / IMF reports).
3. **Data & Methods:** Summarize Section 3 (IMF IMTS + Yahoo Finance, volatility formula, `KHR` caveat), AI102 models + `TimeSeriesSplit` + `Pipeline`, and AI101 Bayesian Network + `R1`–`R6` rules.
4. **Results & Error Analysis:** Paste the `Export Slowdown` benchmark table (Section 4.3), ablation summary (Section 4.4), Bayesian scenario table (Section 5.3), and 2–3 key error examples (`2011-08`, `2014`, `2020-03`). Add 1–2 screenshots straight from your running Streamlit app.
5. **References & Honor Code Disclosure:** Cite **IMF International Trade in Goods (IMTS)**, **Yahoo Finance historical FX data**, **scikit-learn**, **NetworkX**, **Streamlit**, and clearly disclose any AI coding/writing assistance used, per the honor code in [ml/Module2.pdf](file:///Users/chanpanha/Desktop/ai-tgi-fp/ml/Module2.pdf).
