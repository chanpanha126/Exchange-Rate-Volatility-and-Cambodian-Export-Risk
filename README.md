# Exchange Rate Volatility & Cambodian Export Risk

**Author:** Chan Panha  
**Courses:** AI101 (Artificial Intelligence) & AI102 (Machine Learning)  
**Instructor:** Chen Sovann  
**Live App:** `[Add Streamlit Cloud URL after deploying]`

---

## Project Overview

Almost all Cambodian merchandise exports are invoiced in **US Dollars (USD)**, yet exchange-rate swings still affect trade through buyer currencies (`EUR`, `JPY`, `CNY`), competitor currencies (`VND`, `THB`, `CNY`), and local costs (`KHR`).

This project analyzes **243 months (2006–2026)** of real IMF export data and Yahoo Finance daily FX rates, combining both courses inside one interactive **Streamlit** dashboard:

- **Tab 1 — Data & FX Explorer (`AI101 Module 1`):** 20-year monthly exports, YoY growth with shaded crisis periods, top export partners, multi-currency volatility explorer, and an honest data-quality note explaining why noisy Yahoo Finance `KHR=X` quotes are excluded from ML training.
- **Tab 2 — ML Benchmark & Error Analysis (`AI102 Modules 2–4`):** Leak-free `Pipeline(StandardScaler, Estimator)` models evaluated with chronological 5-fold `TimeSeriesSplit` across Logistic Regression, Gaussian Naïve Bayes, Pruned Decision Tree, Calibrated RBF SVM, and MLP Neural Network — plus feature ablation (`FX Only` vs. `FX + Momentum`), L2 regularization sweep, historical error analysis, and live scenario sliders.
- **Tab 3 — Bayesian "What-If" & Policy Advisor (`AI101 Modules 3–5`):** 6-node Bayesian Network with Laplace-smoothed CPTs, exact enumeration inference supporting partial/`"Unknown"` evidence, `NetworkX` DAG plot, one-click shock presets, and 6 declarative policy logic rules (`R1`–`R6`).

---

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

To refresh the datasets from public APIs (optional — cleaned CSVs are already included in `data/`):

```bash
python prepare_data.py
```

---

## Repository Structure

```text
fx_exports_project/
├── app.py                              # 3-tab Streamlit dashboard (entrypoint)
├── ml_models.py                        # AI102: ML benchmark, ablation, L2 sweep, error analysis
├── ai_reasoning.py                     # AI101: Bayesian Network & symbolic logic policy rules
├── prepare_data.py                     # IMF IMTS + Yahoo Finance data pipeline
├── build_slides.py                     # Generates the 13-slide presentation deck (needs python-pptx)
├── requirements.txt                    # Deployment dependencies for Streamlit Cloud
├── .streamlit/config.toml              # Minimalist dashboard theme
├── data/
│   ├── cambodia_fx_exports.csv         # Cleaned modeling dataset (243 rows, 80 cols)
│   ├── imf_exports_raw.csv             # Raw IMF monthly Cambodia exports (USD millions)
│   └── fx_monthly_raw.csv              # Monthly FX rates & annualized volatility
├── Cambodia_FX_Exports_Presentation.pptx
├── PRESENTATION_SCRIPT.md
└── PROJECT_REPORT.md
```

---

## Data Sources & Honor Code Disclosure

- **Exports:** International Monetary Fund (IMF), *International Trade in Goods (IMTS)* public SDMX API (`KHM.XG_FOB_USD`).
- **Exchange Rates:** Yahoo Finance historical daily FX rates (`EURUSD=X`, `CNY=X`, `THB=X`, `VND=X`, `KHR=X`, `JPY=X`).
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `streamlit`, `plotly`, `matplotlib`, `networkx`, `requests`.
- **AI Assistance Disclosure:** AI coding and writing assistance was used to help build the pipeline, scripts, dashboard, report, and slides, with all outputs reviewed and verified directly on the real data.
