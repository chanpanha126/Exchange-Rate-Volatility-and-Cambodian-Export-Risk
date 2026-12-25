"""Streamlit Dashboard: Exchange Rate Volatility & Cambodian Exports.

Integrates concepts from both courses:
- AI101 (Artificial Intelligence): EDA, Bayesian Network exact inference, and Symbolic Logic Rules
- AI102 (Machine Learning): Leak-free Pipelines, TimeSeriesSplit CV, Regularization, and Error Analysis
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ai_reasoning import (
    MOMENTUM_STATES,
    VOL_STATES,
    evaluate_policy_rules,
    fit_bayesian_network,
    plot_bayesian_network,
)
from ml_models import (
    FEATURE_LABELS,
    RAW_EXPORTS_PATH,
    TARGET_LABELS,
    build_error_analysis,
    evaluate_models,
    load_dataset,
    predict_live_scenario,
    run_ablation,
    run_regularization_sweep,
)

st.set_page_config(
    page_title="Cambodia FX Volatility & Export Risk",
    page_icon="📊",
    layout="wide",
)

# ---------- Cached data & model runners ----------


@st.cache_data
def get_data() -> pd.DataFrame:
    return load_dataset()


@st.cache_data
def get_raw_exports() -> pd.DataFrame:
    return pd.read_csv(RAW_EXPORTS_PATH, parse_dates=["date"])


@st.cache_data
def get_ml_results(target: str, feature_mode: str) -> dict:
    df = get_data()
    return evaluate_models(df, target=target, feature_mode=feature_mode, n_splits=5)


@st.cache_data
def get_ablation(target: str) -> pd.DataFrame:
    return run_ablation(get_data(), target=target, n_splits=5)


@st.cache_data
def get_reg_sweep(target: str, feature_mode: str) -> pd.DataFrame:
    return run_regularization_sweep(get_data(), target=target, feature_mode=feature_mode, n_splits=5)


@st.cache_data
def get_bn(target: str):
    return fit_bayesian_network(get_data(), target=target, alpha=1.0)


# ---------- Load core data ----------

df = get_data()
raw_exp = get_raw_exports()

# ---------- Sidebar ----------

with st.sidebar:
    st.title("⚙️ Controls")
    target = st.radio(
        "Prediction Target",
        options=list(TARGET_LABELS.keys()),
        format_func=lambda k: TARGET_LABELS[k],
        index=0,
    )
    feature_mode_label = st.radio(
        "ML Feature Set",
        options=["FX + Export Momentum", "FX Volatility & Returns Only"],
        index=0,
    )
    feature_mode = "full" if "Momentum" in feature_mode_label else "fx_only"

    st.divider()
    st.markdown("### Course Concept Map")
    st.markdown(
        """
        **AI101 — Artificial Intelligence**
        - *Module 1*: Pandas & EDA *(Tab 1)*
        - *Module 3*: Logic Rules *(Tab 3)*
        - *Modules 4–5*: Probability & Bayesian Network *(Tab 3)*

        **AI102 — Machine Learning**
        - *Module 2*: Logistic Regression, `Pipeline`, `TimeSeriesSplit` *(Tab 2)*
        - *Module 3*: Naïve Bayes, Decision Tree, SVM *(Tab 2)*
        - *Module 4*: L2 Regularization & MLP Neural Net *(Tab 2)*
        """
    )

# Run cached evaluations
ml_res = get_ml_results(target, feature_mode)
metrics_df = ml_res["metrics_df"]
best_row = metrics_df.iloc[0]
bn = get_bn(target)

# ---------- Header & KPIs ----------

st.title("Exchange Rate Volatility & Cambodian Export Risk")
st.caption(
    "A unified AI101 + AI102 final project analyzing real monthly IMF Cambodia exports (FOB, USD) "
    "and Yahoo Finance daily FX volatility from **2006–2026**."
)

with st.expander("💡 Plain-English Explainer: If Cambodia exports in USD, why do exchange rates matter?"):
    st.markdown(
        """
        Most Cambodian exports are invoiced in **US Dollars (USD)**, and the National Bank of Cambodia keeps
        **USD/KHR** very stable. However, currency swings still affect exporters through **three channels**:
        1. **Buyer Currencies (`EUR`, `JPY`, `CNY`):** European or Japanese buyers earn EUR/JPY — when `USD/EUR`
           jumps wildly, Cambodian jackets become unpredictable in price, causing buyers to delay or cut orders.
        2. **Competitor Currencies (`VND`, `THB`, `CNY`):** Cambodia competes with Vietnam, Thailand, and China.
           When neighbors' currencies weaken against the USD, they become cheaper while dollarized Cambodia cannot.
        3. **Local Costs (`KHR`):** Agricultural exporters pay local farmers/logistics in Riel while earning USD.
        """
    )

latest_row = df.iloc[-1]
stress_rate = df[target].mean()

k1, k2, k3, k4 = st.columns(4)
k1.metric("Monthly Dataset", f"{len(df)} months", f"{df['date'].min().strftime('%Y-%m')} → {df['date'].max().strftime('%Y-%m')}")
k2.metric("Latest Exports (World)", f"${latest_row['exports_world_m']:,.0f}M", f"{latest_row['export_yoy_pct']:+.1f}% YoY")
k3.metric(f"Historical Stress Rate", f"{stress_rate:.1%}", f"{int(df[target].sum())} of {len(df)} months")
k4.metric("Best ML CV ROC-AUC", f"{best_row['ROC-AUC (mean)']:.3f}", f"{best_row['Model'].split(' (')[0]}")

tab1, tab2, tab3 = st.tabs(
    [
        "📈 Tab 1: Data & FX Explorer (AI101)",
        "🤖 Tab 2: ML Benchmark & Error Analysis (AI102)",
        "🧠 Tab 3: Bayesian 'What-If' & Policy Advisor (AI101)",
    ]
)

# ==============================================================================
# TAB 1 — DATA & FX VOLATILITY EXPLORER
# ==============================================================================
with tab1:
    st.subheader("Cambodian Monthly Exports & YoY Growth (2006–2026)")

    fig_exp = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=("World Merchandise Exports (USD Millions, FOB)", "Year-over-Year Export Growth (%)"),
    )
    fig_exp.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["exports_world_m"],
            mode="lines",
            name="Exports (USD M)",
            line=dict(color="#1D4ED8", width=2),
            fill="tozeroy",
            fillcolor="rgba(29, 78, 216, 0.10)",
        ),
        row=1,
        col=1,
    )
    bar_colors = ["#DC2626" if v < 0 else ("#F59E0B" if v < 5 else "#16A34A") for v in df["export_yoy_pct"]]
    fig_exp.add_trace(
        go.Bar(x=df["date"], y=df["export_yoy_pct"], name="YoY Growth (%)", marker_color=bar_colors),
        row=2,
        col=1,
    )
    fig_exp.add_hline(y=0, line_dash="dash", line_color="#374151", row=2, col=1)
    fig_exp.add_hline(y=5, line_dash="dot", line_color="#D97706", row=2, col=1)

    for start, end, label in [
        ("2008-09-01", "2009-12-01", "GFC"),
        ("2014-01-01", "2014-12-01", "2014 Strikes"),
        ("2020-03-01", "2021-09-01", "COVID-19"),
    ]:
        fig_exp.add_vrect(
            x0=start,
            x1=end,
            fillcolor="rgba(107, 114, 128, 0.12)",
            line_width=0,
            annotation_text=label,
            annotation_position="top left",
            row=1,
            col=1,
        )
        fig_exp.add_vrect(x0=start, x1=end, fillcolor="rgba(107, 114, 128, 0.12)", line_width=0, row=2, col=1)

    fig_exp.update_layout(height=480, showlegend=False, margin=dict(l=40, r=20, t=40, b=30))
    st.plotly_chart(fig_exp, width="stretch")

    col_p1, col_p2 = st.columns([1.0, 1.3])
    with col_p1:
        st.subheader("Top Export Partners (2024–2026 Avg.)")
        partner_map = {
            "exports_usa_m": "USA",
            "exports_eur_area_m": "Euro Area",
            "exports_vnm_m": "Vietnam",
            "exports_chn_m": "China",
            "exports_jpn_m": "Japan",
            "exports_tha_m": "Thailand",
        }
        recent_avg = (
            raw_exp[raw_exp["date"] >= "2024-01-01"][list(partner_map.keys())]
            .mean()
            .rename(index=partner_map)
            .sort_values(ascending=True)
            .reset_index()
        )
        recent_avg.columns = ["Partner", "Avg Monthly Exports (USD M)"]
        fig_part = px.bar(
            recent_avg,
            x="Avg Monthly Exports (USD M)",
            y="Partner",
            orientation="h",
            color="Avg Monthly Exports (USD M)",
            color_continuous_scale="Blues",
        )
        fig_part.update_layout(height=340, coloraxis_showscale=False, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_part, width="stretch")

    with col_p2:
        st.subheader("Multi-Currency Annualized Volatility (%)")
        vol_options = {
            "fx_vol_index": "Composite Index (excl. KHR)",
            "eur_vol": "EUR/USD",
            "cny_vol": "CNY/USD",
            "thb_vol": "THB/USD",
            "vnd_vol": "VND/USD",
            "jpy_vol": "JPY/USD",
            "khr_vol": "KHR/USD (noisy feed)",
        }
        selected_vols = st.multiselect(
            "Select volatility series to compare",
            options=list(vol_options.keys()),
            default=["fx_vol_index", "eur_vol", "thb_vol"],
            format_func=lambda k: vol_options[k],
        )
        if selected_vols:
            fig_vol = go.Figure()
            for col in selected_vols:
                fig_vol.add_trace(
                    go.Scatter(
                        x=df["date"],
                        y=df[col],
                        mode="lines",
                        name=vol_options[col],
                        line=dict(width=2.2 if col == "fx_vol_index" else 1.4),
                    )
                )
            fig_vol.update_layout(
                height=290,
                yaxis_title="Annualized Vol (%)",
                legend=dict(orientation="h", y=1.15),
                margin=dict(l=20, r=20, t=30, b=20),
            )
            st.plotly_chart(fig_vol, width="stretch")

    st.info(
        "**Data Quality Note:** Yahoo Finance's `KHR=X` quotes show ~15.4% median annualized volatility "
        "due to thin-market quote noise (even after filtering `|daily return| > 15%` glitches), whereas the "
        "official National Bank of Cambodia USD/KHR rate is tightly managed. Accordingly, `khr_vol` is shown "
        "here for transparency but excluded from `fx_vol_index` and the ML models."
    )

# ==============================================================================
# TAB 2 — ML BENCHMARK, REGULARIZATION & ERROR ANALYSIS (AI102)
# ==============================================================================
with tab2:
    st.subheader(f"5-Fold Chronological TimeSeriesSplit Benchmark — {TARGET_LABELS[target]}")
    st.caption(
        "Every model uses a leak-free `Pipeline(StandardScaler, Estimator)` evaluated strictly on future "
        "chronological folds (`TimeSeriesSplit(n_splits=5)`). Random `KFold` is never used."
    )

    c_tbl, c_bar = st.columns([1.25, 1.0])
    with c_tbl:
        st.dataframe(
            metrics_df.style.format(
                {
                    "ROC-AUC (mean)": "{:.3f}",
                    "ROC-AUC (std)": "{:.3f}",
                    "PR-AUC (mean)": "{:.3f}",
                    "F1 (mean)": "{:.3f}",
                    "Precision (mean)": "{:.3f}",
                    "Recall (mean)": "{:.3f}",
                    "Accuracy (mean)": "{:.3f}",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        with st.expander("Feature Ablation: FX Only vs. FX + Export Momentum"):
            ab_df = get_ablation(target)
            st.dataframe(
                ab_df.style.format(
                    {
                        col: "{:.3f}"
                        for col in ab_df.columns
                        if col != "Model"
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Comparing pure FX features against adding lagged export momentum (`exports_yoy_lag1`) "
                "shows how much predictive signal comes from currency swings vs. trade inertia."
            )

    with c_bar:
        plot_m = metrics_df.melt(
            id_vars="Model",
            value_vars=["ROC-AUC (mean)", "F1 (mean)"],
            var_name="Metric",
            value_name="Score",
        )
        fig_m = px.bar(
            plot_m,
            x="Score",
            y="Model",
            color="Metric",
            barmode="group",
            orientation="h",
            range_x=[0, 1],
            color_discrete_sequence=["#1D4ED8", "#059669"],
        )
        fig_m.add_vline(x=0.5, line_dash="dash", line_color="#6B7280", annotation_text="Random AUC=0.5")
        fig_m.update_layout(height=300, legend=dict(orientation="h", y=1.18), margin=dict(l=10, r=10, t=30, b=20))
        st.plotly_chart(fig_m, width="stretch")

    st.divider()
    col_coef, col_reg = st.columns(2)

    with col_coef:
        st.subheader("Standardized Logistic Regression Weights")
        coef_df = ml_res["coef_df"]
        fig_coef = px.bar(
            coef_df,
            x="Coefficient",
            y="Label",
            orientation="h",
            color=coef_df["Coefficient"].apply(lambda v: "Increases Risk" if v > 0 else "Reduces Risk"),
            color_discrete_map={"Increases Risk": "#DC2626", "Reduces Risk": "#2563EB"},
        )
        fig_coef.add_vline(x=0, line_color="#111827", line_width=1)
        fig_coef.update_layout(height=340, legend_title="", margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_coef, width="stretch")

    with col_reg:
        st.subheader("L2 Regularization Sweep (AI102 Module 4)")
        reg_df = get_reg_sweep(target, feature_mode)
        fig_reg = go.Figure()
        fig_reg.add_trace(
            go.Scatter(
                x=reg_df["alpha"],
                y=reg_df["train_auc"],
                mode="lines+markers",
                name="Train ROC-AUC",
                line=dict(color="#64748B", dash="dash"),
            )
        )
        fig_reg.add_trace(
            go.Scatter(
                x=reg_df["alpha"],
                y=reg_df["cv_auc"],
                mode="lines+markers",
                name="TimeSeries CV ROC-AUC",
                line=dict(color="#1D4ED8", width=2.5),
            )
        )
        fig_reg.update_xaxes(type="log", title="L2 Penalty (alpha)")
        fig_reg.update_yaxes(title="ROC-AUC", range=[0.4, 1.0])
        fig_reg.update_layout(height=340, legend=dict(orientation="h", y=1.12), margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_reg, width="stretch")

    st.divider()
    st.subheader("Error Analysis & Honest Limits")
    oof_df = ml_res["oof_df"]
    err_model = st.selectbox(
        "Inspect out-of-fold predictions for model:",
        options=metrics_df["Model"].tolist(),
        index=0,
    )

    fig_oof = go.Figure()
    fig_oof.add_trace(
        go.Bar(
            x=oof_df["date"],
            y=oof_df["actual"],
            name="Actual Stress Event (0/1)",
            marker_color="rgba(220, 38, 38, 0.22)",
        )
    )
    fig_oof.add_trace(
        go.Scatter(
            x=oof_df["date"],
            y=oof_df[err_model],
            mode="lines",
            name=f"{err_model} Predicted Prob",
            line=dict(color="#1D4ED8", width=2),
        )
    )
    fig_oof.add_hline(y=0.5, line_dash="dot", line_color="#374151")
    fig_oof.update_layout(height=280, yaxis_title="Probability / Actual", margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig_oof, width="stretch")

    ea_df = build_error_analysis(oof_df, model_col=err_model, top_n=10)
    st.dataframe(
        ea_df.style.format(
            {
                "export_yoy_pct": "{:+.1f}%",
                "fx_vol_index": "{:.2f}%",
                "pred_prob": "{:.3f}",
                "abs_error": "{:.3f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.warning(
        "**Honest Limits (AI102 Module 4):** On a small tabular macroeconomic dataset (243 monthly rows), "
        "FX volatility alone has weak standalone signal, and simpler regularized/probabilistic models "
        "(Logistic Regression, Naïve Bayes) typically match or outperform deeper neural networks (MLP). "
        "Largest prediction misses cluster around non-FX shocks such as **2014 garment strikes**, "
        "**2020–2021 COVID-19 lockdowns**, and **2023 global demand slowdowns**."
    )

    st.divider()
    st.subheader("Live ML Scenario Predictor")
    sc_c1, sc_c2, sc_c3 = st.columns(3)
    with sc_c1:
        s_eur_vol = st.slider("EUR Volatility (t-1, %)", 2.0, 25.0, float(round(latest_row["eur_vol_lag1"], 1)), 0.5)
        s_cny_vol = st.slider("CNY Volatility (t-1, %)", 0.5, 20.0, float(round(latest_row["cny_vol_lag1"], 1)), 0.5)
    with sc_c2:
        s_thb_vol = st.slider("THB Volatility (t-1, %)", 1.5, 25.0, float(round(latest_row["thb_vol_lag1"], 1)), 0.5)
        s_eur_mom = st.slider("EUR/USD MoM Change (t-1, %)", -6.0, 6.0, float(round(latest_row["eur_ret_mom_lag1"], 1)), 0.2)
    with sc_c3:
        s_prev_yoy = st.slider("Prior Export YoY Growth (t-1, %)", -25.0, 40.0, float(round(latest_row["exports_yoy_lag1"], 1)), 1.0)
        s_fx_idx = 0.25 * (s_eur_vol + s_cny_vol + s_thb_vol + float(latest_row["jpy_vol_lag1"]))
        st.caption(f"Derived composite 3m FX vol proxy: **{s_fx_idx:.2f}%**")

    input_dict = {col: float(latest_row[col]) for col in ml_res["feature_cols"]}
    input_dict.update(
        {
            "eur_vol_lag1": s_eur_vol,
            "cny_vol_lag1": s_cny_vol,
            "thb_vol_lag1": s_thb_vol,
            "fx_vol_index_roll3": s_fx_idx,
            "eur_ret_mom_lag1": s_eur_mom,
            "exports_yoy_lag1": s_prev_yoy,
        }
    )
    live_preds = predict_live_scenario(ml_res["fitted_models"], ml_res["feature_cols"], input_dict)
    fig_live = px.bar(
        live_preds,
        x="Stress Probability",
        y="Model",
        orientation="h",
        color="Prediction",
        range_x=[0, 1],
        color_discrete_map={"At Risk": "#DC2626", "Normal": "#16A34A"},
    )
    fig_live.add_vline(x=0.5, line_dash="dash", line_color="#374151")
    fig_live.update_layout(height=250, margin=dict(l=10, r=10, t=15, b=20))
    st.plotly_chart(fig_live, width="stretch")

# ==============================================================================
# TAB 3 — BAYESIAN NETWORK "WHAT-IF" & POLICY ADVISOR (AI101)
# ==============================================================================
with tab3:
    st.subheader("Bayesian Network 'What-If' Simulator & Symbolic Policy Advisor")
    st.caption(
        "Set any combination of currency volatility or export momentum observations (leave nodes as "
        "**Unknown** to perform exact marginalization by enumeration over all 324 joint states)."
    )

    # Preset buttons via session_state
    preset_defaults = {
        "bn_eur": "Unknown",
        "bn_cny": "Unknown",
        "bn_reg": "Unknown",
        "bn_mom": "Unknown",
    }
    for k, v in preset_defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    p1, p2, p3, p4 = st.columns(4)
    if p1.button("🟢 Preset: Calm Regime", width="stretch"):
        st.session_state.update(bn_eur="Low", bn_cny="Low", bn_reg="Low", bn_mom="Strong")
    if p2.button("🟡 Preset: Euro Shock", width="stretch"):
        st.session_state.update(bn_eur="High", bn_cny="Medium", bn_reg="Low", bn_mom="Unknown")
    if p3.button("🔴 Preset: Global FX Storm", width="stretch"):
        st.session_state.update(bn_eur="High", bn_cny="High", bn_reg="High", bn_mom="Weak")
    if p4.button("↺ Reset (All Unknown)", width="stretch"):
        st.session_state.update(bn_eur="Unknown", bn_cny="Unknown", bn_reg="Unknown", bn_mom="Unknown")

    col_left, col_right = st.columns([1.25, 1.0])

    with col_left:
        dd1, dd2, dd3, dd4 = st.columns(4)
        eur_ev = dd1.selectbox("EUR Volatility", ["Unknown"] + VOL_STATES, key="bn_eur")
        cny_ev = dd2.selectbox("CNY Volatility", ["Unknown"] + VOL_STATES, key="bn_cny")
        reg_ev = dd3.selectbox("THB/VND Volatility", ["Unknown"] + VOL_STATES, key="bn_reg")
        mom_ev = dd4.selectbox("Prior Momentum", ["Unknown"] + MOMENTUM_STATES, key="bn_mom")

        evidence = {
            "EUR_Vol": eur_ev,
            "CNY_Vol": cny_ev,
            "Regional_Vol": reg_ev,
            "Prior_Momentum": mom_ev,
        }
        posterior = bn.infer(evidence)
        dag_fig = plot_bayesian_network(evidence, posterior)
        st.pyplot(dag_fig, width="stretch")

    with col_right:
        p_slow = posterior["slowdown_prob"]
        base_rate = posterior["base_rate"]
        delta = p_slow - base_rate

        st.metric(
            label=f"Posterior P({TARGET_LABELS[target]} | Evidence)",
            value=f"{p_slow:.1%}",
            delta=f"{delta:+.1%} vs. base rate ({base_rate:.1%})",
            delta_color="inverse",
        )

        # Posterior comparison chart
        comp_df = pd.DataFrame(
            {
                "Outcome": ["Normal", "Stress (Slowdown/Contraction)"],
                "Base Rate": [1.0 - base_rate, base_rate],
                "Posterior": [posterior["export_slowdown"]["Normal"], p_slow],
            }
        ).melt(id_vars="Outcome", var_name="Distribution", value_name="Probability")
        fig_post = px.bar(
            comp_df,
            x="Outcome",
            y="Probability",
            color="Distribution",
            barmode="group",
            range_y=[0, 1],
            color_discrete_sequence=["#94A3B8", "#DC2626" if p_slow >= 0.45 else "#1D4ED8"],
        )
        fig_post.update_layout(height=210, margin=dict(l=10, r=10, t=20, b=10), legend=dict(orientation="h", y=1.18))
        st.plotly_chart(fig_post, width="stretch")

        st.markdown("**Intermediate Node: `P(FX_Pressure | Evidence)`**")
        fx_df = pd.DataFrame(
            {"Level": list(posterior["fx_pressure"].keys()), "Probability": list(posterior["fx_pressure"].values())}
        )
        fig_fxp = px.bar(
            fx_df,
            x="Level",
            y="Probability",
            range_y=[0, 1],
            color="Level",
            color_discrete_map={"Low": "#16A34A", "Medium": "#F59E0B", "High": "#DC2626"},
        )
        fig_fxp.update_layout(height=180, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_fxp, width="stretch")

    st.divider()
    st.subheader("Symbolic Logic Policy Advisor (AI101 Module 3)")
    rules = evaluate_policy_rules(evidence, posterior)
    for r in rules:
        body = f"**[{r['id']}] {r['title']}**  \n`{r['logic_formula']}`  \n{r['recommendation']}"
        if r["severity"] == "high":
            st.error(body)
        elif r["severity"] == "medium":
            st.warning(body)
        else:
            st.success(body)

    with st.expander("🔍 Inspect Joint Factorization, Thresholds & Learned CPTs"):
        st.latex(
            r"P(E, C, R, M, F, S) = P(E)\,P(C)\,P(R)\,P(M)\,P(F \mid E, C, R)\,P(S \mid F, M)"
        )
        st.markdown("**Volatility Tertile Cutoffs (Annualized %):**")
        thresh_rows = [
            {"Variable": k, "Low ≤": f"{q1:.2f}%", "Medium ≤": f"{q2:.2f}%", "High >": f"{q2:.2f}%"}
            for k, (q1, q2) in bn.thresholds.items()
        ]
        st.dataframe(pd.DataFrame(thresh_rows), hide_index=True, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**`P(Export_Stress | FX_Pressure, Prior_Momentum)`**")
            st.dataframe(
                bn.cpt_export_table().style.format({"P(Normal)": "{:.3f}", "P(Slowdown)": "{:.3f}"}),
                hide_index=True,
                width="stretch",
            )
        with c2:
            st.markdown("**`P(FX_Pressure | EUR_Vol, CNY_Vol, Regional_Vol)`**")
            st.dataframe(
                bn.cpt_fx_table().style.format({"P(Low)": "{:.3f}", "P(Medium)": "{:.3f}", "P(High)": "{:.3f}"}),
                hide_index=True,
                width="stretch",
                height=320,
            )
