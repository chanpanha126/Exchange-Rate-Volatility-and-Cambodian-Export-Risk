"""Generate a modern, minimalist 12-slide PowerPoint presentation from live project data.

Outputs:
- slides_assets/*.png                   : 300-DPI minimalist charts
- Cambodia_FX_Exports_Presentation.pptx : 16:9 widescreen deck with speaker notes
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from ai_reasoning import DAG_EDGES, fit_bayesian_network
from ml_models import (
    RAW_EXPORTS_PATH,
    evaluate_models,
    load_dataset,
    run_ablation,
    run_regularization_sweep,
)

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "slides_assets"
OUT_PPTX = BASE_DIR / "Cambodia_FX_Exports_Presentation.pptx"

FONT = "Helvetica Neue"

# Color palette — Editorial Slate & Cobalt
HEX_BG_LIGHT = "#F8FAFC"
HEX_BG_DARK = "#0F172A"
HEX_CARD_DARK = "#1E293B"
HEX_BORDER_DARK = "#334155"
HEX_WHITE = "#FFFFFF"
HEX_BORDER = "#E2E8F0"
HEX_TEXT = "#0F172A"
HEX_MUTED = "#475569"
HEX_LIGHT_TEXT = "#94A3B8"
HEX_COBALT = "#1D4ED8"
HEX_COBALT_SOFT = "#EFF6FF"
HEX_COBALT_MID = "#93C5FD"
HEX_TEAL = "#0F766E"
HEX_TEAL_SOFT = "#F0FDFA"
HEX_CORAL = "#DC2626"
HEX_CORAL_SOFT = "#FEF2F2"
HEX_AMBER = "#D97706"
HEX_AMBER_SOFT = "#FFFBEB"
HEX_EMERALD = "#15803D"
HEX_EMERALD_SOFT = "#F0FDF4"
HEX_SLATE_BAR = "#CBD5E1"


def rgb(hex_code: str) -> RGBColor:
    h = hex_code.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


# ==============================================================================
# CHART GENERATION (300 DPI, Minimalist Styling)
# ==============================================================================

def _setup_mpl() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "DejaVu Sans"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "xtick.color": "#475569",
            "ytick.color": "#0F172A",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def make_chart_partners(raw_exp: pd.DataFrame) -> Path:
    partner_map = {
        "exports_usa_m": "USA",
        "exports_eur_area_m": "Euro Area",
        "exports_vnm_m": "Vietnam",
        "exports_chn_m": "China",
        "exports_jpn_m": "Japan",
        "exports_tha_m": "Thailand",
    }
    recent = raw_exp[raw_exp["date"] >= "2024-01-01"]
    world_avg = float(recent["exports_world_m"].mean())
    vals = (
        recent[list(partner_map.keys())]
        .mean()
        .rename(index=partner_map)
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(figsize=(6.3, 4.15), dpi=300)
    colors = ["#93C5FD", "#60A5FA", "#3B82F6", "#2563EB", "#1D4ED8", "#1E3A8A"]
    bars = ax.barh(vals.index, vals.values, color=colors, height=0.60, edgecolor="none")

    max_v = float(vals.max())
    for bar, v in zip(bars, vals.values):
        share = v / world_avg * 100.0
        ax.text(
            v + max_v * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"${v:,.0f}M  ({share:.1f}%)",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_xlim(0, max_v * 1.38)
    ax.set_xlabel("Avg. Monthly Exports (USD Millions, 2024–2026)", fontsize=8.8, color="#475569", labelpad=8)
    ax.set_title("Top Export Partners (% of World Total)", loc="left", fontsize=11.5, fontweight="bold", color="#0F172A", pad=12)
    ax.tick_params(axis="y", labelsize=9.8, length=0)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color="#E2E8F0", linewidth=0.7, linestyle="-")
    ax.set_axisbelow(True)

    out = ASSETS_DIR / "chart_partners.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_chart_benchmark(ab_df: pd.DataFrame) -> Path:
    short_names = {
        "Naïve Bayes": "Naïve Bayes",
        "Logistic Regression (Baseline)": "Logistic Regression",
        "SVM (RBF, Calibrated)": "SVM (RBF)",
        "Neural Network (MLP)": "Neural Net (MLP)",
        "Decision Tree (Pruned)": "Decision Tree",
    }
    plot_df = ab_df.sort_values("ROC-AUC (mean) [FX + Momentum]", ascending=True).copy()
    labels = [short_names.get(m, m) for m in plot_df["Model"]]
    fx_only = plot_df["ROC-AUC (mean) [FX Only]"].to_numpy()
    full = plot_df["ROC-AUC (mean) [FX + Momentum]"].to_numpy()

    y = np.arange(len(labels))
    h = 0.34

    fig, ax = plt.subplots(figsize=(7.2, 4.45), dpi=300)
    b1 = ax.barh(y - h / 2, fx_only, height=h, color="#CBD5E1", label="FX Only")
    full_colors = ["#0F766E" if lbl == "Naïve Bayes" else "#1D4ED8" for lbl in labels]
    b2 = ax.barh(y + h / 2, full, height=h, color=full_colors, label="FX + Prior Momentum")

    ax.axvline(0.50, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(
        0.50,
        -0.55,
        "Random 0.50",
        fontsize=7.6,
        color="#475569",
        va="center",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="none"),
    )

    for bar, v in zip(b1, fx_only):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.3, color="#475569")
    for bar, v in zip(b2, full):
        ax.text(v + 0.01, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.8, fontweight="medium")
    ax.set_xlim(0.30, 0.76)
    ax.set_ylim(-0.78, len(labels) - 0.35)
    ax.set_xlabel("5-Fold TimeSeriesSplit Mean ROC-AUC", fontsize=9.0, color="#475569", labelpad=8)
    ax.set_title("Export Slowdown (YoY < 5%): FX Only vs. FX + Momentum", loc="left", fontsize=11.0, fontweight="bold", color="#0F172A", pad=26)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=2, frameon=False, fontsize=8.6)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color="#E2E8F0", linewidth=0.7)
    ax.set_axisbelow(True)

    out = ASSETS_DIR / "chart_benchmark.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_chart_coefs(coef_df: pd.DataFrame) -> Path:
    short_map = {
        "exports_yoy_lag1": "Prior Export YoY",
        "cny_vol_lag1": "CNY Volatility",
        "cny_ret_mom_lag1": "CNY/USD Move*",
        "eur_vol_lag1": "EUR Volatility",
        "jpy_vol_lag1": "JPY Volatility",
        "eur_ret_mom_lag1": "EUR/USD Move*",
        "thb_ret_mom_lag1": "THB/USD Move*",
        "month_sin": "Seasonality (sin)",
        "month_cos": "Seasonality (cos)",
        "fx_vol_index_roll3": "FX Vol Index (3m)",
        "thb_vol_lag1": "THB Volatility",
    }
    top = coef_df.tail(8).copy()
    top["Short"] = [short_map.get(f, f) for f in top["Feature"]]
    vals = top["Coefficient"].to_numpy()
    colors = ["#DC2626" if v > 0 else "#1D4ED8" for v in vals]

    fig, ax = plt.subplots(figsize=(5.55, 3.65), dpi=300)
    bars = ax.barh(top["Short"], vals, color=colors, height=0.60)
    ax.axvline(0, color="#0F172A", linewidth=1.0)

    for bar, v in zip(bars, vals):
        offset = 0.04 if v >= 0 else -0.04
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha=ha, fontsize=8.3, fontweight="bold", color="#0F172A")

    ax.set_xlim(-1.42, 0.58)
    ax.set_title("Top Standardized Weights (LogReg)", loc="left", fontsize=10.8, fontweight="bold", color="#0F172A", pad=12)
    ax.set_xlabel("Red = Higher Risk  |  Blue = Lower Risk  (*+ = weaker vs. USD)", fontsize=7.6, color="#475569", labelpad=8)
    ax.tick_params(axis="y", labelsize=9.0, length=0)
    ax.tick_params(axis="x", labelsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.xaxis.grid(True, color="#E2E8F0", linewidth=0.7)
    ax.set_axisbelow(True)

    out = ASSETS_DIR / "chart_coefs.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_chart_reg(reg_df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(5.55, 3.65), dpi=300)
    ax.plot(reg_df["alpha"], reg_df["train_auc"], linestyle="--", marker="o", markersize=4.5, color="#94A3B8", linewidth=1.6, label="Train ROC-AUC")
    ax.plot(reg_df["alpha"], reg_df["cv_auc"], linestyle="-", marker="o", markersize=5.5, color="#1D4ED8", linewidth=2.3, label="TimeSeries CV ROC-AUC")

    best_idx = int(reg_df["cv_auc"].idxmax())
    best_a = float(reg_df.loc[best_idx, "alpha"])
    best_auc = float(reg_df.loc[best_idx, "cv_auc"])
    ax.scatter([best_a], [best_auc], s=95, color="#0F766E", zorder=5)
    ax.annotate(
        f"Peak: α = {best_a:g}\nCV AUC = {best_auc:.3f}",
        xy=(best_a, best_auc),
        xytext=(best_a * 0.14, best_auc + 0.085),
        fontsize=8.3,
        fontweight="bold",
        color="#0F766E",
        arrowprops=dict(arrowstyle="->", color="#0F766E", lw=1.2),
    )

    ax.text(
        0.97,
        0.06,
        f"Weight norm ||w||2: {reg_df['weight_l2_norm'].iloc[0]:.2f} down to {reg_df['weight_l2_norm'].iloc[-1]:.2f}",
        transform=ax.transAxes,
        ha="right",
        fontsize=8.0,
        color="#475569",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#E2E8F0", lw=0.8),
    )

    ax.set_xscale("log")
    ax.set_ylim(0.55, 0.90)
    ax.set_xlabel("L2 Penalty (alpha, log scale)", fontsize=8.8, color="#475569", labelpad=8)
    ax.set_ylabel("ROC-AUC", fontsize=8.8, color="#475569")
    ax.set_title("L2 Regularization Sweep (AI102 Mod. 4)", loc="left", fontsize=10.8, fontweight="bold", color="#0F172A", pad=12)
    ax.legend(loc="upper right", frameon=False, fontsize=8.2)
    ax.tick_params(labelsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color="#E2E8F0", linewidth=0.7)
    ax.set_axisbelow(True)

    out = ASSETS_DIR / "chart_reg.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_chart_crisis(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(11.7, 3.15), dpi=300)

    colors = ["#DC2626" if v < 0 else ("#F59E0B" if v < 5 else "#16A34A") for v in df["export_yoy_pct"]]
    ax.bar(df["date"], df["export_yoy_pct"], width=24, color=colors, alpha=0.90, edgecolor="none")
    ax.axhline(0, color="#334155", linewidth=0.9)
    ax.axhline(5, color="#D97706", linewidth=0.8, linestyle=":")

    bands = [
        ("2008-09-01", "2009-12-01", "2008–09\nGFC"),
        ("2014-01-01", "2014-12-31", "2014\nStrikes"),
        ("2020-03-01", "2021-09-30", "2020–21\nCOVID-19"),
    ]
    for s, e, lbl in bands:
        ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="#64748B", alpha=0.11, zorder=0)
        mid = pd.Timestamp(s) + (pd.Timestamp(e) - pd.Timestamp(s)) / 2
        ax.text(mid, 71, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#475569")

    # Two notable model error callouts (positioned cleanly clear of crisis bands)
    ax.annotate(
        "2011-08 False Alarm\nCNY spike | pred 100%",
        xy=(pd.Timestamp("2011-08-01"), 29.2),
        xytext=(pd.Timestamp("2012-03-01"), 54),
        fontsize=7.6,
        fontweight="bold",
        color="#B91C1C",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0),
    )
    ax.annotate(
        "2020-03 Missed Shock\nCOVID | pred 8.4%",
        xy=(pd.Timestamp("2020-03-01"), -2.7),
        xytext=(pd.Timestamp("2018-02-01"), -34),
        fontsize=7.6,
        fontweight="bold",
        color="#1D4ED8",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EFF6FF", edgecolor="#93C5FD", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=1.0),
    )

    ax.set_ylim(-47, 83)
    ax.set_xlim(pd.Timestamp("2005-10-01"), pd.Timestamp("2026-12-01"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Export YoY (%)", fontsize=8.8, color="#475569")
    ax.set_title("Cambodia Export YoY Growth (2006–2026) & Key Non-FX Shocks", loc="left", fontsize=11.0, fontweight="bold", color="#0F172A", pad=16)
    ax.tick_params(labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color="#E2E8F0", linewidth=0.6)
    ax.set_axisbelow(True)

    handles = [
        mpatches.Patch(color="#16A34A", label="Healthy (>=5%)"),
        mpatches.Patch(color="#F59E0B", label="Slowdown (0–5%)"),
        mpatches.Patch(color="#DC2626", label="Contraction (<0%)"),
    ]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.01), frameon=False, ncol=3, fontsize=7.8)

    out = ASSETS_DIR / "chart_crisis.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out


def make_chart_bn_dag(bn) -> Path:
    ev = {"EUR_Vol": "High", "CNY_Vol": "High", "Regional_Vol": "High", "Prior_Momentum": "Weak"}
    post = bn.infer(ev)
    p_fx_high = post["fx_pressure"]["High"]
    p_stress = post["slowdown_prob"]

    # Validate DAG topology via networkx
    g = nx.DiGraph()
    g.add_edges_from(DAG_EDGES)
    assert nx.is_directed_acyclic_graph(g)

    fig, ax = plt.subplots(figsize=(6.45, 4.45), dpi=300)
    ax.set_xlim(-0.88, 6.22)
    ax.set_ylim(-0.32, 4.25)
    ax.axis("off")

    nodes = {
        "EUR_Vol": (0.98, 3.45, 1.55, 0.85, "#EFF6FF", "#1D4ED8", "EUR Vol (t-1)", "State: High"),
        "CNY_Vol": (2.92, 3.45, 1.55, 0.85, "#EFF6FF", "#1D4ED8", "CNY Vol (t-1)", "State: High"),
        "Regional_Vol": (4.86, 3.45, 1.65, 0.85, "#EFF6FF", "#1D4ED8", "THB/VND Vol", "State: High"),
        "FX_Pressure": (2.92, 1.90, 1.95, 0.90, "#FFFBEB", "#D97706", "FX Pressure (3m)", f"P(High) = {p_fx_high:.0%}"),
        "Prior_Momentum": (5.16, 1.90, 1.70, 0.90, "#EFF6FF", "#1D4ED8", "Prior Momentum", "State: Weak"),
        "Export_Slowdown": (4.02, 0.35, 2.35, 0.92, "#FEF2F2", "#DC2626", "Export Slowdown (t)", f"P(Stress) = {p_stress:.1%}"),
    }

    # Draw subtle tier labels cleanly left of all boxes
    ax.text(-0.78, 3.45, "ROOT\nEVIDENCE", fontsize=6.7, fontweight="bold", color="#94A3B8", va="center", ha="left")
    ax.text(-0.78, 1.90, "LATENT +\nMOMENTUM", fontsize=6.7, fontweight="bold", color="#94A3B8", va="center", ha="left")
    ax.text(-0.78, 0.35, "TARGET\nOUTCOME", fontsize=6.7, fontweight="bold", color="#94A3B8", va="center", ha="left")

    shift = 0.24
    shifted = {}
    for k, (cx, cy, w, h, fc, ec, title, sub) in nodes.items():
        shifted[k] = (cx + shift * 0.5, cy, w * 0.92, h * 0.92, fc, ec, title, sub)

    def box_edge_pt(node_key, side):
        cx, cy, w, h, *_ = shifted[node_key]
        if side == "bottom":
            return (cx, cy - h / 2)
        if side == "top":
            return (cx, cy + h / 2)
        return (cx, cy)

    arrow_specs = [
        ("EUR_Vol", "bottom", "FX_Pressure", "top", -0.25),
        ("CNY_Vol", "bottom", "FX_Pressure", "top", 0.0),
        ("Regional_Vol", "bottom", "FX_Pressure", "top", 0.25),
        ("FX_Pressure", "bottom", "Export_Slowdown", "top", -0.25),
        ("Prior_Momentum", "bottom", "Export_Slowdown", "top", 0.25),
    ]
    for src, s_side, dst, d_side, dx_end in arrow_specs:
        x0, y0 = box_edge_pt(src, s_side)
        x1, y1 = box_edge_pt(dst, d_side)
        x1 += dx_end
        arr = mpatches.FancyArrowPatch(
            (x0, y0 - 0.02),
            (x1, y1 + 0.04),
            arrowstyle="-|>,head_length=6.5,head_width=4.0",
            color="#64748B",
            linewidth=1.6,
            mutation_scale=1.0,
        )
        ax.add_patch(arr)

    for k, (cx, cy, w, h, fc, ec, title, sub) in shifted.items():
        patch = mpatches.FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
            zorder=3,
        )
        ax.add_patch(patch)
        ax.text(cx, cy + 0.14, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A", zorder=4)
        ax.text(cx, cy - 0.16, sub, ha="center", va="center", fontsize=8.1, fontweight="bold", color=ec, zorder=4)

    ax.set_title("Compound Shock Scenario (Exact Enumeration, 324 States)", loc="left", fontsize=10.2, fontweight="bold", color="#0F172A", pad=4)

    # Compact legend
    leg = [
        mpatches.Patch(facecolor="#EFF6FF", edgecolor="#1D4ED8", lw=1.2, label="Observed Evidence"),
        mpatches.Patch(facecolor="#FFFBEB", edgecolor="#D97706", lw=1.2, label="Inferred Pressure"),
        mpatches.Patch(facecolor="#FEF2F2", edgecolor="#DC2626", lw=1.2, label="Target Risk"),
    ]
    ax.legend(handles=leg, loc="lower left", bbox_to_anchor=(0.14, -0.06), ncol=3, frameon=False, fontsize=7.6)

    out = ASSETS_DIR / "chart_bn_dag.png"
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out


# ==============================================================================
# PPTX HELPERS
# ==============================================================================

def set_bg(slide, hex_color: str) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(hex_color)


def add_rect(slide, x, y, w, h, fill_hex=None, line_hex=None, line_pt=0.75, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.05
    if fill_hex:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill_hex)
    else:
        shp.fill.background()
    if line_hex:
        shp.line.color.rgb = rgb(line_hex)
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    return shp


def add_text(slide, x, y, w, h, text, size=14, color=HEX_TEXT, bold=False, italic=False, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.18):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = rgb(color)
    return tb


def add_bullets(slide, x, y, w, h, items: list[str], size=13, color=HEX_MUTED, space_after=8, line_spacing=1.22):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        r_dot = p.add_run()
        r_dot.text = "•  "
        r_dot.font.name = FONT
        r_dot.font.size = Pt(size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = rgb(HEX_COBALT)
        r = p.add_run()
        r.text = item
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.color.rgb = rgb(color)
    return tb


def add_picture_fit(slide, img_path: Path, x: float, y: float, max_w: float, max_h: float):
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = max_w / max_h
    if aspect > box_aspect:
        w = max_w
        h = max_w / aspect
    else:
        h = max_h
        w = max_h * aspect
    ox = x + (max_w - w) / 2
    oy = y + (max_h - h) / 2
    return slide.shapes.add_picture(str(img_path), Inches(ox), Inches(oy), width=Inches(w), height=Inches(h))


def add_header(slide, kicker: str, title: str, kicker_color=HEX_COBALT, dark=False):
    add_text(slide, 0.65, 0.42, 12.0, 0.28, kicker.upper(), size=10, color=kicker_color, bold=True)
    add_text(slide, 0.65, 0.68, 12.0, 0.56, title, size=25, color=HEX_WHITE if dark else HEX_TEXT, bold=True, line_spacing=1.08)


def add_footer(slide, page_num: int, total: int = 13, dark=False):
    line_col = HEX_BORDER_DARK if dark else HEX_BORDER
    txt_col = "#64748B" if dark else HEX_LIGHT_TEXT
    add_rect(slide, 0.65, 6.95, 12.03, 0.012, fill_hex=line_col)
    add_text(slide, 0.65, 7.02, 8.0, 0.30, "Exchange Rate Volatility & Cambodian Export Risk  ·  AI101 & AI102", size=9.5, color=txt_col)
    add_text(slide, 11.4, 7.02, 1.28, 0.30, f"{page_num:02d} / {total:02d}", size=9.5, color=txt_col, bold=True, align=PP_ALIGN.RIGHT)


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


# ==============================================================================
# BUILD DECK
# ==============================================================================

def build_presentation() -> Path:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    _setup_mpl()

    print("Loading datasets and running models for slide charts...")
    df = load_dataset()
    raw_exp = pd.read_csv(RAW_EXPORTS_PATH, parse_dates=["date"])
    ml_res = evaluate_models(df, target="export_slowdown", feature_mode="full", n_splits=5)
    ab_df = run_ablation(df, target="export_slowdown", n_splits=5)
    reg_df = run_regularization_sweep(df, target="export_slowdown", feature_mode="full", n_splits=5)
    bn = fit_bayesian_network(df, target="export_slowdown", alpha=1.0)

    print("Rendering 300-DPI charts...")
    p_partners = make_chart_partners(raw_exp)
    p_benchmark = make_chart_benchmark(ab_df)
    p_coefs = make_chart_coefs(ml_res["coef_df"])
    p_reg = make_chart_reg(reg_df)
    p_crisis = make_chart_crisis(df)
    p_bn = make_chart_bn_dag(bn)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------
    # SLIDE 1 — DARK HERO TITLE
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, HEX_BG_DARK)
    add_rect(s1, 0.0, 0.0, 0.16, 7.5, fill_hex=HEX_COBALT)
    # Subtle geometric accent card on right
    add_rect(s1, 9.6, 1.35, 3.05, 4.75, fill_hex="#152036", line_hex="#23324D", line_pt=1.0, rounded=True)
    add_text(s1, 9.95, 1.85, 2.35, 0.30, "PROJECT SCOPE", size=9.5, color=HEX_COBALT_MID, bold=True)
    stats_s1 = [("243", "Monthly observations"), ("6 FX", "Major partner pairs"), ("5 + 1", "ML & Bayesian models")]
    for idx, (big, cap) in enumerate(stats_s1):
        yy = 2.40 + idx * 1.18
        add_text(s1, 9.95, yy, 2.35, 0.50, big, size=30, color=HEX_WHITE, bold=True)
        add_text(s1, 9.95, yy + 0.50, 2.35, 0.30, cap, size=11.5, color="#94A3B8")

    add_text(s1, 0.85, 1.75, 8.2, 0.35, "FINAL PROJECT  ·  AI101 & AI102", size=11.5, color=HEX_COBALT_MID, bold=True)
    add_text(s1, 0.85, 2.25, 8.3, 1.95, "Exchange Rate Volatility\n& Cambodian Export Risk", size=44, color=HEX_WHITE, bold=True, line_spacing=1.08)
    add_text(s1, 0.85, 4.35, 7.8, 0.65, "Predicting export slowdowns with Machine Learning and simulating\ncurrency shocks with Bayesian Networks.", size=17.5, color="#CBD5E1", line_spacing=1.28)

    pills = [("2006–2026 IMF Data", HEX_COBALT), ("TimeSeriesSplit ML", "#1E40AF"), ("Bayesian + Logic AI", HEX_TEAL)]
    px = 0.85
    for txt, col in pills:
        pw = 2.25
        add_rect(s1, px, 5.40, pw, 0.44, fill_hex=col, rounded=True)
        add_text(s1, px, 5.40, pw, 0.44, txt, size=11, color=HEX_WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        px += pw + 0.22

    add_text(s1, 0.85, 6.55, 8.5, 0.35, "Presenter: Chan Panha   ·   Instructor: Chen Sovann   ·   December 2026", size=12, color="#94A3B8")
    set_notes(s1, """
Good morning/afternoon everyone. My name is Chan Panha. Today I am presenting our unified final project for both AI101 (Artificial Intelligence) and AI102 (Machine Learning): Exchange Rate Volatility and Cambodian Export Risk.
Using 20 years of real monthly trade data from the IMF and daily exchange rates from Yahoo Finance, we built a single interactive Streamlit app that both predicts export slowdowns using Machine Learning and runs explainable "what-if" currency shock scenarios using a Bayesian Network and symbolic logic rules.
""")

    # ------------------------------------------------------------------
    # SLIDE 2 — PROBLEM STATEMENT
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, HEX_BG_LIGHT)
    add_header(s2, "02 · Problem Statement", "Cambodia exports in USD — yet FX swings still hit trade")

    cards_s2 = [
        ("BUYER CURRENCIES", "EUR · JPY · CNY", HEX_COBALT, [
            "Foreign buyers earn EUR & JPY, not USD.",
            "Wild FX swings delay or cut factory orders.",
        ]),
        ("COMPETITOR CURRENCIES", "VND · THB · CNY", HEX_TEAL, [
            "Neighbors weaken currencies to cut prices.",
            "Dollarized Cambodia cannot devalue.",
        ]),
        ("LOCAL COSTS", "USD / KHR", HEX_AMBER, [
            "Agri-exporters pay local costs in Riel.",
            "NBC keeps USD/KHR tightly managed.",
        ]),
    ]
    cx = 0.65
    cw = 3.78
    for tag, title, accent, bullets in cards_s2:
        add_rect(s2, cx, 1.85, cw, 3.35, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
        add_rect(s2, cx, 1.85, cw, 0.08, fill_hex=accent)
        add_text(s2, cx + 0.30, 2.22, cw - 0.60, 0.28, tag, size=9.8, color=accent, bold=True)
        add_text(s2, cx + 0.30, 2.55, cw - 0.60, 0.55, title, size=22, color=HEX_TEXT, bold=True)
        add_bullets(s2, cx + 0.30, 3.30, cw - 0.60, 1.60, bullets, size=14, color=HEX_MUTED, space_after=14)
        cx += cw + 0.345

    add_rect(s2, 0.65, 5.58, 12.03, 0.92, fill_hex=HEX_COBALT_SOFT, line_hex=HEX_COBALT_MID, line_pt=0.8, rounded=True)
    add_text(s2, 0.95, 5.58, 11.4, 0.92, "Core Question:  When partner currencies turn volatile, do Cambodian exports slow down?", size=16.5, color=HEX_COBALT, bold=True, valign=MSO_ANCHOR.MIDDLE)
    add_footer(s2, 2)
    set_notes(s2, """
Before diving into models, let's clarify a common puzzle: almost all Cambodian exports are priced in US dollars. So why should exchange rate volatility matter at all?
There are three channels. First, buyer currencies like the Euro and Yen — when a European jacket buyer earns Euros and the Euro swings wildly against the Dollar, orders become unpredictable and buyers hesitate. Second, competitor currencies like the Vietnamese Dong, Thai Baht, and Chinese Yuan — if they weaken against USD, neighbors become cheaper while dollarized Cambodia cannot make itself cheaper. Third, local costs in Riel for agricultural exporters.
So our core question is simple: when these currencies become unstable, do Cambodian exports actually slow down?
""")

    # ------------------------------------------------------------------
    # SLIDE 3 — OBJECTIVES & SYSTEM ARCHITECTURE
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    set_bg(s3, HEX_BG_LIGHT)
    add_header(s3, "02 · Objectives & Architecture", "Two complementary brains inside one Streamlit app")

    # Top objective cards
    add_rect(s3, 0.65, 1.68, 5.82, 2.20, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
    add_rect(s3, 0.65, 1.68, 0.10, 2.20, fill_hex=HEX_COBALT)
    add_text(s3, 0.98, 1.98, 5.2, 0.28, "AI102 · MACHINE LEARNING", size=10, color=HEX_COBALT, bold=True)
    add_text(s3, 0.98, 2.28, 5.2, 0.44, "Predict from History", size=21, color=HEX_TEXT, bold=True)
    add_bullets(s3, 0.98, 2.82, 5.2, 0.95, ["Benchmark 5 classifiers without data leakage.", "Quantify FX signal vs. macro shocks."], size=13.5, space_after=8)

    add_rect(s3, 6.86, 1.68, 5.82, 2.20, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
    add_rect(s3, 6.86, 1.68, 0.10, 2.20, fill_hex=HEX_TEAL)
    add_text(s3, 7.19, 1.98, 5.2, 0.28, "AI101 · ARTIFICIAL INTELLIGENCE", size=10, color=HEX_TEAL, bold=True)
    add_text(s3, 7.19, 2.28, 5.2, 0.44, "Simulate & Explain Risk", size=21, color=HEX_TEXT, bold=True)
    add_bullets(s3, 7.19, 2.82, 5.2, 0.95, ["Bayesian Network for 'what-if' scenarios.", "Logic rules for plain-English advice."], size=13.5, space_after=8)

    # Bottom 4-step pipeline
    add_text(s3, 0.65, 4.35, 6.0, 0.30, "END-TO-END SYSTEM PIPELINE", size=10, color=HEX_LIGHT_TEXT, bold=True)
    steps = [
        ("1", "Public APIs", "IMF exports +\nYahoo FX", HEX_TEXT),
        ("2", "Data Pipeline", "Clean, volatility,\nYoY & lags", HEX_COBALT),
        ("3", "AI + ML Engines", "5 ML models +\nBN & rules", HEX_TEAL),
        ("4", "Streamlit UI", "3-tab live\ndashboard", HEX_AMBER),
    ]
    sx = 0.65
    sw = 2.66
    for i, (num, title, desc, col) in enumerate(steps):
        add_rect(s3, sx, 4.78, sw, 1.62, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
        add_rect(s3, sx + 0.24, 5.02, 0.40, 0.40, fill_hex=col, rounded=True)
        add_text(s3, sx + 0.24, 5.02, 0.40, 0.40, num, size=13, color=HEX_WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s3, sx + 0.78, 5.03, sw - 0.96, 0.38, title, size=15, color=HEX_TEXT, bold=True, valign=MSO_ANCHOR.MIDDLE)
        add_text(s3, sx + 0.24, 5.58, sw - 0.48, 0.68, desc, size=12.5, color=HEX_MUTED, line_spacing=1.24)
        if i < 3:
            add_text(s3, sx + sw + 0.02, 5.36, 0.42, 0.44, "→", size=22, color=HEX_LIGHT_TEXT, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        sx += sw + 0.46

    add_footer(s3, 3)
    set_notes(s3, """
Our project combines both classes cleanly into one system.
On the AI102 Machine Learning side, we predict export slowdown risk from historical data using five classifiers evaluated strictly chronologically so there is zero data leakage.
On the AI101 Artificial Intelligence side, we build a Bayesian Network that handles partial or "Unknown" evidence, paired with symbolic logic rules that output clear policy recommendations.
The pipeline flows automatically from public APIs into Python scripts, then straight into a 3-tab Streamlit dashboard.
""")

    # ------------------------------------------------------------------
    # SLIDE 4 — DATA COLLECTION & WHY
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    set_bg(s4, HEX_BG_LIGHT)
    add_header(s4, "03 · Dataset & Data Sources", "Official monthly trade paired with daily FX history")

    # Left source cards
    add_rect(s4, 0.65, 1.65, 5.30, 2.25, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
    add_rect(s4, 0.65, 1.65, 0.09, 2.25, fill_hex=HEX_COBALT)
    add_text(s4, 0.95, 1.92, 4.7, 0.26, "SOURCE 1 · EXPORTS", size=9.5, color=HEX_COBALT, bold=True)
    add_text(s4, 0.95, 2.20, 4.7, 0.40, "IMF IMTS Database", size=19, color=HEX_TEXT, bold=True)
    add_bullets(s4, 0.95, 2.70, 4.75, 1.05, [
        "260 monthly rows (2005–2026), FOB USD.",
        "World total + 6 major partners.",
        "Chosen over annual World Bank for ML size.",
    ], size=12.8, space_after=6)

    add_rect(s4, 0.65, 4.18, 5.30, 2.25, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
    add_rect(s4, 0.65, 4.18, 0.09, 2.25, fill_hex=HEX_TEAL)
    add_text(s4, 0.95, 4.45, 4.7, 0.26, "SOURCE 2 · EXCHANGE RATES", size=9.5, color=HEX_TEAL, bold=True)
    add_text(s4, 0.95, 4.73, 4.7, 0.40, "Yahoo Finance Daily FX", size=19, color=HEX_TEXT, bold=True)
    add_bullets(s4, 0.95, 5.23, 4.75, 1.05, [
        "~5,700 daily prices per currency (2005–2026).",
        "EUR, CNY, THB, VND, JPY, KHR vs. USD.",
        "Free API — reproducible in one script.",
    ], size=12.8, space_after=6)

    # Right chart card
    add_rect(s4, 6.22, 1.65, 6.46, 4.78, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
    add_picture_fit(s4, p_partners, 6.32, 1.82, 6.26, 4.42)

    add_footer(s4, 4)
    set_notes(s4, """
Why did we choose these two data sources?
First, annual World Bank trade data only gives about 20 rows, which is far too small for Machine Learning. Using the IMF's monthly International Trade in Goods API gives us 260 months of official FOB USD exports — from 2005 right up to August 2026.
Second, Yahoo Finance gives us roughly 5,700 daily exchange rate quotes per currency, which lets us measure how wildly each rate moved inside every single month.
On the right, you can see why we picked those specific currencies: the USA is 41.7% of exports, the Euro Area is 14.2%, Vietnam is 12%, China is 6%, Japan is 5.2%, and Thailand is 2.6%.
""")

    # ------------------------------------------------------------------
    # SLIDE 5 — TOOLS & TECHNOLOGIES (NEW, 2x2 MINIMALIST GRID)
    # ------------------------------------------------------------------
    s_tools = prs.slides.add_slide(blank)
    set_bg(s_tools, HEX_BG_LIGHT)
    add_header(s_tools, "04 · Tools & Technologies", "Lightweight Python stack from raw data to public app")

    tool_cards = [
        ("DATA & CLEANING", "Ingest & Transform", HEX_COBALT, [
            "Python 3.12",
            "Pandas & NumPy",
            "Requests (IMF & Yahoo APIs)",
        ]),
        ("MACHINE LEARNING · AI102", "Train & Validate", "#2563EB", [
            "scikit-learn",
            "Pipeline & StandardScaler",
            "TimeSeriesSplit CV",
        ]),
        ("AI & VISUALS · AI101", "Reason & Plot", HEX_TEAL, [
            "NetworkX (DAG graph)",
            "Plotly & Matplotlib",
            "Exact Bayes + Logic Rules",
        ]),
        ("APP & DEPLOYMENT", "Share Online", HEX_AMBER, [
            "Streamlit (3-tab dashboard)",
            "GitHub (source repo)",
            "Streamlit Cloud (public link)",
        ]),
    ]
    tw = 5.82
    th = 2.28
    for idx, (tag, ttl, accent, items) in enumerate(tool_cards):
        row, col_i = divmod(idx, 2)
        tx = 0.65 + col_i * (tw + 0.39)
        ty = 1.72 + row * (th + 0.32)
        add_rect(s_tools, tx, ty, tw, th, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
        add_rect(s_tools, tx, ty, tw, 0.08, fill_hex=accent)
        add_text(s_tools, tx + 0.32, ty + 0.28, tw - 0.64, 0.26, tag, size=9.6, color=accent, bold=True)
        add_text(s_tools, tx + 0.32, ty + 0.56, tw - 0.64, 0.40, ttl, size=19, color=HEX_TEXT, bold=True)
        add_bullets(s_tools, tx + 0.32, ty + 1.06, tw - 0.64, 1.05, items, size=13.5, color=HEX_MUTED, space_after=6)

    add_footer(s_tools, 5)
    set_notes(s_tools, """
We chose a clean, lightweight Python stack so every step is reproducible in code.
For data collection and cleaning, we used Python 3.12 with Requests to pull directly from the IMF and Yahoo Finance APIs, and Pandas and NumPy to clean prices and calculate monthly volatility.
For AI102 Machine Learning, we used scikit-learn with leak-free Pipelines, StandardScaler, and chronological TimeSeriesSplit cross-validation.
For AI101 Artificial Intelligence and charts, we built exact Bayesian inference and symbolic logic rules in Python, visualized the DAG with NetworkX, and created interactive charts with Plotly and Matplotlib.
Finally, we built the interactive 3-tab dashboard in Streamlit — ready to host publicly through GitHub and Streamlit Cloud.
""")

    # ------------------------------------------------------------------
    # SLIDE 6 — DATA CLEANING & FEATURES
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    set_bg(s5, HEX_BG_LIGHT)
    add_header(s5, "05 · Data Cleaning", "Turning noisy daily FX prices into 243 clean months")

    clean_steps = [
        ("01", "Standardize", "Foreign units per $1 USD", HEX_COBALT),
        ("02", "Volatility", "std(ln ret) × √252 × 100%", HEX_TEAL),
        ("03", "Glitch Filter", "Drop jumps > 15%", "#7C3AED"),
        ("04", "YoY & Lags", "YoY % + t−1..t−3 lags", "#0F172A"),
    ]
    sx = 0.65
    sw = 2.79
    for num, ttl, desc, col in clean_steps:
        add_rect(s5, sx, 1.72, sw, 2.05, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
        add_text(s5, sx + 0.25, 2.00, 0.8, 0.32, num, size=14, color=col, bold=True)
        add_text(s5, sx + 0.25, 2.40, sw - 0.50, 0.42, ttl, size=18, color=HEX_TEXT, bold=True)
        add_text(s5, sx + 0.25, 2.94, sw - 0.50, 0.55, desc, size=13.0, color=HEX_MUTED, line_spacing=1.22)
        sx += sw + 0.29

    # Bottom left KPI grid
    kpis = [
        ("243", "Clean months\n2006–2026", HEX_TEXT),
        ("0", "Missing values\nin core features", HEX_EMERALD),
        ("30%", "Slowdown\nYoY < 5%", HEX_AMBER),
        ("19%", "Contraction\nYoY < 0%", HEX_CORAL),
    ]
    for i, (val, lbl, col) in enumerate(kpis):
        row, col_i = divmod(i, 2)
        kx = 0.65 + col_i * 3.12
        ky = 4.18 + row * 1.24
        add_rect(s5, kx, ky, 2.94, 1.08, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
        add_text(s5, kx + 0.24, ky + 0.14, 1.12, 0.80, val, size=26, color=col, bold=True, valign=MSO_ANCHOR.MIDDLE)
        add_text(s5, kx + 1.28, ky + 0.14, 1.56, 0.80, lbl, size=11.5, color=HEX_MUTED, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.2)

    # Bottom right warning callout
    add_rect(s5, 7.05, 4.18, 5.63, 2.32, fill_hex=HEX_AMBER_SOFT, line_hex="#FCD34D", line_pt=1.0, rounded=True)
    add_text(s5, 7.36, 4.50, 5.0, 0.30, "DATA QUALITY DECISION", size=9.8, color=HEX_AMBER, bold=True)
    add_text(s5, 7.36, 4.90, 5.0, 0.72, "KHR=X excluded from ML:\n15.4% median vol is quote noise.", size=16.5, color=HEX_TEXT, bold=True, line_spacing=1.25)
    add_text(s5, 7.36, 5.76, 5.0, 0.50, "49 glitches filtered (30 KHR, 16 VND, 2 JPY, 1 EUR).", size=12.2, color=HEX_MUTED)

    add_footer(s5, 6)
    set_notes(s5, """
Here is how we turned raw daily prices into a clean modeling table of 243 monthly rows with zero missing values.
Step 1: we inverted EUR/USD so every currency means "foreign units per 1 USD" — positive changes always mean the foreign currency weakened.
Step 2: we computed monthly annualized realized volatility from daily log returns, requiring at least 10 trading days.
Step 3: we filtered out obvious single-day quote glitches above 15% and used monthly medians.
Step 4: we switched exports to Year-over-Year growth to strip out seasonality and lagged FX features by 1 to 3 months because buyers react with a delay.
Most importantly, we caught a real data trap: Yahoo Finance's KHR=X shows 15.4% median volatility because of thin retail quote noise, even though the NBC keeps USD/KHR very stable. Excluding it from ML prevented teaching our models fake noise.
""")

    # ------------------------------------------------------------------
    # SLIDE 7 — ANALYSIS DESIGN (AI102 MODELS USED & WHY)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    set_bg(s6, HEX_BG_LIGHT)
    add_header(s6, "05 · Analysis Design", "Five models from simple to complex — zero data leakage")

    # Left: Rules card
    add_rect(s6, 0.65, 1.68, 4.15, 4.78, fill_hex=HEX_COBALT_SOFT, line_hex=HEX_COBALT_MID, line_pt=1.0, rounded=True)
    add_text(s6, 0.98, 2.02, 3.5, 0.28, "ANTI-LEAKAGE PROTOCOL", size=10, color=HEX_COBALT, bold=True)
    add_text(s6, 0.98, 2.34, 3.5, 0.62, "How we evaluate\nhonestly", size=22, color=HEX_TEXT, bold=True, line_spacing=1.12)
    rules_s6 = [
        "5-fold TimeSeriesSplit",
        "Scaler inside Pipeline",
        "ROC-AUC, PR-AUC & F1",
        "KHR=X excluded (noise)",
    ]
    add_bullets(s6, 0.98, 3.30, 3.52, 2.85, rules_s6, size=14.5, color=HEX_TEXT, space_after=18)

    # Right: 5-row ladder
    ladder = [
        ("1", "Logistic Regression", "Regularized linear baseline", HEX_COBALT),
        ("2", "Gaussian Naïve Bayes", "Strong on small datasets", HEX_TEAL),
        ("3", "Decision Tree (Pruned)", "Readable depth-3 rules", "#7C3AED"),
        ("4", "SVM (RBF, Calibrated)", "Nonlinear margin classifier", "#D97706"),
        ("5", "Neural Network (MLP)", "16-unit layer benchmark", HEX_CORAL),
    ]
    ly = 1.68
    for num, name, why, col in ladder:
        add_rect(s6, 5.18, ly, 7.50, 0.82, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
        add_rect(s6, 5.38, ly + 0.21, 0.40, 0.40, fill_hex=col, rounded=True)
        add_text(s6, 5.38, ly + 0.21, 0.40, 0.40, num, size=12.5, color=HEX_WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s6, 5.96, ly + 0.14, 2.95, 0.54, name, size=15.0, color=HEX_TEXT, bold=True, valign=MSO_ANCHOR.MIDDLE)
        add_text(s6, 8.95, ly + 0.14, 3.52, 0.54, why, size=12.0, color=HEX_MUTED, valign=MSO_ANCHOR.MIDDLE, line_spacing=1.18)
        ly += 0.99

    add_footer(s6, 7)
    set_notes(s6, """
For AI102, we followed the exact evaluation discipline emphasized in Modules 2 through 4.
First, never use random KFold on time-series data — that would let the model peek at the future to predict the past. We used chronological 5-fold TimeSeriesSplit and put StandardScaler inside a scikit-learn Pipeline so scaling never leaks across folds.
Second, we compared five models spanning simple to complex: Logistic Regression as our baseline, Gaussian Naïve Bayes, a pruned Decision Tree, a calibrated RBF SVM, and a 16-unit MLP neural network to test whether a neural net is actually worth the complexity on 243 rows.
""")

    # ------------------------------------------------------------------
    # SLIDE 8 — DASHBOARD & VISUALIZATIONS (DARK ACCENT, RUBRIC #6)
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    set_bg(s11, HEX_BG_DARK)
    add_header(s11, "06 · Dashboard & Visualizations", "Interactive Streamlit Dashboard · Live Demo", kicker_color=HEX_COBALT_MID, dark=True)

    demo_tabs = [
        ("TAB 01", "Data & FX Explorer", "20-year export timeline,\ntop partners & KHR caveat.", HEX_COBALT),
        ("TAB 02", "ML & Live Sliders", "Benchmark, L2 curve, errors\n& real-time stress sliders.", "#3B82F6"),
        ("TAB 03", "Bayesian What-If", "One-click shock presets,\nDAG plot & policy alerts.", HEX_TEAL),
    ]
    dx = 0.65
    dw = 3.78
    for tag, ttl, desc, accent in demo_tabs:
        add_rect(s11, dx, 2.05, dw, 2.80, fill_hex=HEX_CARD_DARK, line_hex=HEX_BORDER_DARK, line_pt=1.0, rounded=True)
        add_rect(s11, dx, 2.05, dw, 0.08, fill_hex=accent)
        add_text(s11, dx + 0.30, 2.46, dw - 0.60, 0.28, tag, size=10, color=HEX_COBALT_MID, bold=True)
        add_text(s11, dx + 0.30, 2.82, dw - 0.60, 0.48, ttl, size=21, color=HEX_WHITE, bold=True)
        add_text(s11, dx + 0.30, 3.48, dw - 0.60, 0.90, desc, size=13.5, color="#CBD5E1", line_spacing=1.35)
        dx += dw + 0.345

    add_rect(s11, 1.85, 5.42, 9.63, 0.76, fill_hex="#0B1120", line_hex="#334155", line_pt=1.0, rounded=True)
    add_text(s11, 1.85, 5.42, 9.63, 0.76, "Run:  streamlit run app.py   |   Public Link:  GitHub / Streamlit Cloud", size=14.8, color="#7DD3FC", bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    add_footer(s11, 8, dark=True)
    set_notes(s11, """
Here is our interactive Streamlit dashboard with three tabs. You can either run the live demo right here or show this overview and open the app at the end.
Tab 1 explores 20 years of Cambodia exports, top partners, and currency volatility, including the KHR quote-noise note.
Tab 2 shows the ML model benchmark, L2 regularization curve, error analysis, and live sliders to test any currency scenario.
Tab 3 runs the AI101 Bayesian Network "What-If" presets — Calm Regime, Euro Shock, and Global FX Storm — updating the DAG diagram, posterior risk bars, and policy advice live.
The app runs locally with "streamlit run app.py" and is designed for public deployment via GitHub and Streamlit Cloud.
""")

    # ------------------------------------------------------------------
    # SLIDE 9 — RESULTS: ML BENCHMARK & ABLATION
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, HEX_BG_LIGHT)
    add_header(s7, "07 · Results · ML Benchmark", "Simple models beat the neural net on 243 monthly rows")

    add_rect(s7, 0.65, 1.65, 7.62, 4.78, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
    add_picture_fit(s7, p_benchmark, 0.78, 1.80, 7.36, 4.46)

    insight_cards = [
        ("BEST MODEL", "0.645 AUC", "Naïve Bayes leads (F1 0.470)\nvs. MLP neural net (0.582)", HEX_TEAL, HEX_TEAL_SOFT),
        ("MOMENTUM LIFT", "+0.09 to +0.17", "FX-only sits near random (0.42–0.55).\nLagged growth unlocks signal.", HEX_COBALT, HEX_COBALT_SOFT),
        ("IMBALANCE TRAP", "80% Acc / 0.00 F1", "On Contraction, SVM always\npredicts 'normal' — F1 exposes it.", HEX_CORAL, HEX_CORAL_SOFT),
    ]
    iy = 1.65
    for tag, big, sub, col, bg_soft in insight_cards:
        add_rect(s7, 8.58, iy, 4.10, 1.44, fill_hex=bg_soft, line_hex=col, line_pt=0.75, rounded=True)
        add_text(s7, 8.85, iy + 0.16, 3.55, 0.24, tag, size=9.2, color=col, bold=True)
        add_text(s7, 8.85, iy + 0.38, 3.55, 0.44, big, size=22.5, color=HEX_TEXT, bold=True)
        add_text(s7, 8.85, iy + 0.84, 3.55, 0.48, sub, size=11.0, color=HEX_MUTED, line_spacing=1.2)
        iy += 1.67

    add_footer(s7, 9)
    set_notes(s7, """
Here are our chronological 5-fold TimeSeriesSplit results on Export Slowdown (YoY below 5%).
Three big takeaways stand out.
First, Naïve Bayes comes out on top with 0.645 ROC-AUC and 0.470 F1, narrowly beating Logistic Regression at 0.629 — and both beat the MLP neural network at 0.582.
Second, our feature ablation is very honest: pure FX volatility alone scores near random (0.42 to 0.55 AUC). Adding just one momentum feature — last month's export YoY growth — lifts every single model by 0.09 to 0.17 AUC.
Third, notice why accuracy alone lies: on the rarer Export Contraction target, SVM hits 80% accuracy but 0.00 F1 because it simply predicts "no contraction" every time.
""")

    # ------------------------------------------------------------------
    # SLIDE 10 — RESULTS: DRIVERS & REGULARIZATION
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    set_bg(s8, HEX_BG_LIGHT)
    add_header(s8, "07 · Results · Drivers", "Weaker CNY & EUR raise risk — L2 peaks at α = 10")

    add_rect(s8, 0.65, 1.65, 5.85, 4.78, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
    add_picture_fit(s8, p_coefs, 0.78, 1.82, 5.59, 3.82)
    add_text(s8, 0.90, 5.76, 5.35, 0.48, "Weaker CNY (+0.29) and EUR (+0.19) push slowdown risk up;\nstrong prior growth (−1.12) sharply lowers risk.", size=11.2, color=HEX_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.22)

    add_rect(s8, 6.83, 1.65, 5.85, 4.78, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
    add_picture_fit(s8, p_reg, 6.96, 1.82, 5.59, 3.82)
    add_text(s8, 7.08, 5.76, 5.35, 0.48, "Stronger L2 penalty shrinks weights from 2.62 → 0.15\nand lifts CV AUC from 0.624 to 0.631 before underfitting.", size=11.2, color=HEX_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.22)

    add_footer(s8, 10)
    set_notes(s8, """
Looking inside Logistic Regression tells a great economic story.
On the left, prior export growth (-1.12) is the dominant signal. Among currency moves, positive MoM changes in CNY/USD (+0.29) and EUR/USD (+0.19) — meaning the Yuan or Euro weakened against the Dollar — push Cambodian slowdown risk UP. That matches Cambodia's dollarized trade intuition.
On the right is the L2 regularization sweep from AI102 Module 4. As we increase alpha from 0.01 to 200, the weight norm drops smoothly from 2.62 to 0.15, reducing overfitting. Cross-validated AUC peaks at alpha = 10 before dropping due to underfitting.
""")

    # ------------------------------------------------------------------
    # SLIDE 11 — RESULTS: ERROR ANALYSIS & HONEST LIMITS
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    set_bg(s9, HEX_BG_LIGHT)
    add_header(s9, "07 · Results · Error Analysis", "Biggest misses came from non-FX shocks & data spikes")

    add_rect(s9, 0.65, 1.62, 12.03, 3.36, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
    add_picture_fit(s9, p_crisis, 0.78, 1.72, 11.77, 3.16)

    err_cards = [
        ("NON-FX SHOCKS", "Strikes & Lockdowns", "2014 strikes hit −38.3% YoY;\n2021 Delta lockdowns hit −29.8%.", HEX_CORAL),
        ("TOP OUT-OF-FOLD MISSES", "2011-08 & 2020-03", "2011-07 CNY spike triggered 100%\nfalse alarm; COVID onset predicted 8%.", HEX_AMBER),
        ("HONEST LIMIT", "Small Tabular Data", "243 rows favor simple models\nover deep neural networks (Module 4).", HEX_COBALT),
    ]
    ex = 0.65
    ew = 3.78
    for tag, title, desc, col in err_cards:
        add_rect(s9, ex, 5.20, ew, 1.45, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
        add_rect(s9, ex, 5.20, ew, 0.06, fill_hex=col)
        add_text(s9, ex + 0.24, 5.40, ew - 0.48, 0.24, tag, size=8.8, color=col, bold=True)
        add_text(s9, ex + 0.24, 5.66, ew - 0.48, 0.34, title, size=15.0, color=HEX_TEXT, bold=True)
        add_text(s9, ex + 0.24, 6.02, ew - 0.48, 0.50, desc, size=11.0, color=HEX_MUTED, line_spacing=1.22)
        ex += ew + 0.345

    add_footer(s9, 11)
    set_notes(s9, """
Good ML engineering requires checking where models fail.
Looking at the 20-year timeline, Cambodia's steepest export crashes had nothing to do with exchange rates: the 2014 garment strikes pushed exports down 38.3%, and COVID-19 Delta lockdowns in 2021 pushed them down 29.8%.
Our two largest out-of-fold misses illustrate both failure modes: in August 2011, an isolated CNY volatility spike triggered a 100% false alarm while exports boomed 29%; in March 2020, COVID arrived suddenly while FX was still quiet, so the model predicted only 8.4% risk.
Finally, consistent with AI102 Module 4, 243 monthly rows is small tabular data — so simple, regularized models outperform neural networks.
""")

    # ------------------------------------------------------------------
    # SLIDE 12 — RESULTS: AI101 BAYESIAN NETWORK & LOGIC RULES
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    set_bg(s10, HEX_BG_LIGHT)
    add_header(s10, "07 · Results · AI101 Findings", "Bayesian Network & logic rules turn risk into advice", kicker_color=HEX_TEAL)

    add_rect(s10, 0.65, 1.65, 6.65, 4.78, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
    add_picture_fit(s10, p_bn, 0.78, 1.80, 6.39, 4.46)

    # Right top: Scenario probability bars
    add_rect(s10, 7.60, 1.65, 5.08, 2.75, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
    add_text(s10, 7.88, 1.90, 4.5, 0.26, "P(EXPORT SLOWDOWN  |  EVIDENCE)   ·   PRIOR: 30.9%", size=8.8, color=HEX_TEAL, bold=True)
    scenarios = [
        ("Calm Regime", 0.186, HEX_EMERALD),
        ("Euro Shock  (Mom. Unknown)", 0.308, HEX_AMBER),
        ("Compound Shock", 0.569, HEX_CORAL),
    ]
    sy = 2.34
    for lbl, p, col in scenarios:
        add_text(s10, 7.88, sy, 3.4, 0.28, lbl, size=11.5, color=HEX_TEXT, bold=True)
        add_text(s10, 11.45, sy, 0.95, 0.28, f"{p:.1%}", size=11.5, color=col, bold=True, align=PP_ALIGN.RIGHT)
        add_rect(s10, 7.88, sy + 0.30, 4.52, 0.18, fill_hex="#F1F5F9", rounded=True)
        add_rect(s10, 7.88, sy + 0.30, 4.52 * (p / 0.75), 0.18, fill_hex=col, rounded=True)
        sy += 0.65

    # Right bottom: Symbolic policy rules
    add_rect(s10, 7.60, 4.64, 5.08, 1.79, fill_hex=HEX_TEAL_SOFT, line_hex="#5EEAD4", line_pt=0.9, rounded=True)
    add_text(s10, 7.88, 4.86, 4.5, 0.24, "SYMBOLIC LOGIC POLICY ADVISOR  (AI101 MOD. 3)", size=8.8, color=HEX_TEAL, bold=True)
    rules_txt = [
        "R1 · High EUR Vol ∧ High Risk → Hedge EUR",
        "R2 · High CNY ∨ Regional Vol → Watch Rivals",
        "R3/R4 · Compound Shock → Liquidity Buffer",
    ]
    add_bullets(s10, 7.88, 5.18, 4.55, 1.15, rules_txt, size=11.5, color=HEX_TEXT, space_after=5)

    add_footer(s10, 12)
    set_notes(s10, """
Unlike ML models that require every input to be filled in, our AI101 Bayesian Network models an explicit cause-and-effect DAG.
EUR, CNY, and regional THB/VND volatility feed into composite FX Pressure, which combines with Prior Export Momentum to determine Export Slowdown risk.
All Conditional Probability Tables are learned from our real CSV with Laplace smoothing, and we run exact inference by enumeration over all 324 discrete states — so any input can be left as "Unknown".
Notice how cleanly the probability moves: 18.6% in a Calm Regime, 30.8% during a Euro Shock with unknown momentum, and 56.9% in a Compound Shock. Finally, six symbolic logic rules turn those probabilities into plain-English exporter actions.
""")

    # ------------------------------------------------------------------
    # SLIDE 13 — CONCLUSION & FUTURE IMPROVEMENTS
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    set_bg(s12, HEX_BG_LIGHT)
    add_header(s12, "08 · Conclusion & Future Work", "Key takeaways, next steps & sources")

    final_cards = [
        ("KEY TAKEAWAYS", HEX_COBALT, [
            "Partner FX moves affect USD trade.",
            "Simple models beat MLP on 243 rows.",
            "Bayesian AI explains risk clearly.",
        ]),
        ("FUTURE WORK", HEX_TEAL, [
            "Official NBC KHR reference rates.",
            "US/EU PMI & oil controls.",
            "Partner-specific export models.",
        ]),
        ("SOURCES & CREDITS", "#475569", [
            "IMF IMTS (monthly exports).",
            "Yahoo Finance (daily FX).",
            "scikit-learn, NetworkX, Streamlit.",
            "AI assistance disclosed.",
        ]),
    ]
    fx = 0.65
    fw = 3.78
    for ttl, accent, items in final_cards:
        add_rect(s12, fx, 1.75, fw, 3.95, fill_hex=HEX_WHITE, line_hex=HEX_BORDER, rounded=True)
        add_rect(s12, fx, 1.75, fw, 0.08, fill_hex=accent)
        add_text(s12, fx + 0.30, 2.15, fw - 0.60, 0.34, ttl, size=11.0, color=accent, bold=True)
        add_bullets(s12, fx + 0.30, 2.68, fw - 0.60, 2.65, items, size=13.5, color=HEX_MUTED, space_after=16)
        fx += fw + 0.345

    add_text(s12, 0.65, 6.08, 12.03, 0.45, "Thank you  ·  Questions?", size=20, color=HEX_TEXT, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_footer(s12, 13)
    set_notes(s12, """
To wrap up: first, even in Cambodia's dollarized economy, partner and competitor currency swings matter — especially weaker CNY and EUR. Second, on small macroeconomic data, simple well-regularized models beat neural networks. Third, combining ML with a Bayesian Network and logic rules makes risk predictions explainable and actionable.
With more time, we would swap Yahoo's noisy KHR feed for official NBC rates, add global demand indicators like PMI and oil, and build partner-specific models.
All data sources and AI assistance are transparently cited in our report. Thank you — happy to take your questions!
""")

    prs.save(OUT_PPTX)
    print(f"Saved presentation: {OUT_PPTX} ({len(prs.slides)} slides)")
    return OUT_PPTX


if __name__ == "__main__":
    build_presentation()
