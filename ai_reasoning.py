"""AI101 (Artificial Intelligence) module: Bayesian Network & Symbolic Logic Rules.

Implements:
- 6-node Bayesian Network learned from historical Cambodian export & FX data with
  Laplace-smoothed Conditional Probability Tables (CPTs):
      EUR_Vol ──────┐
      CNY_Vol ──────┼──► FX_Pressure ──► Export_Slowdown
      Regional_Vol ─┘                         ▲
      Prior_Momentum ─────────────────────────┘
- Exact inference by enumeration supporting full or partial ("Unknown") evidence
- NetworkX + Matplotlib DAG visualization showing observed vs. inferred probabilities
- Declarative propositional/first-order style Policy Rule Engine (AI101 Module 3)
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cambodia_fx_exports.csv"

VOL_STATES = ["Low", "Medium", "High"]
MOMENTUM_STATES = ["Weak", "Strong"]
OUTCOME_STATES = ["Normal", "Slowdown"]

DAG_EDGES = [
    ("EUR_Vol", "FX_Pressure"),
    ("CNY_Vol", "FX_Pressure"),
    ("Regional_Vol", "FX_Pressure"),
    ("FX_Pressure", "Export_Slowdown"),
    ("Prior_Momentum", "Export_Slowdown"),
]

NODE_DISPLAY = {
    "EUR_Vol": "EUR Volatility\n(t-1)",
    "CNY_Vol": "CNY Volatility\n(t-1)",
    "Regional_Vol": "THB/VND Vol\n(t-1)",
    "Prior_Momentum": "Prior Export\nMomentum (t-1)",
    "FX_Pressure": "Composite FX\nPressure (3m)",
    "Export_Slowdown": "Export Stress\nRisk (t)",
}


def _discretize_tertiles(series: pd.Series) -> tuple[pd.Series, tuple[float, float]]:
    q1, q2 = float(series.quantile(1 / 3)), float(series.quantile(2 / 3))
    labels = np.where(series <= q1, "Low", np.where(series <= q2, "Medium", "High"))
    return pd.Series(labels, index=series.index, dtype="object"), (q1, q2)


def _normalize_row(counts: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    smoothed = counts.astype(float) + alpha
    return smoothed / smoothed.sum()


class ExportBayesianNetwork:
    """Exact discrete Bayesian Network for FX volatility & Cambodian export risk."""

    def __init__(self, alpha: float = 1.0, target: str = "export_slowdown") -> None:
        self.alpha = alpha
        self.target = target
        self.thresholds: dict[str, tuple[float, float]] = {}
        self.priors: dict[str, dict[str, float]] = {}
        self.cpt_fx: dict[tuple[str, str, str], dict[str, float]] = {}
        self.cpt_export: dict[tuple[str, str], dict[str, float]] = {}
        self.base_rate_slowdown: float = 0.0
        self.raw_base_rate: float = 0.0
        self.discrete_df: pd.DataFrame | None = None

    def fit(self, df: pd.DataFrame) -> "ExportBayesianNetwork":
        d = pd.DataFrame(index=df.index)
        d["EUR_Vol"], self.thresholds["EUR_Vol"] = _discretize_tertiles(df["eur_vol_lag1"])
        d["CNY_Vol"], self.thresholds["CNY_Vol"] = _discretize_tertiles(df["cny_vol_lag1"])
        regional_series = 0.5 * (df["thb_vol_lag1"] + df["vnd_vol_lag1"])
        d["Regional_Vol"], self.thresholds["Regional_Vol"] = _discretize_tertiles(regional_series)
        d["FX_Pressure"], self.thresholds["FX_Pressure"] = _discretize_tertiles(df["fx_vol_index_roll3"])

        mom_cutoff = 5.0 if self.target == "export_slowdown" else 0.0
        d["Prior_Momentum"] = np.where(df["exports_yoy_lag1"] < mom_cutoff, "Weak", "Strong")
        d["Export_Slowdown"] = np.where(df[self.target] == 1, "Slowdown", "Normal")
        self.discrete_df = d
        self.raw_base_rate = float((df[self.target] == 1).mean())

        # Learn root priors with Laplace smoothing
        for node, states in [
            ("EUR_Vol", VOL_STATES),
            ("CNY_Vol", VOL_STATES),
            ("Regional_Vol", VOL_STATES),
            ("Prior_Momentum", MOMENTUM_STATES),
        ]:
            counts = np.array([(d[node] == s).sum() for s in states], dtype=float)
            probs = _normalize_row(counts, alpha=self.alpha)
            self.priors[node] = dict(zip(states, probs))

        # Learn P(FX_Pressure | EUR_Vol, CNY_Vol, Regional_Vol)
        for e, c, r in itertools.product(VOL_STATES, VOL_STATES, VOL_STATES):
            mask = (d["EUR_Vol"] == e) & (d["CNY_Vol"] == c) & (d["Regional_Vol"] == r)
            sub = d.loc[mask, "FX_Pressure"]
            counts = np.array([(sub == f).sum() for f in VOL_STATES], dtype=float)
            probs = _normalize_row(counts, alpha=self.alpha)
            self.cpt_fx[(e, c, r)] = dict(zip(VOL_STATES, probs))

        # Learn P(Export_Slowdown | FX_Pressure, Prior_Momentum)
        for f, m in itertools.product(VOL_STATES, MOMENTUM_STATES):
            mask = (d["FX_Pressure"] == f) & (d["Prior_Momentum"] == m)
            sub = d.loc[mask, "Export_Slowdown"]
            counts = np.array([(sub == s).sum() for s in OUTCOME_STATES], dtype=float)
            probs = _normalize_row(counts, alpha=self.alpha)
            self.cpt_export[(f, m)] = dict(zip(OUTCOME_STATES, probs))

        # Compute prior marginal P(Export_Slowdown = Slowdown) under the fitted BN
        empty_post = self.infer({})
        self.base_rate_slowdown = empty_post["export_slowdown"]["Slowdown"]
        return self

    def infer(self, evidence: dict[str, str] | None = None) -> dict[str, Any]:
        """Exact inference by enumeration over all 324 discrete joint states."""
        ev = {
            k: v
            for k, v in (evidence or {}).items()
            if v is not None and v != "Unknown"
        }

        fx_dist = {f: 0.0 for f in VOL_STATES}
        exp_dist = {s: 0.0 for s in OUTCOME_STATES}

        for e, c, r, m, f, s in itertools.product(
            VOL_STATES,
            VOL_STATES,
            VOL_STATES,
            MOMENTUM_STATES,
            VOL_STATES,
            OUTCOME_STATES,
        ):
            assign = {
                "EUR_Vol": e,
                "CNY_Vol": c,
                "Regional_Vol": r,
                "Prior_Momentum": m,
                "FX_Pressure": f,
                "Export_Slowdown": s,
            }
            if any(assign[k] != v for k, v in ev.items()):
                continue

            p = (
                self.priors["EUR_Vol"][e]
                * self.priors["CNY_Vol"][c]
                * self.priors["Regional_Vol"][r]
                * self.priors["Prior_Momentum"][m]
                * self.cpt_fx[(e, c, r)][f]
                * self.cpt_export[(f, m)][s]
            )
            fx_dist[f] += p
            exp_dist[s] += p

        z_fx = sum(fx_dist.values())
        z_exp = sum(exp_dist.values())
        if z_exp <= 0:
            raise ValueError(f"Zero probability evidence configuration: {ev}")

        fx_norm = {k: v / z_fx for k, v in fx_dist.items()}
        exp_norm = {k: v / z_exp for k, v in exp_dist.items()}

        return {
            "evidence": ev,
            "fx_pressure": fx_norm,
            "export_slowdown": exp_norm,
            "slowdown_prob": exp_norm["Slowdown"],
            "base_rate": self.base_rate_slowdown,
            "raw_base_rate": self.raw_base_rate,
        }

    def cpt_export_table(self) -> pd.DataFrame:
        rows = []
        for (f, m), dist in self.cpt_export.items():
            rows.append(
                {
                    "FX_Pressure": f,
                    "Prior_Momentum": m,
                    "P(Normal)": dist["Normal"],
                    "P(Slowdown)": dist["Slowdown"],
                }
            )
        return pd.DataFrame(rows)

    def cpt_fx_table(self) -> pd.DataFrame:
        rows = []
        for (e, c, r), dist in self.cpt_fx.items():
            rows.append(
                {
                    "EUR_Vol": e,
                    "CNY_Vol": c,
                    "Regional_Vol": r,
                    "P(Low)": dist["Low"],
                    "P(Medium)": dist["Medium"],
                    "P(High)": dist["High"],
                }
            )
        return pd.DataFrame(rows)

    def verify_cpts(self, tol: float = 1e-9) -> bool:
        for node, dist in self.priors.items():
            assert abs(sum(dist.values()) - 1.0) < tol, f"Prior {node} sum != 1"
        for key, dist in self.cpt_fx.items():
            assert abs(sum(dist.values()) - 1.0) < tol, f"CPT FX {key} sum != 1"
        for key, dist in self.cpt_export.items():
            assert abs(sum(dist.values()) - 1.0) < tol, f"CPT Export {key} sum != 1"
        return True


def evaluate_policy_rules(
    evidence: dict[str, str],
    posterior: dict[str, Any],
) -> list[dict[str, str]]:
    """Evaluate declarative logic rules (AI101 Module 3) against evidence & posteriors."""
    eur = evidence.get("EUR_Vol", "Unknown")
    cny = evidence.get("CNY_Vol", "Unknown")
    reg = evidence.get("Regional_Vol", "Unknown")
    mom = evidence.get("Prior_Momentum", "Unknown")
    p_slow = float(posterior["slowdown_prob"])
    p_fx_low = float(posterior["fx_pressure"]["Low"])
    p_fx_high = float(posterior["fx_pressure"]["High"])

    triggered: list[dict[str, str]] = []

    # R4: Systemic multi-currency shock
    if eur == "High" and cny == "High" and reg == "High":
        triggered.append(
            {
                "id": "R4",
                "severity": "high",
                "logic_formula": "HighVol(EUR) ∧ HighVol(CNY) ∧ HighVol(Regional) → SystemicShock",
                "title": "Systemic Multi-Currency FX Shock",
                "recommendation": (
                    "Broad FX hedging advised across non-USD contracts. Prioritize USD-invoiced "
                    "orders (e.g., US market) and build short-term working capital buffers."
                ),
            }
        )

    # R1: EUR volatility + elevated export stress
    if eur == "High" and p_slow >= 0.35:
        triggered.append(
            {
                "id": "R1",
                "severity": "high",
                "logic_formula": "HighVol(EUR) ∧ HighRisk(Export) → HedgeEUR",
                "title": "EU Garment & Footwear Buyer Risk",
                "recommendation": (
                    "European buyers face unstable EUR-to-USD prices. Consider forward contracts "
                    "on EUR receivables and shorter payment terms for Q+1 shipments."
                ),
            }
        )

    # R2: Competitor / input currency stress
    if cny == "High" or reg == "High":
        triggered.append(
            {
                "id": "R2",
                "severity": "medium",
                "logic_formula": "HighVol(CNY) ∨ HighVol(Regional) → MonitorCompetitors",
                "title": "Regional Competitor & Input-Cost Alert",
                "recommendation": (
                    "Track price competitiveness against Vietnam/Thailand/China factories and watch "
                    "USD costs of imported Chinese textiles & raw inputs."
                ),
            }
        )

    # R3: Weak prior momentum + elevated FX pressure
    if mom == "Weak" and p_fx_low < 0.50:
        triggered.append(
            {
                "id": "R3",
                "severity": "high",
                "logic_formula": "WeakMomentum(Exports) ∧ ¬LowPressure(FX) → CompoundRisk",
                "title": "Compounding Export Slowdown Risk",
                "recommendation": (
                    f"Prior export growth is already weak while FX pressure is non-low "
                    f"(P(High FX Pressure) = {p_fx_high:.0%}). Delay aggressive capacity expansion "
                    "and diversify buyers across ASEAN/North America."
                ),
            }
        )

    # R5: Moderate watchlist
    if 0.30 <= p_slow < 0.50 and not any(r["severity"] == "high" for r in triggered):
        triggered.append(
            {
                "id": "R5",
                "severity": "medium",
                "logic_formula": "0.30 ≤ P(ExportStress) < 0.50 → Watchlist",
                "title": "Moderate Export Risk Watchlist",
                "recommendation": (
                    "Review quarterly buyer contracts and request updated FX quotes before "
                    "locking fixed USD selling prices for the next 60–90 days."
                ),
            }
        )

    # R6: Fallback calm regime
    if not triggered:
        triggered.append(
            {
                "id": "R6",
                "severity": "low",
                "logic_formula": "LowRisk(Export) ∧ ¬FXShock → NormalOperations",
                "title": "Normal Operating Regime",
                "recommendation": (
                    "No acute FX-volatility alarm triggered. Maintain routine monthly monitoring "
                    "of partner exchange rates and export order pipelines."
                ),
            }
        )

    return triggered


def plot_bayesian_network(
    evidence: dict[str, str] | None,
    posterior: dict[str, Any],
) -> plt.Figure:
    """Render the 3-tier DAG using NetworkX and Matplotlib."""
    ev = {k: v for k, v in (evidence or {}).items() if v and v != "Unknown"}

    g = nx.DiGraph()
    g.add_edges_from(DAG_EDGES)

    pos = {
        "EUR_Vol": (0.0, 2.0),
        "CNY_Vol": (1.5, 2.0),
        "Regional_Vol": (3.0, 2.0),
        "FX_Pressure": (1.5, 1.0),
        "Prior_Momentum": (3.6, 1.0),
        "Export_Slowdown": (2.5, 0.0),
    }

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    labels = {}
    node_colors = []
    edge_colors = []

    for node in g.nodes():
        if node in ev:
            labels[node] = f"{NODE_DISPLAY[node]}\n[{ev[node]}]"
            node_colors.append("#DBEAFE")  # blue tint: observed evidence
            edge_colors.append("#1D4ED8")
        elif node == "FX_Pressure":
            p_high = posterior["fx_pressure"]["High"]
            labels[node] = f"{NODE_DISPLAY[node]}\nP(High)={p_high:.0%}"
            node_colors.append("#FEF3C7")  # amber: latent/intermediate
            edge_colors.append("#B45309")
        elif node == "Export_Slowdown":
            p_slow = posterior["slowdown_prob"]
            labels[node] = f"{NODE_DISPLAY[node]}\nP(Stress)={p_slow:.0%}"
            node_colors.append("#FEE2E2" if p_slow >= 0.45 else "#DCFCE7")
            edge_colors.append("#B91C1C" if p_slow >= 0.45 else "#15803D")
        else:
            labels[node] = f"{NODE_DISPLAY[node]}\n[Marginalized]"
            node_colors.append("#F3F4F6")  # gray: unobserved root
            edge_colors.append("#6B7280")

    nx.draw_networkx_edges(
        g,
        pos,
        ax=ax,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=18,
        width=2.0,
        edge_color="#64748B",
        node_size=3600,
        connectionstyle="arc3,rad=0.04",
    )
    nx.draw_networkx_nodes(
        g,
        pos,
        ax=ax,
        node_size=3600,
        node_color=node_colors,
        edgecolors=edge_colors,
        linewidths=2.2,
    )
    nx.draw_networkx_labels(
        g,
        pos,
        labels=labels,
        ax=ax,
        font_size=8.2,
        font_weight="bold",
        font_color="#111827",
    )

    legend_handles = [
        mpatches.Patch(facecolor="#DBEAFE", edgecolor="#1D4ED8", linewidth=1.5, label="Observed Evidence"),
        mpatches.Patch(facecolor="#F3F4F6", edgecolor="#6B7280", linewidth=1.5, label="Unobserved (Summed Out)"),
        mpatches.Patch(facecolor="#FEF3C7", edgecolor="#B45309", linewidth=1.5, label="Inferred Intermediate"),
        mpatches.Patch(facecolor="#DCFCE7", edgecolor="#15803D", linewidth=1.5, label="Target: Low Risk (<45%)"),
        mpatches.Patch(facecolor="#FEE2E2", edgecolor="#B91C1C", linewidth=1.5, label="Target: Elevated Risk (≥45%)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=False,
        fontsize=7.6,
    )
    ax.set_xlim(-0.75, 4.35)
    ax.set_ylim(-0.55, 2.55)
    ax.axis("off")
    fig.tight_layout()
    return fig


def fit_bayesian_network(
    df: pd.DataFrame | None = None,
    target: str = "export_slowdown",
    alpha: float = 1.0,
) -> ExportBayesianNetwork:
    if df is None:
        df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    bn = ExportBayesianNetwork(alpha=alpha, target=target).fit(df)
    bn.verify_cpts()
    return bn


def main() -> None:
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    bn = fit_bayesian_network(df, target="export_slowdown", alpha=1.0)
    print("CPT verification passed (all rows sum to 1.0).")
    print(f"Raw base rate P(Slowdown) = {bn.raw_base_rate:.3f} | BN prior = {bn.base_rate_slowdown:.3f}")
    print("\nTertile thresholds (% annualized vol):")
    for k, (q1, q2) in bn.thresholds.items():
        print(f"  {k:13s}: Low <= {q1:.2f} | Medium <= {q2:.2f} | High > {q2:.2f}")

    scenarios = {
        "Calm Regime": {"EUR_Vol": "Low", "CNY_Vol": "Low", "Regional_Vol": "Low", "Prior_Momentum": "Strong"},
        "Euro Shock": {"EUR_Vol": "High", "CNY_Vol": "Medium", "Regional_Vol": "Low", "Prior_Momentum": "Unknown"},
        "Compound Shock": {"EUR_Vol": "High", "CNY_Vol": "High", "Regional_Vol": "High", "Prior_Momentum": "Weak"},
    }
    for name, ev in scenarios.items():
        post = bn.infer(ev)
        assert abs(sum(post["fx_pressure"].values()) - 1.0) < 1e-9
        assert abs(sum(post["export_slowdown"].values()) - 1.0) < 1e-9
        rules = evaluate_policy_rules(ev, post)
        print(f"\n--- Scenario: {name} ---")
        print(f"  Evidence: {ev}")
        print(
            f"  P(FX_Pressure): Low={post['fx_pressure']['Low']:.3f}, "
            f"Med={post['fx_pressure']['Medium']:.3f}, High={post['fx_pressure']['High']:.3f}"
        )
        print(f"  P(Export_Slowdown = Slowdown): {post['slowdown_prob']:.3f}")
        for r in rules:
            print(f"  [{r['id']} / {r['severity'].upper()}] {r['logic_formula']} -> {r['title']}")


if __name__ == "__main__":
    main()
