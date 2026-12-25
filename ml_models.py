"""AI102 (Machine Learning) module for Cambodia FX Volatility & Export Risk.

Implements:
- Leak-free scikit-learn Pipelines (StandardScaler inside every CV fold)
- Chronological TimeSeriesSplit (5-fold) benchmark across 5 classifiers:
  Logistic Regression (Baseline), Gaussian Naïve Bayes, Pruned Decision Tree,
  Calibrated RBF SVM, and Regularized Neural Network (MLPClassifier)
- Feature ablation: FX-only vs. FX + prior export momentum
- L2 regularization sweep (bias-variance trade-off curve)
- Chronological out-of-fold error analysis annotated with Cambodian macro episodes
- Live scenario prediction across all fitted models

Note: `khr_vol` is intentionally excluded from ML features because Yahoo Finance's
`KHR=X` feed exhibits thin-market quote noise compared to NBC's managed official rate.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "cambodia_fx_exports.csv"
RAW_EXPORTS_PATH = BASE_DIR / "data" / "imf_exports_raw.csv"

FX_ONLY_FEATURES = [
    "eur_vol_lag1",
    "cny_vol_lag1",
    "thb_vol_lag1",
    "jpy_vol_lag1",
    "fx_vol_index_roll3",
    "eur_ret_mom_lag1",
    "cny_ret_mom_lag1",
    "thb_ret_mom_lag1",
    "month_sin",
    "month_cos",
]

FULL_FEATURES = FX_ONLY_FEATURES + ["exports_yoy_lag1"]

FEATURE_LABELS = {
    "eur_vol_lag1": "EUR Volatility (t-1, %)",
    "cny_vol_lag1": "CNY Volatility (t-1, %)",
    "thb_vol_lag1": "THB Volatility (t-1, %)",
    "jpy_vol_lag1": "JPY Volatility (t-1, %)",
    "fx_vol_index_roll3": "Composite FX Vol Index (3m avg, %)",
    "eur_ret_mom_lag1": "EUR/USD MoM % Change (t-1)",
    "cny_ret_mom_lag1": "CNY/USD MoM % Change (t-1)",
    "thb_ret_mom_lag1": "THB/USD MoM % Change (t-1)",
    "month_sin": "Seasonality (sin month)",
    "month_cos": "Seasonality (cos month)",
    "exports_yoy_lag1": "Prior Export YoY Growth (t-1, %)",
}

TARGET_LABELS = {
    "export_slowdown": "Export Slowdown (YoY < 5%)",
    "export_contraction": "Export Contraction (YoY < 0%)",
}


def load_dataset(path: Path | str | None = None) -> pd.DataFrame:
    csv_path = Path(path) if path is not None else DATA_PATH
    df = pd.read_csv(csv_path, parse_dates=["date"])
    return df.sort_values("date").reset_index(drop=True)


def get_feature_cols(feature_mode: str = "full") -> list[str]:
    if feature_mode == "fx_only":
        return list(FX_ONLY_FEATURES)
    return list(FULL_FEATURES)


def _make_logreg(alpha: float) -> LogisticRegression:
    """Create a version-safe LogisticRegression across scikit-learn <1.10 and >=1.10."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000)
    return LogisticRegression(C=1.0 / alpha, class_weight="balanced", max_iter=1000)


def build_models(random_state: int = 42) -> dict[str, Any]:
    return {
        "Logistic Regression (Baseline)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", _make_logreg(alpha=2.0)),
            ]
        ),
        "Naïve Bayes": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", GaussianNB()),
            ]
        ),
        "Decision Tree (Pruned)": DecisionTreeClassifier(
            max_depth=3,
            min_samples_leaf=8,
            ccp_alpha=0.01,
            class_weight="balanced",
            random_state=random_state,
        ),
        "SVM (RBF, Calibrated)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(
                            C=1.0,
                            kernel="rbf",
                            class_weight="balanced",
                            random_state=random_state,
                        ),
                        cv=3,
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "Neural Network (MLP)": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(16,),
                        alpha=1.0,
                        max_iter=1500,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def _annotate_episode(dt: pd.Timestamp) -> str:
    y, m = dt.year, dt.month
    if (y == 2008 and m >= 9) or y == 2009:
        return "2008–2009 Global Financial Crisis"
    if y == 2014:
        return "2014 Garment Strikes / Post-Election Disruption"
    if y in (2020, 2021):
        return "2020–2021 COVID-19 & Delta Lockdowns"
    if y == 2023:
        return "2023 Global Demand Slowdown"
    return "Normal / Idiosyncratic Month"


def evaluate_models(
    df: pd.DataFrame,
    target: str = "export_slowdown",
    feature_mode: str = "full",
    n_splits: int = 5,
) -> dict[str, Any]:
    feature_cols = get_feature_cols(feature_mode)
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=int)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    models = build_models()

    # Track out-of-fold predictions across test indices
    oof_probs: dict[str, np.ndarray] = {
        name: np.full(len(df), np.nan, dtype=float) for name in models
    }
    oof_folds = np.full(len(df), np.nan, dtype=float)

    summary_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []

    for model_name, model_template in models.items():
        aucs, pr_aucs, f1s, precs, recs, accs = [], [], [], [], [], []
        for fold_idx, (tr_idx, te_idx) in enumerate(tscv.split(X), start=1):
            y_tr, y_te = y[tr_idx], y[te_idx]
            if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
                continue

            model = clone(model_template)
            model.fit(X[tr_idx], y_tr)
            proba = model.predict_proba(X[te_idx])[:, 1]
            pred = (proba >= 0.5).astype(int)

            oof_probs[model_name][te_idx] = proba
            oof_folds[te_idx] = fold_idx

            roc = roc_auc_score(y_te, proba)
            pr = average_precision_score(y_te, proba)
            f1 = f1_score(y_te, pred, zero_division=0)
            prec = precision_score(y_te, pred, zero_division=0)
            rec = recall_score(y_te, pred, zero_division=0)
            acc = accuracy_score(y_te, pred)

            aucs.append(roc)
            pr_aucs.append(pr)
            f1s.append(f1)
            precs.append(prec)
            recs.append(rec)
            accs.append(acc)

            fold_rows.append(
                {
                    "Model": model_name,
                    "Fold": fold_idx,
                    "Test Start": df.iloc[te_idx[0]]["date"].strftime("%Y-%m"),
                    "Test End": df.iloc[te_idx[-1]]["date"].strftime("%Y-%m"),
                    "ROC-AUC": roc,
                    "PR-AUC": pr,
                    "F1": f1,
                    "Accuracy": acc,
                }
            )

        summary_rows.append(
            {
                "Model": model_name,
                "ROC-AUC (mean)": float(np.mean(aucs)) if aucs else np.nan,
                "ROC-AUC (std)": float(np.std(aucs)) if aucs else np.nan,
                "PR-AUC (mean)": float(np.mean(pr_aucs)) if pr_aucs else np.nan,
                "F1 (mean)": float(np.mean(f1s)) if f1s else np.nan,
                "Precision (mean)": float(np.mean(precs)) if precs else np.nan,
                "Recall (mean)": float(np.mean(recs)) if recs else np.nan,
                "Accuracy (mean)": float(np.mean(accs)) if accs else np.nan,
                "Folds Used": len(aucs),
            }
        )

    metrics_df = (
        pd.DataFrame(summary_rows)
        .sort_values("ROC-AUC (mean)", ascending=False)
        .reset_index(drop=True)
    )
    fold_df = pd.DataFrame(fold_rows)

    oof_df = pd.DataFrame(
        {
            "date": df["date"],
            "exports_world_m": df["exports_world_m"],
            "export_yoy_pct": df["export_yoy_pct"],
            "fx_vol_index": df["fx_vol_index"],
            "eur_vol": df["eur_vol"],
            "actual": y,
            "fold": oof_folds,
        }
    )
    for model_name, probs in oof_probs.items():
        oof_df[model_name] = probs
    oof_df = oof_df.dropna(subset=["fold"]).reset_index(drop=True)
    oof_df["fold"] = oof_df["fold"].astype(int)

    # Fit final models on full dataset for live what-if scenario predictions
    fitted_models: dict[str, Any] = {}
    for model_name, model_template in models.items():
        m = clone(model_template)
        m.fit(X, y)
        fitted_models[model_name] = m

    # Extract standardized Logistic Regression coefficients
    lr_clf = fitted_models["Logistic Regression (Baseline)"].named_steps["clf"]
    coef_df = (
        pd.DataFrame(
            {
                "Feature": feature_cols,
                "Label": [FEATURE_LABELS.get(c, c) for c in feature_cols],
                "Coefficient": lr_clf.coef_[0],
                "Abs Coefficient": np.abs(lr_clf.coef_[0]),
            }
        )
        .sort_values("Abs Coefficient", ascending=True)
        .reset_index(drop=True)
    )

    return {
        "target": target,
        "feature_mode": feature_mode,
        "feature_cols": feature_cols,
        "metrics_df": metrics_df,
        "fold_df": fold_df,
        "oof_df": oof_df,
        "fitted_models": fitted_models,
        "coef_df": coef_df,
    }


def run_ablation(
    df: pd.DataFrame,
    target: str = "export_slowdown",
    n_splits: int = 5,
) -> pd.DataFrame:
    fx_res = evaluate_models(df, target=target, feature_mode="fx_only", n_splits=n_splits)["metrics_df"]
    full_res = evaluate_models(df, target=target, feature_mode="full", n_splits=n_splits)["metrics_df"]

    merged = fx_res[["Model", "ROC-AUC (mean)", "F1 (mean)"]].merge(
        full_res[["Model", "ROC-AUC (mean)", "F1 (mean)"]],
        on="Model",
        suffixes=(" [FX Only]", " [FX + Momentum]"),
    )
    merged["AUC Gain"] = merged["ROC-AUC (mean) [FX + Momentum]"] - merged["ROC-AUC (mean) [FX Only]"]
    return merged.sort_values("ROC-AUC (mean) [FX + Momentum]", ascending=False).reset_index(drop=True)


def run_regularization_sweep(
    df: pd.DataFrame,
    target: str = "export_slowdown",
    feature_mode: str = "full",
    n_splits: int = 5,
) -> pd.DataFrame:
    feature_cols = get_feature_cols(feature_mode)
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=int)

    alphas = [0.01, 0.1, 0.5, 2.0, 10.0, 50.0, 200.0]
    tscv = TimeSeriesSplit(n_splits=n_splits)

    rows = []
    for alpha in alphas:
        tr_aucs, cv_aucs, norms = [], [], []
        for tr_idx, te_idx in tscv.split(X):
            y_tr, y_te = y[tr_idx], y[te_idx]
            if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
                continue
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", _make_logreg(alpha=alpha)),
                ]
            )
            pipe.fit(X[tr_idx], y_tr)
            tr_aucs.append(roc_auc_score(y_tr, pipe.predict_proba(X[tr_idx])[:, 1]))
            cv_aucs.append(roc_auc_score(y_te, pipe.predict_proba(X[te_idx])[:, 1]))
            norms.append(float(np.linalg.norm(pipe.named_steps["clf"].coef_[0])))

        rows.append(
            {
                "alpha": alpha,
                "train_auc": float(np.mean(tr_aucs)),
                "cv_auc": float(np.mean(cv_aucs)),
                "weight_l2_norm": float(np.mean(norms)),
            }
        )

    return pd.DataFrame(rows)


def build_error_analysis(
    oof_df: pd.DataFrame,
    model_col: str = "Logistic Regression (Baseline)",
    top_n: int = 10,
) -> pd.DataFrame:
    err = oof_df[["date", "exports_world_m", "export_yoy_pct", "fx_vol_index", "actual", model_col]].copy()
    err = err.rename(columns={model_col: "pred_prob"})
    err["abs_error"] = np.abs(err["actual"] - err["pred_prob"])
    err["pred_label"] = (err["pred_prob"] >= 0.5).astype(int)
    err["error_type"] = np.where(
        (err["actual"] == 1) & (err["pred_prob"] < 0.5),
        "False Negative (Missed Slowdown)",
        np.where(
            (err["actual"] == 0) & (err["pred_prob"] >= 0.5),
            "False Positive (False Alarm)",
            "Correct (Low Confidence)",
        ),
    )
    err["historical_context"] = err["date"].apply(_annotate_episode)
    err = err.sort_values("abs_error", ascending=False).head(top_n).reset_index(drop=True)
    err["date"] = err["date"].dt.strftime("%Y-%m")
    return err[
        [
            "date",
            "export_yoy_pct",
            "fx_vol_index",
            "actual",
            "pred_prob",
            "abs_error",
            "error_type",
            "historical_context",
        ]
    ]


def predict_live_scenario(
    fitted_models: dict[str, Any],
    feature_cols: list[str],
    input_dict: dict[str, float],
) -> pd.DataFrame:
    row = np.array([[float(input_dict[c]) for c in feature_cols]], dtype=float)
    preds = []
    for model_name, model in fitted_models.items():
        prob = float(model.predict_proba(row)[0, 1])
        preds.append(
            {
                "Model": model_name,
                "Stress Probability": prob,
                "Prediction": "At Risk" if prob >= 0.5 else "Normal",
            }
        )
    return pd.DataFrame(preds).sort_values("Stress Probability", ascending=False).reset_index(drop=True)


def main() -> None:
    df = load_dataset()
    print(f"Loaded {len(df)} monthly rows ({df['date'].min().date()} to {df['date'].max().date()})")

    for target in ("export_slowdown", "export_contraction"):
        print(f"\n================ {TARGET_LABELS[target]} ================")
        res = evaluate_models(df, target=target, feature_mode="full", n_splits=5)
        print("\n--- 5-Fold TimeSeriesSplit Benchmark (FX + Export Momentum) ---")
        print(res["metrics_df"].round(3).to_string(index=False))

        print("\n--- Feature Ablation (FX Only vs. FX + Momentum) ---")
        ab = run_ablation(df, target=target, n_splits=5)
        print(ab.round(3).to_string(index=False))

    print("\n--- L2 Regularization Sweep (Export Slowdown, Logistic Regression) ---")
    reg = run_regularization_sweep(df, target="export_slowdown", feature_mode="full")
    print(reg.round(3).to_string(index=False))

    main_res = evaluate_models(df, target="export_slowdown", feature_mode="full")
    print("\n--- Logistic Regression Standardized Coefficients ---")
    print(main_res["coef_df"][["Label", "Coefficient"]].round(3).to_string(index=False))

    print("\n--- Top 10 Out-of-Fold Error Analysis (Export Slowdown) ---")
    ea = build_error_analysis(main_res["oof_df"], top_n=10)
    print(ea.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
