"""Fetch, clean, merge, and engineer monthly FX volatility and Cambodian export data.

Data sources:
1. IMF International Trade in Goods (IMTS) SDMX 2.1 API — monthly Cambodia exports (FOB, USD).
2. Yahoo Finance chart API — daily exchange rates (foreign currency per 1 USD).

Outputs (saved in ./data/):
- imf_exports_raw.csv     : Pivoted monthly Cambodia exports by partner (USD millions)
- fx_monthly_raw.csv      : Monthly mean rates, realized annualized volatility (%), and MoM returns
- cambodia_fx_exports.csv : Merged, feature-engineered modeling dataset
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

import certifi
import numpy as np
import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

IMF_BASE_URL = "https://api.imf.org/external/sdmx/2.1/data/IMTS/KHM.XG_FOB_USD.{cp}.M?startPeriod=2005-01"
IMF_ACCEPT = "application/vnd.sdmx.data+csv;version=1.0.0"

PARTNERS = {
    "G001": "exports_world_m",
    "USA": "exports_usa_m",
    "G163": "exports_eur_area_m",
    "CHN": "exports_chn_m",
    "VNM": "exports_vnm_m",
    "THA": "exports_tha_m",
    "JPN": "exports_jpn_m",
}

YF_BASE_URL = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    "?period1=1104537600&period2=1798761600&interval=1d"
)

# All series will be standardized to "foreign currency per 1 USD"
FX_TICKERS = {
    "eur": ("EURUSD=X", True),   # Invert EUR/USD -> EUR per 1 USD
    "cny": ("CNY=X", False),
    "thb": ("THB=X", False),
    "vnd": ("VND=X", False),
    "khr": ("KHR=X", False),
    "jpy": ("JPY=X", False),
}

GLITCH_LOG_RET_THRESHOLD = 0.15
MIN_TRADING_DAYS_PER_MONTH = 10


def _fetch_imf_csv(partner_code: str) -> str:
    url = IMF_BASE_URL.format(cp=partner_code)
    headers = {"Accept": IMF_ACCEPT}
    try:
        resp = requests.get(url, headers=headers, verify=certifi.where(), timeout=30)
        resp.raise_for_status()
        return resp.text
    except requests.exceptions.SSLError:
        result = subprocess.run(
            ["curl", "-sS", "-m", "30", "-H", f"Accept: {IMF_ACCEPT}", url],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout


def fetch_imf_exports() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for cp_code, col_name in PARTNERS.items():
        print(f"Fetching IMF IMTS exports for {cp_code} ({col_name})...")
        try:
            csv_text = _fetch_imf_csv(cp_code)
            df = pd.read_csv(io.StringIO(csv_text))
        except Exception as exc:
            print(f"  [WARN] Failed to fetch {cp_code}: {exc}")
            continue

        if df.empty or "TIME_PERIOD" not in df.columns or "OBS_VALUE" not in df.columns:
            print(f"  [WARN] No observation rows returned for {cp_code}")
            continue

        sub = df[["TIME_PERIOD", "OBS_VALUE"]].copy()
        sub["OBS_VALUE"] = pd.to_numeric(sub["OBS_VALUE"], errors="coerce")
        sub = sub.dropna(subset=["TIME_PERIOD", "OBS_VALUE"])
        # Convert 'YYYY-M01' -> month-start Timestamp 'YYYY-MM-01'
        sub["date"] = pd.to_datetime(
            sub["TIME_PERIOD"].astype(str).str.replace("-M", "-", regex=False) + "-01",
            format="%Y-%m-%d",
            errors="coerce",
        )
        sub = sub.dropna(subset=["date"])
        # Raw OBS_VALUE is in USD -> convert to USD millions
        sub[col_name] = sub["OBS_VALUE"] / 1e6
        sub = sub.groupby("date", as_index=False)[col_name].last()
        print(f"  -> {len(sub)} monthly rows ({sub['date'].min().date()} to {sub['date'].max().date()})")
        frames.append(sub)

    if not frames:
        raise RuntimeError("No IMF export series could be fetched.")

    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on="date", how="outer")

    merged = merged.sort_values("date").reset_index(drop=True)
    return merged


def fetch_yahoo_fx() -> tuple[pd.DataFrame, dict[str, int]]:
    monthly_frames: list[pd.DataFrame] = []
    glitch_counts: dict[str, int] = {}

    headers = {"User-Agent": "Mozilla/5.0"}

    for ccy, (ticker, invert) in FX_TICKERS.items():
        print(f"Fetching Yahoo Finance FX {ticker} -> {ccy}_per_usd...")
        url = YF_BASE_URL.format(ticker=ticker)
        resp = requests.get(url, headers=headers, verify=certifi.where(), timeout=30)
        resp.raise_for_status()
        payload = resp.json()

        result = payload["chart"]["result"][0]
        timestamps = result["timestamp"]
        closes = result["indicators"]["quote"][0]["close"]

        daily = pd.DataFrame({"timestamp": timestamps, "close": closes})
        daily["close"] = pd.to_numeric(daily["close"], errors="coerce")
        daily = daily.dropna(subset=["close"])
        daily = daily[daily["close"] > 0].copy()

        daily["date"] = (
            pd.to_datetime(daily["timestamp"], unit="s", utc=True)
            .dt.tz_convert(None)
            .dt.normalize()
        )
        daily = daily.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

        daily["rate"] = 1.0 / daily["close"] if invert else daily["close"]
        daily["log_ret"] = np.log(daily["rate"] / daily["rate"].shift(1))

        # Remove obvious single-day feed glitches where |daily log return| > 15%
        glitch_mask = daily["log_ret"].abs() > GLITCH_LOG_RET_THRESHOLD
        n_glitches = int(glitch_mask.sum())
        glitch_counts[ccy] = n_glitches
        daily.loc[glitch_mask, "log_ret"] = np.nan

        daily["month"] = daily["date"].dt.to_period("M").dt.to_timestamp(how="start")

        agg = (
            daily.groupby("month")
            .agg(
                rate_mean=("rate", "median"),
                vol_std=("log_ret", "std"),
                n_days=("log_ret", "count"),
            )
            .reset_index()
            .rename(columns={"month": "date"})
        )
        agg = agg.sort_values("date").reset_index(drop=True)

        # Require at least 10 valid trading days for a month's realized volatility
        agg.loc[agg["n_days"] < MIN_TRADING_DAYS_PER_MONTH, "vol_std"] = np.nan

        # Use median monthly rate to guard against single-day spike glitches, then label as {ccy}_rate
        out = pd.DataFrame(
            {
                "date": agg["date"],
                f"{ccy}_rate": agg["rate_mean"],
                f"{ccy}_vol": agg["vol_std"] * np.sqrt(252) * 100.0,
                f"{ccy}_ret_mom": agg["rate_mean"].pct_change() * 100.0,
            }
        )
        print(
            f"  -> {len(daily)} daily rows | {n_glitches} glitch return(s) filtered | "
            f"{out[f'{ccy}_vol'].notna().sum()} valid monthly vol rows"
        )
        monthly_frames.append(out)

    merged = monthly_frames[0]
    for f in monthly_frames[1:]:
        merged = merged.merge(f, on="date", how="outer")

    merged = merged.sort_values("date").reset_index(drop=True)

    # Composite multi-currency partner/competitor volatility index (excludes KHR)
    partner_vol_cols = ["eur_vol", "cny_vol", "thb_vol", "vnd_vol", "jpy_vol"]
    merged["fx_vol_index"] = merged[partner_vol_cols].mean(axis=1)
    return merged, glitch_counts


def build_features(exports_df: pd.DataFrame, fx_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    exp_clean = exports_df.dropna(subset=["exports_world_m"]).copy()
    df = exp_clean.merge(fx_df, on="date", how="inner").sort_values("date").reset_index(drop=True)

    # Targets from world exports
    df["export_yoy_pct"] = (df["exports_world_m"] / df["exports_world_m"].shift(12) - 1.0) * 100.0
    df["export_mom_pct"] = (df["exports_world_m"] / df["exports_world_m"].shift(1) - 1.0) * 100.0
    df["exports_yoy_lag1"] = df["export_yoy_pct"].shift(1)

    vol_cols = [f"{ccy}_vol" for ccy in FX_TICKERS] + ["fx_vol_index"]
    ret_cols = [f"{ccy}_ret_mom" for ccy in FX_TICKERS]

    # Lagged features (t-1, t-2, t-3) and 3-month rolling average volatilities
    for col in vol_cols:
        for lag in (1, 2, 3):
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        df[f"{col}_roll3"] = df[col].rolling(window=3, min_periods=3).mean()

    for col in ret_cols:
        for lag in (1, 2, 3):
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    # Calendar seasonality features
    month_num = df["date"].dt.month
    df["month_sin"] = np.sin(2.0 * np.pi * month_num / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * month_num / 12.0)

    # Core columns that must be non-null for modeling
    core_cols = (
        ["date", "exports_world_m", "export_yoy_pct", "export_mom_pct", "exports_yoy_lag1"]
        + vol_cols
        + [f"{col}_lag{lag}" for col in vol_cols for lag in (1, 2, 3)]
        + [f"{col}_roll3" for col in vol_cols]
        + [f"{col}_lag{lag}" for col in ret_cols for lag in (1, 2, 3)]
        + ["month_sin", "month_cos"]
    )

    model_df = df.dropna(subset=core_cols).copy().reset_index(drop=True)
    model_df["export_contraction"] = (model_df["export_yoy_pct"] < 0.0).astype(int)
    model_df["export_slowdown"] = (model_df["export_yoy_pct"] < 5.0).astype(int)

    core_cols_with_targets = core_cols + ["export_contraction", "export_slowdown"]
    return model_df, core_cols_with_targets


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    exports_df = fetch_imf_exports()
    exports_path = DATA_DIR / "imf_exports_raw.csv"
    exports_df.to_csv(exports_path, index=False)

    fx_df, glitch_counts = fetch_yahoo_fx()
    fx_path = DATA_DIR / "fx_monthly_raw.csv"
    fx_df.to_csv(fx_path, index=False)

    model_df, core_cols = build_features(exports_df, fx_df)
    model_path = DATA_DIR / "cambodia_fx_exports.csv"
    model_df.to_csv(model_path, index=False)

    print("\n=== DATASET SUMMARY ===")
    print(f"Saved: {exports_path} ({len(exports_df)} rows, {len(exports_df.columns)} cols)")
    print(f"Saved: {fx_path} ({len(fx_df)} rows, {len(fx_df.columns)} cols)")
    print(f"Saved: {model_path} ({len(model_df)} rows, {len(model_df.columns)} cols)")
    print(f"Date range: {model_df['date'].min().date()} to {model_df['date'].max().date()}")
    print(f"NaNs in core columns: {int(model_df[core_cols].isna().sum().sum())}")
    print(
        f"World exports (USD M): min={model_df['exports_world_m'].min():.1f}, "
        f"median={model_df['exports_world_m'].median():.1f}, max={model_df['exports_world_m'].max():.1f}"
    )

    print("\nGlitch log-returns filtered (|r| > 15%):")
    for ccy, cnt in glitch_counts.items():
        print(f"  {ccy.upper()}: {cnt}")

    print("\nAnnualized monthly FX volatility (%) — min / median / max:")
    for ccy in list(FX_TICKERS.keys()) + ["fx_vol_index"]:
        col = f"{ccy}_vol" if ccy != "fx_vol_index" else ccy
        s = model_df[col]
        print(f"  {col:13s}: {s.min():6.2f} / {s.median():6.2f} / {s.max():6.2f}")

    print("\nTarget class counts:")
    print("  export_contraction (YoY < 0%):", model_df["export_contraction"].value_counts().sort_index().to_dict())
    print("  export_slowdown    (YoY < 5%):", model_df["export_slowdown"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
