"""Feature engineering for time-series forecasting."""
import pandas as pd
import numpy as np


def engineer_features(df, target="gold_close"):
    """
    Create lag features, rolling averages, volatility indicators,
    momentum signals, and cross-asset ratios.
    """
    result = df.copy()
    price = result[target]
    prefix = target.split("_")[0]  # 'gold' or 'silver'

    # ── Lag features ────────────────────────────────────────────
    for lag in [1, 3, 5, 7, 14, 30]:
        result[f"{target}_lag_{lag}"] = price.shift(lag)

    # ── Returns ─────────────────────────────────────────────────
    result[f"{target}_return_1d"] = price.pct_change(1)
    result[f"{target}_return_5d"] = price.pct_change(5)
    result[f"{target}_return_20d"] = price.pct_change(20)

    # ── Simple & Exponential Moving Averages ────────────────────
    for w in [7, 14, 30, 50, 200]:
        result[f"{target}_sma_{w}"] = price.rolling(w).mean()
        result[f"{target}_ema_{w}"] = price.ewm(span=w, adjust=False).mean()

    # ── ATR (Average True Range, 14-day) ────────────────────────
    high_col = f"{prefix}_high"
    low_col = f"{prefix}_low"
    if high_col in result.columns and low_col in result.columns:
        h = result[high_col]
        l = result[low_col]
        prev_c = price.shift(1)
        tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        result[f"{target}_atr_14"] = tr.rolling(14).mean()

    # ── Bollinger Bands (20-day, 2σ) ────────────────────────────
    sma20 = price.rolling(20).mean()
    std20 = price.rolling(20).std()
    result[f"{target}_bb_upper"] = sma20 + 2 * std20
    result[f"{target}_bb_lower"] = sma20 - 2 * std20
    result[f"{target}_bb_pctb"] = (price - result[f"{target}_bb_lower"]) / (
        result[f"{target}_bb_upper"] - result[f"{target}_bb_lower"]
    )

    # ── Historical Volatility (30-day) ──────────────────────────
    returns = price.pct_change()
    result[f"{target}_vol_30"] = returns.rolling(30).std() * np.sqrt(252)

    # ── RSI (14-day) ────────────────────────────────────────────
    delta = price.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    result[f"{target}_rsi_14"] = 100 - (100 / (1 + rs))

    # ── MACD (12 / 26 / 9) ─────────────────────────────────────
    ema12 = price.ewm(span=12, adjust=False).mean()
    ema26 = price.ewm(span=26, adjust=False).mean()
    result[f"{target}_macd"] = ema12 - ema26
    result[f"{target}_macd_signal"] = result[f"{target}_macd"].ewm(span=9, adjust=False).mean()
    result[f"{target}_macd_hist"] = result[f"{target}_macd"] - result[f"{target}_macd_signal"]

    # ── Cross-asset features ────────────────────────────────────
    if "gold_close" in result.columns and "silver_close" in result.columns:
        result["gold_silver_ratio"] = result["gold_close"] / result["silver_close"]
    if "gold_close" in result.columns and "wti_close" in result.columns:
        result["gold_oil_ratio"] = result["gold_close"] / result["wti_close"]
    if "dxy_close" in result.columns:
        result[f"{target}_dxy_corr_30"] = price.rolling(30).corr(result["dxy_close"])

    # ── Macro-derived features ──────────────────────────────────
    if "cpi" in result.columns:
        result["cpi_mom"] = result["cpi"].pct_change(21)  # ~1 month
    if "treasury_10y" in result.columns and "cpi" in result.columns:
        cpi_yoy = result["cpi"].pct_change(252).fillna(0) * 100
        result["real_yield"] = result["treasury_10y"] - cpi_yoy

    # ── Day / month features ────────────────────────────────────
    result["day_of_week"] = result.index.dayofweek
    result["month"] = result.index.month

    return result


def get_feature_columns(df, target="gold_close"):
    """Return list of feature column names (exclude targets and raw OHLV)."""
    exclude_patterns = [
        "gold_open", "gold_high", "gold_low", "gold_volume",
        "silver_open", "silver_high", "silver_low", "silver_volume",
    ]
    exclude_targets = ["gold_close", "silver_close"]
    cols = [
        c for c in df.columns
        if c not in exclude_targets and c not in exclude_patterns
    ]
    return cols
