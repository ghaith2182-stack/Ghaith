"""Generate realistic synthetic market data for development/demo."""
import numpy as np
import pandas as pd


def _interpolate_keypoints(t, keypoints):
    """Interpolate between keypoints and add realistic noise."""
    kx = [p[0] for p in keypoints]
    ky = [p[1] for p in keypoints]
    return np.interp(t, kx, ky)


def _generate_ohlv(close, daily_vol_pct, volume_mean=11, volume_sigma=0.5):
    """Generate Open/High/Low/Volume from Close prices."""
    n = len(close)
    rng = np.random.default_rng(123)
    dr = close * daily_vol_pct
    open_p = close + rng.normal(0, dr * 0.3)
    high = np.maximum(open_p, close) + np.abs(rng.normal(0, dr * 0.5))
    low = np.minimum(open_p, close) - np.abs(rng.normal(0, dr * 0.5))
    volume = rng.lognormal(mean=volume_mean, sigma=volume_sigma, size=n).astype(int)
    return open_p, high, low, volume


def generate_mock_data():
    """
    Generate ~10 years of synthetic daily market data.
    Returns a DataFrame with columns for gold, silver, DXY, oil, macro, sentiment.
    """
    np.random.seed(42)

    dates = pd.bdate_range(start="2016-01-04", end="2026-04-03")
    n = len(dates)
    t = np.linspace(0, 1, n)

    # ── Gold Close ──────────────────────────────────────────────
    gold_trend = _interpolate_keypoints(t, [
        (0.00, 1060), (0.08, 1350), (0.16, 1200), (0.24, 1280),
        (0.32, 1300), (0.40, 1520), (0.44, 1750), (0.46, 1970),
        (0.50, 1870), (0.54, 1800), (0.60, 1820), (0.66, 1940),
        (0.72, 2050), (0.78, 2200), (0.84, 2400), (0.90, 2700),
        (0.95, 3000), (1.00, 3080),
    ])
    gold_walk = np.cumsum(np.random.normal(0, 3.0, n))
    gold_cycle = 30 * np.sin(2 * np.pi * 4 * t) + 20 * np.sin(2 * np.pi * 9 * t)
    gold_close = np.maximum(gold_trend + gold_walk + gold_cycle, 900)

    gold_open, gold_high, gold_low, gold_vol = _generate_ohlv(gold_close, 0.008)

    # ── Silver Close (derived from gold via ratio) ──────────────
    ratio_trend = _interpolate_keypoints(t, [
        (0.00, 76), (0.20, 80), (0.40, 90), (0.44, 115),
        (0.50, 95), (0.60, 80), (0.70, 83), (0.80, 82),
        (0.90, 85), (1.00, 88),
    ])
    ratio_walk = np.cumsum(np.random.normal(0, 0.2, n))
    gs_ratio = np.maximum(ratio_trend + ratio_walk, 50)
    silver_close = gold_close / gs_ratio

    silver_open, silver_high, silver_low, silver_vol = _generate_ohlv(
        silver_close, 0.012, volume_mean=12, volume_sigma=0.6
    )

    # ── DXY (USD Index — inversely correlated with gold) ────────
    dxy_trend = _interpolate_keypoints(t, [
        (0.00, 99), (0.10, 95), (0.20, 103), (0.30, 97),
        (0.40, 99), (0.46, 93), (0.50, 90), (0.56, 93),
        (0.62, 105), (0.70, 107), (0.78, 104), (0.86, 106),
        (0.94, 104), (1.00, 103),
    ])
    dxy_close = dxy_trend + np.cumsum(np.random.normal(0, 0.12, n))

    # ── WTI Crude Oil ───────────────────────────────────────────
    oil_trend = _interpolate_keypoints(t, [
        (0.00, 32), (0.10, 53), (0.20, 70), (0.30, 58),
        (0.38, 60), (0.42, 18), (0.46, 40), (0.52, 68),
        (0.58, 80), (0.64, 120), (0.70, 80), (0.78, 78),
        (0.86, 75), (0.94, 70), (1.00, 68),
    ])
    wti_close = np.maximum(oil_trend + np.cumsum(np.random.normal(0, 0.5, n)), 12)

    # Brent ≈ WTI + spread
    brent_close = wti_close + np.abs(np.random.normal(3.0, 1.0, n))

    # ── Build daily DataFrame ───────────────────────────────────
    df = pd.DataFrame({
        "gold_open": gold_open, "gold_high": gold_high,
        "gold_low": gold_low, "gold_close": gold_close,
        "gold_volume": gold_vol,
        "silver_open": silver_open, "silver_high": silver_high,
        "silver_low": silver_low, "silver_close": silver_close,
        "silver_volume": silver_vol,
        "dxy_close": dxy_close,
        "wti_close": wti_close,
        "brent_close": brent_close,
    }, index=dates)
    df.index.name = "date"

    # ── Macro indicators (monthly → forward-fill to daily) ──────
    monthly = pd.date_range(start="2016-01-01", end="2026-04-01", freq="MS")
    nm = len(monthly)
    mt = np.linspace(0, 1, nm)

    cpi = _interpolate_keypoints(mt, [
        (0.0, 237), (0.25, 252), (0.45, 258), (0.55, 272),
        (0.65, 296), (0.80, 308), (1.0, 315),
    ]) + np.cumsum(np.random.normal(0, 0.15, nm))

    fed_rate = _interpolate_keypoints(mt, [
        (0.0, 0.50), (0.15, 1.25), (0.28, 2.40), (0.38, 1.75),
        (0.42, 0.25), (0.50, 0.25), (0.58, 0.50), (0.68, 3.50),
        (0.74, 5.25), (0.82, 5.50), (0.90, 4.75), (1.0, 4.25),
    ])

    t10y = _interpolate_keypoints(mt, [
        (0.0, 2.1), (0.25, 2.8), (0.42, 0.6), (0.50, 1.0),
        (0.60, 1.6), (0.70, 3.5), (0.78, 4.8), (0.85, 4.3),
        (0.92, 4.1), (1.0, 4.0),
    ]) + np.random.normal(0, 0.08, nm)

    macro = pd.DataFrame(
        {"cpi": cpi, "fed_rate": fed_rate, "treasury_10y": t10y},
        index=monthly,
    )
    macro.index.name = "date"
    macro_daily = macro.reindex(dates).ffill().bfill()
    df = df.join(macro_daily)

    # ── Sentiment score (correlated loosely with momentum) ──────
    ret5 = pd.Series(gold_close, index=dates).pct_change(5).fillna(0)
    sentiment_signal = ret5 * 8
    sentiment_noise = np.random.normal(0, 0.15, n)
    df["sentiment_score"] = np.clip(sentiment_signal + sentiment_noise + 0.03, -1, 1)

    return df


if __name__ == "__main__":
    data = generate_mock_data()
    print(data.shape)
    print(data.tail())
    print(data.describe())
