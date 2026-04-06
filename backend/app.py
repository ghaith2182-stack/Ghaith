"""Flask API server — serves predictions and the frontend dashboard."""
import os
import sys
import json
import math
import traceback

# Ensure backend modules are importable
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import numpy as np
import pandas as pd

import config
from data.fetcher import DataFetcher
from features.engineer import engineer_features, get_feature_columns
from models.arima_model import ARIMAForecaster
from models.xgboost_model import XGBoostForecaster
from models.evaluator import calc_metrics, compare_models, rank_models

# Try Prophet (optional)
try:
    from models.prophet_model import ProphetForecaster, PROPHET_AVAILABLE
except Exception:
    PROPHET_AVAILABLE = False

# ── App Setup ───────────────────────────────────────────────────
app = Flask(__name__, static_folder=os.path.join(os.path.dirname(__file__), "..", "frontend"))
CORS(app)


# ── NaN-safe JSON helper (Flask 2.2+ ignores json_encoder) ────
def _clean_for_json(obj):
    """Recursively replace NaN/Inf with None so jsonify doesn't break."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, np.floating):
        v = float(obj)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_for_json(v) for v in obj]
    return obj


def safe_jsonify(data):
    """jsonify() wrapper that strips NaN/Inf values first."""
    return jsonify(_clean_for_json(data))

# ── Global State ────────────────────────────────────────────────
fetcher = DataFetcher()
cache = {
    "raw_data": None,
    "featured_data": {},
    "models": {},
    "forecasts": {},
    "metrics": {},
    "feature_importance": {},
}


def _ensure_data():
    """Load and cache raw data."""
    if cache["raw_data"] is None:
        cache["raw_data"] = fetcher.fetch()
    return cache["raw_data"]


def _ensure_features(metal="gold"):
    """Engineer features for the given metal."""
    target = f"{metal}_close"
    if target not in cache["featured_data"]:
        raw = _ensure_data()
        featured = engineer_features(raw, target=target)
        featured = featured.replace([np.inf, -np.inf], np.nan).dropna()
        cache["featured_data"][target] = featured
    return cache["featured_data"][target]


def _train_and_forecast(metal="gold"):
    """Train all models, evaluate on test set, then retrain on ALL data for forecast."""
    if metal in cache["forecasts"] and cache["forecasts"][metal]:
        return

    target = f"{metal}_close"
    df = _ensure_features(metal)

    # ── Phase 1: Train/Test split for EVALUATION metrics ──────
    split_idx = int(len(df) * config.TRAIN_RATIO)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    train_prices = train_df[target]
    test_prices = test_df[target]

    feature_cols = get_feature_columns(df, target)
    X_train = train_df[feature_cols]
    y_train = train_df[target]
    X_test = test_df[feature_cols]
    y_test = test_df[target]

    # Full data for production forecast
    all_prices = df[target]
    X_all = df[feature_cols]
    y_all = df[target]

    results = {}
    forecasts = {}

    # ── ARIMA ─────────────────────────────────────────────────
    print(f"[{metal}] Training ARIMA...")
    try:
        # Evaluate on split
        arima_eval = ARIMAForecaster()
        arima_eval.fit(train_prices)
        arima_test_pred = arima_eval.predict(steps=len(test_prices))["forecast"]
        eval_len = min(len(test_prices), 100)
        results["ARIMA"] = {
            "actual": test_prices.values[:eval_len].tolist(),
            "predicted": arima_test_pred[:eval_len],
        }

        # Retrain on ALL data for production forecast
        print(f"[{metal}] Retraining ARIMA on full dataset for forecast...")
        arima_full = ARIMAForecaster()
        arima_full.fit(all_prices)
        for horizon in config.FORECAST_HORIZONS:
            key = f"arima_{horizon}d"
            forecasts[key] = arima_full.predict(steps=horizon)

        cache["models"][f"{metal}_arima"] = arima_full
    except Exception as e:
        print(f"  ARIMA failed: {e}")
        traceback.print_exc()

    # ── XGBoost ───────────────────────────────────────────────
    print(f"[{metal}] Training XGBoost...")
    try:
        # Evaluate on split
        xgb_eval = XGBoostForecaster(params=config.XGBOOST_PARAMS)
        xgb_eval.fit(X_train, y_train)
        xgb_test_pred = xgb_eval.predict_test(X_test)
        results["XGBoost"] = {
            "actual": y_test.values.tolist(),
            "predicted": xgb_test_pred.tolist(),
        }

        # Retrain on ALL data for production forecast
        print(f"[{metal}] Retraining XGBoost on full dataset for forecast...")
        xgb_full = XGBoostForecaster(params=config.XGBOOST_PARAMS)
        xgb_full.fit(X_all, y_all)

        last_features = X_all.iloc[-1]
        last_price = float(y_all.iloc[-1])
        for horizon in config.FORECAST_HORIZONS:
            key = f"xgboost_{horizon}d"
            forecasts[key] = xgb_full.predict_multistep(
                last_features, last_price, steps=horizon
            )

        cache["models"][f"{metal}_xgboost"] = xgb_full
        cache["feature_importance"][metal] = xgb_full.get_feature_importance()
    except Exception as e:
        print(f"  XGBoost failed: {e}")
        traceback.print_exc()

    # ── Prophet (optional) ────────────────────────────────────
    if PROPHET_AVAILABLE:
        print(f"[{metal}] Training Prophet...")
        try:
            # Evaluate
            prophet_eval = ProphetForecaster()
            prophet_eval.fit(train_prices)
            prophet_test_pred = prophet_eval.predict_test(test_prices.index)
            results["Prophet"] = {
                "actual": test_prices.values.tolist(),
                "predicted": prophet_test_pred.tolist(),
            }

            # Retrain on all data
            print(f"[{metal}] Retraining Prophet on full dataset...")
            prophet_full = ProphetForecaster()
            prophet_full.fit(all_prices)
            for horizon in config.FORECAST_HORIZONS:
                key = f"prophet_{horizon}d"
                forecasts[key] = prophet_full.predict(steps=horizon)

            cache["models"][f"{metal}_prophet"] = prophet_full
        except Exception as e:
            print(f"  Prophet failed: {e}")
    else:
        print(f"[{metal}] Prophet not installed — skipping")

    # ── Evaluate ──────────────────────────────────────────────
    metrics = compare_models(results)
    ranking = rank_models(metrics)

    cache["forecasts"][metal] = forecasts
    cache["metrics"][metal] = {
        "comparison": metrics,
        "ranking": [(n, m) for n, m, _ in ranking],
        "best_model": ranking[0][0] if ranking else "N/A",
    }

    print(f"[{metal}] Training complete. Best model: {cache['metrics'][metal]['best_model']}")


# ═══════════════════════════════════════════════════════════════
# ROUTES — Static files
# ═══════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/css/<path:filename>")
def serve_css(filename):
    return send_from_directory(os.path.join(app.static_folder, "css"), filename)


@app.route("/js/<path:filename>")
def serve_js(filename):
    return send_from_directory(os.path.join(app.static_folder, "js"), filename)


# ═══════════════════════════════════════════════════════════════
# ROUTES — API
# ═══════════════════════════════════════════════════════════════

@app.route("/api/prices")
def api_prices():
    """Return historical price data for charting."""
    metal = request.args.get("metal", "gold")
    period = request.args.get("period", "5y")  # 1m, 3m, 1y, 5y, all
    raw = _ensure_data()

    # Filter by period
    periods_map = {"1m": 21, "3m": 63, "6m": 126, "1y": 252, "5y": 1260, "all": len(raw)}
    n_days = periods_map.get(period, 1260)
    df = raw.tail(n_days)

    prefix = metal
    featured = _ensure_features(metal)
    target = f"{metal}_close"

    # Build response
    data = {
        "dates": df.index.strftime("%Y-%m-%d").tolist(),
        "open": df[f"{prefix}_open"].round(2).tolist(),
        "high": df[f"{prefix}_high"].round(2).tolist(),
        "low": df[f"{prefix}_low"].round(2).tolist(),
        "close": df[f"{prefix}_close"].round(2).tolist(),
        "volume": df[f"{prefix}_volume"].tolist(),
    }

    # Add indicators from featured data (aligned to same dates)
    feat_slice = featured.reindex(df.index)
    for col_suffix in ["sma_50", "sma_200", "bb_upper", "bb_lower"]:
        col = f"{target}_{col_suffix}"
        if col in feat_slice.columns:
            data[col_suffix] = feat_slice[col].round(2).tolist()

    # Current price info
    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else df.iloc[-1]
    current = float(last[f"{prefix}_close"])
    prev_close = float(prev[f"{prefix}_close"])
    change = current - prev_close
    change_pct = (change / prev_close) * 100

    data["current_price"] = round(current, 2)
    data["price_change"] = round(change, 2)
    data["price_change_pct"] = round(change_pct, 2)

    return safe_jsonify(data)


@app.route("/api/forecast/<metal>")
def api_forecast(metal):
    """Return forecast data for gold or silver."""
    if metal not in ("gold", "silver"):
        return safe_jsonify({"error": "Metal must be 'gold' or 'silver'"}), 400

    _train_and_forecast(metal)

    raw = _ensure_data()
    last_date = raw.index[-1]
    dates_7 = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=7)
    dates_30 = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=30)

    forecasts = cache["forecasts"].get(metal, {})
    response = {
        "metal": metal,
        "current_price": round(float(raw[f"{metal}_close"].iloc[-1]), 2),
        "last_date": last_date.strftime("%Y-%m-%d"),
        "forecasts_7d": {},
        "forecasts_30d": {},
    }

    for model_name in ["arima", "xgboost", "prophet"]:
        key_7 = f"{model_name}_7d"
        key_30 = f"{model_name}_30d"
        if key_7 in forecasts:
            fc = forecasts[key_7]
            response["forecasts_7d"][model_name] = {
                "dates": dates_7[:len(fc["forecast"])].strftime("%Y-%m-%d").tolist(),
                **{k: [round(v, 2) for v in vals] for k, vals in fc.items()},
            }
        if key_30 in forecasts:
            fc = forecasts[key_30]
            response["forecasts_30d"][model_name] = {
                "dates": dates_30[:len(fc["forecast"])].strftime("%Y-%m-%d").tolist(),
                **{k: [round(v, 2) for v in vals] for k, vals in fc.items()},
            }

    return safe_jsonify(response)


@app.route("/api/models/compare")
def api_compare():
    """Return model evaluation metrics."""
    metal = request.args.get("metal", "gold")
    _train_and_forecast(metal)
    return safe_jsonify(cache["metrics"].get(metal, {}))


@app.route("/api/macro")
def api_macro():
    """Return latest macro indicator values."""
    raw = _ensure_data()
    last = raw.iloc[-1]
    prev = raw.iloc[-5] if len(raw) > 5 else raw.iloc[0]

    def _indicator(col, label, fmt=":.2f"):
        val = float(last[col]) if col in last.index else 0
        prev_val = float(prev[col]) if col in prev.index else val
        change = val - prev_val
        return {
            "label": label, "value": round(val, 2),
            "change": round(change, 2),
            "trend": "up" if change > 0 else ("down" if change < 0 else "flat"),
        }

    return safe_jsonify({
        "dxy": _indicator("dxy_close", "USD Index (DXY)"),
        "wti": _indicator("wti_close", "WTI Crude Oil"),
        "brent": _indicator("brent_close", "Brent Crude"),
        "cpi": _indicator("cpi", "US CPI"),
        "fed_rate": _indicator("fed_rate", "Fed Funds Rate"),
        "treasury": _indicator("treasury_10y", "10Y Treasury"),
        "sentiment": {
            "label": "News Sentiment",
            "value": round(float(last.get("sentiment_score", 0)), 2),
            "trend": "bullish" if float(last.get("sentiment_score", 0)) > 0.1 else (
                "bearish" if float(last.get("sentiment_score", 0)) < -0.1 else "neutral"
            ),
        },
    })


@app.route("/api/features")
def api_features():
    """Return feature importance from XGBoost."""
    metal = request.args.get("metal", "gold")
    _train_and_forecast(metal)
    importance = cache.get("feature_importance", {}).get(metal, {})
    return safe_jsonify(importance)


@app.route("/api/ratio")
def api_ratio():
    """Return gold/silver ratio history."""
    raw = _ensure_data()
    period = request.args.get("period", "5y")
    periods_map = {"1m": 21, "3m": 63, "1y": 252, "5y": 1260, "all": len(raw)}
    n_days = periods_map.get(period, 1260)
    df = raw.tail(n_days)
    ratio = (df["gold_close"] / df["silver_close"]).round(2)
    return safe_jsonify({
        "dates": df.index.strftime("%Y-%m-%d").tolist(),
        "ratio": ratio.tolist(),
    })


@app.route("/api/refresh")
def api_refresh():
    """Clear cache and retrain."""
    cache["raw_data"] = None
    cache["featured_data"] = {}
    cache["models"] = {}
    cache["forecasts"] = {}
    cache["metrics"] = {}
    cache["feature_importance"] = {}
    return safe_jsonify({"status": "Cache cleared. Models will retrain on next request."})


# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  Precious Metals Forecast System")
    print(f"  http://localhost:{config.PORT}")
    print("=" * 60)
    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
