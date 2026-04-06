"""Configuration for the Gold/Silver Prediction System."""
import os

# --- API Keys (set via environment variables) ---
FRED_API_KEY = os.environ.get("FRED_API_KEY", "")
NEWS_API_KEY = os.environ.get("NEWS_API_KEY", "")

# --- Data Settings ---
DATA_START_DATE = "2016-01-04"
DATA_END_DATE = "2026-04-03"
CACHE_DIR = os.path.join(os.path.dirname(__file__), "data", "cache")

# --- Ticker Symbols (yfinance) ---
TICKERS = {
    "gold": "GC=F",
    "silver": "SI=F",
    "wti": "CL=F",
    "brent": "BZ=F",
    "dxy": "DX-Y.NYB",
}

# --- FRED Series IDs ---
FRED_SERIES = {
    "cpi": "CPIAUCSL",
    "fed_rate": "FEDFUNDS",
    "treasury_10y": "DGS10",
}

# --- Feature Engineering ---
LAG_PERIODS = [1, 3, 5, 7, 14, 30]
SMA_WINDOWS = [7, 14, 30, 50, 200]
ATR_PERIOD = 14
BOLLINGER_PERIOD = 20
BOLLINGER_STD = 2
RSI_PERIOD = 14

# --- Model Settings ---
TRAIN_RATIO = 0.8
FORECAST_HORIZONS = [7, 30]
XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

# --- Server ---
HOST = "0.0.0.0"
PORT = 5000
DEBUG = True
