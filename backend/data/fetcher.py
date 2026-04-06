"""Data fetcher — tries real APIs, falls back to cached/mock data."""
import os
import pandas as pd
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import config
from data.mock_generator import generate_mock_data


def _try_yfinance():
    """Attempt to fetch real data via yfinance and transform to our schema."""
    try:
        import yfinance as yf
        tickers = list(config.TICKERS.values())
        raw = yf.download(
            tickers,
            start=config.DATA_START_DATE,
            end=config.DATA_END_DATE,
            progress=False,
            auto_adjust=True,
        )
        if raw is None or raw.empty:
            return None

        # yfinance returns MultiIndex: (Price, Ticker)
        # We need: gold_close, gold_open, silver_close, etc.
        name_map = {v: k for k, v in config.TICKERS.items()}
        frames = {}

        for price_type in ["Close", "Open", "High", "Low", "Volume"]:
            for ticker_symbol, internal_name in name_map.items():
                try:
                    series = raw[price_type][ticker_symbol]
                    col_name = f"{internal_name}_{price_type.lower()}"
                    frames[col_name] = series
                except KeyError:
                    continue

        if not frames:
            return None

        df = pd.DataFrame(frames)
        df.index.name = "date"
        df = df.dropna(subset=["gold_close", "silver_close"])
        print(f"[DataFetcher] yfinance: loaded {len(df)} rows of real data")
        return df

    except Exception as e:
        print(f"[DataFetcher] yfinance failed: {e}")
        return None


def _try_fred():
    """Attempt to fetch FRED macro data."""
    if not config.FRED_API_KEY:
        return None
    try:
        from fredapi import Fred
        fred = Fred(api_key=config.FRED_API_KEY)
        frames = {}
        for name, series_id in config.FRED_SERIES.items():
            frames[name] = fred.get_series(series_id)
        return pd.DataFrame(frames)
    except Exception:
        return None


def _merge_fred(df, fred_df):
    """Merge monthly FRED data into daily price DataFrame (forward-fill)."""
    fred_daily = fred_df.reindex(df.index, method="ffill")
    for col in fred_daily.columns:
        df[col] = fred_daily[col]
    return df


class DataFetcher:
    """Fetches market data from APIs or falls back to mock/cached data."""

    def __init__(self):
        self.cache_dir = config.CACHE_DIR
        os.makedirs(self.cache_dir, exist_ok=True)
        self._data = None

    def fetch(self, force_refresh=False):
        """
        Returns a single DataFrame with all data aligned to daily frequency.
        Priority: real APIs → cache → mock data.
        """
        cache_path = os.path.join(self.cache_dir, "combined_data.csv")

        # 1. Try real yfinance data first
        real_data = _try_yfinance()

        if real_data is not None:
            # Try to enrich with FRED macro data
            fred_data = _try_fred()
            if fred_data is not None:
                real_data = _merge_fred(real_data, fred_data)
                print("[DataFetcher] FRED macro data merged successfully")
            else:
                # Add mock macro columns so the rest of the app doesn't break
                real_data["cpi"] = 300.0
                real_data["fed_rate"] = 4.25
                real_data["treasury_10y"] = 4.05
                real_data["sentiment_score"] = 0.0
                print("[DataFetcher] No FRED key — using placeholder macro values")

            self._data = real_data
            self._data.to_csv(cache_path)
            return self._data

        # 2. Use cache if real data failed
        if os.path.exists(cache_path):
            print("[DataFetcher] yfinance failed — loading from cache")
            self._data = pd.read_csv(
                cache_path, index_col="date", parse_dates=True
            )
            return self._data

        # 3. Last resort: mock data
        print("[DataFetcher] Using mock data (no API keys, no cache)")
        self._data = generate_mock_data()
        self._data.to_csv(cache_path)
        return self._data

    def get_data(self):
        if self._data is None:
            return self.fetch()
        return self._data
