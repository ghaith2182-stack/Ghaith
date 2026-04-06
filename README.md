# 🪙 Precious Metals Forecast System

A production-ready gold and silver price prediction web application using **ARIMA**, **XGBoost**, and optional **Prophet** models with confidence intervals.

![Dashboard](docs/dashboard-preview.png)

## Features

- **3 Forecasting Models**: ARIMA, XGBoost (with quantile regression), Prophet (optional)
- **7-Day & 30-Day Predictions** with 80% and 95% confidence intervals
- **Feature Engineering**: Lags, SMA/EMA, ATR, Bollinger Bands, RSI, MACD, cross-asset ratios
- **Macro Indicators**: DXY, Oil, CPI, Fed Rate, 10Y Treasury
- **News Sentiment**: Sentiment scoring (mock data for now)
- **Model Comparison**: MAE, RMSE, MAPE evaluation metrics
- **Interactive Dashboard**: Dark-themed, responsive, Chart.js-powered

## Quick Start

### 1. Install Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Run the Server

```bash
cd backend
python app.py
```

### 3. Open the Dashboard

Navigate to **http://localhost:5000** in your browser.

## Project Structure

```
gold-silver-predictor/
├── backend/
│   ├── app.py                 # Flask API server
│   ├── config.py              # Configuration & constants
│   ├── requirements.txt       # Python dependencies
│   ├── data/
│   │   ├── fetcher.py         # Data acquisition (API + mock fallback)
│   │   ├── mock_generator.py  # Synthetic data generator
│   │   └── cache/             # Cached CSV data
│   ├── features/
│   │   └── engineer.py        # Feature engineering pipeline
│   └── models/
│       ├── arima_model.py     # Auto-ARIMA forecasting
│       ├── xgboost_model.py   # XGBoost with quantile CI
│       ├── prophet_model.py   # Prophet (optional)
│       └── evaluator.py       # Model comparison metrics
├── frontend/
│   ├── index.html             # Dashboard HTML
│   ├── css/styles.css         # Dark theme styles
│   └── js/
│       ├── api.js             # Backend API client
│       ├── charts.js          # Chart.js configurations
│       └── app.js             # Main app controller
└── README.md
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/prices?metal=gold&period=5y` | GET | Historical OHLCV data |
| `/api/forecast/gold` | GET | 7-day & 30-day forecasts |
| `/api/models/compare?metal=gold` | GET | Model evaluation metrics |
| `/api/macro` | GET | Macro indicator values |
| `/api/features?metal=gold` | GET | XGBoost feature importance |
| `/api/ratio?period=5y` | GET | Gold/Silver ratio history |
| `/api/refresh` | GET | Clear cache & retrain |

## Adding Real API Keys

Set environment variables before running:

```bash
set FRED_API_KEY=your_key_here
set NEWS_API_KEY=your_key_here
```

Free keys available at:
- **FRED**: https://fred.stlouisfed.org/docs/api/api_key.html
- **NewsAPI**: https://newsapi.org/register

## Known Limitations

| Limitation | Mitigation |
|------------|------------|
| Uses synthetic mock data by default | Add API keys for real data |
| Prophet may not install easily on Windows | System works without it |
| ARIMA struggles with non-linear regimes | Confidence intervals reflect uncertainty |
| XGBoost recursive forecast accumulates error | CI widens with sqrt(horizon) |
| Models cannot predict black swan events | Prominent disclaimer on dashboard |

## License

MIT — For educational and research purposes.
