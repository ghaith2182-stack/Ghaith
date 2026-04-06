"""Prophet forecasting model (optional — gracefully skipped if not installed)."""
import numpy as np
import warnings

PROPHET_AVAILABLE = False
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    pass


class ProphetForecaster:
    """Facebook Prophet model for time-series forecasting."""

    def __init__(self):
        if not PROPHET_AVAILABLE:
            raise ImportError(
                "Prophet is not installed. Install with: pip install prophet"
            )
        self.model_95 = None
        self.model_80 = None

    def fit(self, series):
        """Fit Prophet on a pandas Series (index=dates, values=prices)."""
        df = series.reset_index()
        df.columns = ["ds", "y"]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # 95% interval model
            self.model_95 = Prophet(
                daily_seasonality=False,
                weekly_seasonality=True,
                yearly_seasonality=True,
                interval_width=0.95,
                changepoint_prior_scale=0.05,
            )
            self.model_95.fit(df)

            # 80% interval model
            self.model_80 = Prophet(
                daily_seasonality=False,
                weekly_seasonality=True,
                yearly_seasonality=True,
                interval_width=0.80,
                changepoint_prior_scale=0.05,
            )
            self.model_80.fit(df)

        return self

    def predict(self, steps=7):
        """Generate forecast with 80% and 95% confidence intervals."""
        future_95 = self.model_95.make_future_dataframe(periods=steps)
        fc_95 = self.model_95.predict(future_95).tail(steps)

        future_80 = self.model_80.make_future_dataframe(periods=steps)
        fc_80 = self.model_80.predict(future_80).tail(steps)

        return {
            "forecast": fc_95["yhat"].tolist(),
            "ci_80_lower": fc_80["yhat_lower"].tolist(),
            "ci_80_upper": fc_80["yhat_upper"].tolist(),
            "ci_95_lower": fc_95["yhat_lower"].tolist(),
            "ci_95_upper": fc_95["yhat_upper"].tolist(),
        }

    def predict_test(self, test_dates):
        """In-sample predictions for the test period (evaluation)."""
        future = self.model_95.make_future_dataframe(periods=0)
        # Add test dates
        import pandas as pd
        all_dates = pd.DataFrame({"ds": test_dates})
        fc = self.model_95.predict(all_dates)
        return fc["yhat"].values

    def get_info(self):
        return {"type": "Prophet", "available": PROPHET_AVAILABLE}
