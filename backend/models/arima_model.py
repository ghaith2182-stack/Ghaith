"""ARIMA / Auto-ARIMA forecasting model."""
import numpy as np
import warnings

warnings.filterwarnings("ignore")


class ARIMAForecaster:
    """Auto-ARIMA model using pmdarima."""

    def __init__(self):
        self.model = None
        self.order = None
        self.residual_std = None

    def fit(self, series):
        """Fit auto-ARIMA on a pandas Series of prices."""
        import pmdarima as pm

        self.model = pm.auto_arima(
            series.values,
            start_p=1, start_q=1,
            max_p=5, max_q=5,
            d=None,  # auto-detect differencing
            seasonal=False,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
            trace=False,
            n_fits=30,
        )
        self.order = self.model.order
        residuals = self.model.resid()
        self.residual_std = np.std(residuals)
        return self

    def predict(self, steps=7):
        """Generate forecast with 80% and 95% confidence intervals."""
        fc_80, ci_80 = self.model.predict(
            n_periods=steps, return_conf_int=True, alpha=0.20
        )
        fc_95, ci_95 = self.model.predict(
            n_periods=steps, return_conf_int=True, alpha=0.05
        )
        return {
            "forecast": fc_95.tolist(),
            "ci_80_lower": ci_80[:, 0].tolist(),
            "ci_80_upper": ci_80[:, 1].tolist(),
            "ci_95_lower": ci_95[:, 0].tolist(),
            "ci_95_upper": ci_95[:, 1].tolist(),
        }

    def predict_test(self, test_series):
        """One-step-ahead predictions on a test set (for evaluation)."""
        import pmdarima as pm

        preds = []
        history = list(self.model.arima_res_.data.endog)
        order = self.order
        for val in test_series.values:
            model = pm.ARIMA(order=order)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(history)
            pred = model.predict(n_periods=1)[0]
            preds.append(pred)
            history.append(val)
        return np.array(preds)

    def get_info(self):
        return {"order": self.order, "aic": round(self.model.aic(), 2)}
