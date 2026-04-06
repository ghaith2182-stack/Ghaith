"""XGBoost forecasting model with quantile regression for confidence intervals."""
import numpy as np
import xgboost as xgb


class XGBoostForecaster:
    """
    XGBoost model that predicts next-day price.
    Uses quantile regression for 80% and 95% confidence intervals.
    Multi-step forecasts use recursive prediction with growing uncertainty.
    """

    def __init__(self, params=None):
        default = dict(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
        )
        self.params = {**default, **(params or {})}
        self.model_mean = None
        self.model_q025 = None
        self.model_q10 = None
        self.model_q90 = None
        self.model_q975 = None
        self.feature_names = None
        self.residual_std = None

    def fit(self, X_train, y_train):
        """Train mean model + 4 quantile models for confidence intervals."""
        self.feature_names = list(X_train.columns)

        # Mean model
        self.model_mean = xgb.XGBRegressor(**self.params)
        self.model_mean.fit(X_train, y_train, verbose=False)

        # Compute residual std for recursive forecast CI
        train_pred = self.model_mean.predict(X_train)
        self.residual_std = np.std(y_train.values - train_pred)

        # Quantile models
        for name, alpha in [("q025", 0.025), ("q10", 0.10), ("q90", 0.90), ("q975", 0.975)]:
            qparams = {**self.params}
            qparams["objective"] = "reg:quantileerror"
            qparams["quantile_alpha"] = alpha
            model = xgb.XGBRegressor(**qparams)
            model.fit(X_train, y_train, verbose=False)
            setattr(self, f"model_{name}", model)

        return self

    def predict_single(self, X):
        """Predict for given features (one or more rows)."""
        return {
            "forecast": self.model_mean.predict(X).tolist(),
            "ci_80_lower": self.model_q10.predict(X).tolist(),
            "ci_80_upper": self.model_q90.predict(X).tolist(),
            "ci_95_lower": self.model_q025.predict(X).tolist(),
            "ci_95_upper": self.model_q975.predict(X).tolist(),
        }

    def predict_multistep(self, last_features, last_price, steps=7):
        """
        Recursive multi-step forecast.
        Uses mean prediction + growing CI based on residual std × sqrt(horizon).
        """
        forecasts = []
        ci_80_lo, ci_80_hi = [], []
        ci_95_lo, ci_95_hi = [], []

        current_features = last_features.copy()
        current_price = last_price

        for step in range(1, steps + 1):
            pred = self.model_mean.predict(current_features.values.reshape(1, -1))[0]

            # Growing confidence interval
            spread_80 = 1.28 * self.residual_std * np.sqrt(step)
            spread_95 = 1.96 * self.residual_std * np.sqrt(step)

            forecasts.append(float(pred))
            ci_80_lo.append(float(pred - spread_80))
            ci_80_hi.append(float(pred + spread_80))
            ci_95_lo.append(float(pred - spread_95))
            ci_95_hi.append(float(pred + spread_95))

            # Update features for next step (shift lags)
            current_price = pred
            for col in current_features.index:
                if "_lag_1" in col:
                    current_features[col] = current_price
                elif "_lag_" in col:
                    lag_n = int(col.split("_lag_")[-1])
                    prev_lag = col.replace(f"_lag_{lag_n}", f"_lag_{lag_n - 1}")
                    if prev_lag in current_features.index:
                        current_features[col] = current_features[prev_lag]

        return {
            "forecast": forecasts,
            "ci_80_lower": ci_80_lo, "ci_80_upper": ci_80_hi,
            "ci_95_lower": ci_95_lo, "ci_95_upper": ci_95_hi,
        }

    def predict_test(self, X_test):
        """Predictions on test set for evaluation."""
        return self.model_mean.predict(X_test)

    def get_feature_importance(self, top_n=15):
        """Return top N feature importances."""
        imp = self.model_mean.feature_importances_
        pairs = sorted(zip(self.feature_names, imp), key=lambda x: -x[1])
        return {name: round(float(val), 4) for name, val in pairs[:top_n]}

    def get_info(self):
        return {"params": self.params, "n_features": len(self.feature_names)}
