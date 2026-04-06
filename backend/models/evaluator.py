"""Model evaluation and comparison utilities."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calc_metrics(actual, predicted):
    """Calculate MAE, RMSE, and MAPE."""
    actual = np.array(actual)
    predicted = np.array(predicted)
    mask = actual != 0
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100
    return {
        "mae": round(float(mae), 2),
        "rmse": round(float(rmse), 2),
        "mape": round(float(mape), 4),
    }


def compare_models(results_dict):
    """
    Compare multiple models.
    results_dict: {model_name: {"actual": [...], "predicted": [...]}}
    Returns: {model_name: {"mae": .., "rmse": .., "mape": ..}}
    """
    comparison = {}
    for name, data in results_dict.items():
        comparison[name] = calc_metrics(data["actual"], data["predicted"])
    return comparison


def rank_models(comparison):
    """Rank models by MAPE (lower is better)."""
    ranked = sorted(comparison.items(), key=lambda x: x[1]["mape"])
    return [(name, metrics, i + 1) for i, (name, metrics) in enumerate(ranked)]
