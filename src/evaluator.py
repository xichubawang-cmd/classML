from __future__ import annotations

import numpy as np
import pandas as pd


def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    y_true_arr = y_true_arr[mask]
    y_pred_arr = y_pred_arr[mask]
    if y_true_arr.size == 0:
        return {"pearson": float("nan"), "r2": float("nan"), "mse": float("nan")}
    pearson = float(pd.Series(y_true_arr).corr(pd.Series(y_pred_arr)))
    mse = float(np.mean((y_true_arr - y_pred_arr) ** 2))
    denom = float(np.var(y_true_arr))
    r2 = float(1.0 - np.sum((y_true_arr - y_pred_arr) ** 2) / (denom * y_true_arr.size + 1e-12))
    return {"pearson": pearson, "r2": r2, "mse": mse}
