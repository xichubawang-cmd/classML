from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from typing import Sequence

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from log import log

try:
    import lightgbm as lgb
except Exception as exc:  # pragma: no cover
    lgb = None
    _LIGHTGBM_IMPORT_ERROR = exc
else:
    _LIGHTGBM_IMPORT_ERROR = None


@dataclass
class RidgeRegressor:
    alpha: float = 0.5

    def __post_init__(self) -> None:
        self.model = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=self.alpha, fit_intercept=True, tol=1e-8, random_state=None)),
            ]
        )
        self.feature_names: list[str] = []

    def fit(self, x: np.ndarray, y: np.ndarray, feature_names: Sequence[str] | None = None) -> None:
        self.model.fit(x, y)
        self.feature_names = list(feature_names or [])
        log.inf("Done fitting Ridge")

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)


@dataclass
class LightGBMRegressor:
    params: dict

    def __post_init__(self) -> None:
        if lgb is None:
            raise ImportError(f"lightgbm is required but failed to import: {_LIGHTGBM_IMPORT_ERROR}")
        self.model = lgb.LGBMRegressor(**self.params)
        self.feature_names: list[str] = []

    def fit(self, x: np.ndarray, y: np.ndarray, feature_names: Sequence[str] | None = None) -> None:
        self.feature_names = list(feature_names or [])
        try:
            self.model.fit(x, y)
        except Exception as exc:
            if self.params.get("device_type") != "gpu":
                raise
            fallback_params = deepcopy(self.params)
            fallback_params.pop("device_type", None)
            fallback_params.pop("gpu_use_dp", None)
            fallback_params.pop("max_bin", None)
            fallback_params["verbosity"] = -1
            log.yellow(f"LightGBM GPU fit failed, fallback to CPU: {exc}")
            self.model = lgb.LGBMRegressor(**fallback_params)
            self.model.fit(x, y)
        log.inf("Done fitting LightGBM")

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict(x)

    def feature_importance(self) -> list[tuple[str, float]]:
        if not self.feature_names:
            return []
        importances = getattr(self.model, "feature_importances_", None)
        if importances is None:
            return []
        pairs = list(zip(self.feature_names, importances.astype(float).tolist()))
        return sorted(pairs, key=lambda item: item[1], reverse=True)


def blend_predictions(pred_lgbm: np.ndarray, pred_ridge: np.ndarray, weight_lgbm: float = 0.8, weight_ridge: float = 0.2) -> np.ndarray:
    return weight_lgbm * pred_lgbm + weight_ridge * pred_ridge
