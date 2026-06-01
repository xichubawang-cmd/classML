"""
预测缓存系统：每个模型训一次，预测结果存盘，融合脚本直接加载。
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import numpy as np
from log import log


class PredictCache:
    """管理模型预测结果的缓存"""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def path(self, model_name: str) -> Path:
        return self.cache_dir / f"{model_name}.pkl"

    def exists(self, model_name: str) -> bool:
        return self.path(model_name).exists()

    def save(self, model_name: str, train_pred=None, valid_pred=None, test_pred=None,
             y_train=None, y_valid=None, y_test=None, meta: dict | None = None):
        """保存预测结果"""
        data = {
            "train_pred": train_pred,
            "valid_pred": valid_pred,
            "test_pred":  test_pred,
            "y_train": y_train,
            "y_valid": y_valid,
            "y_test":  y_test,
            "meta": json.dumps(meta or {}),
        }
        pd.to_pickle(data, self.path(model_name))
        log.green(f"缓存已保存: {model_name}")

    def load(self, model_name: str) -> dict:
        """加载预测结果"""
        return pd.read_pickle(self.path(model_name))

    def list_models(self) -> list[str]:
        """列出已缓存的模型"""
        return sorted([p.stem for p in self.cache_dir.glob("*.pkl")])
