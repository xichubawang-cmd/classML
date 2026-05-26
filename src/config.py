from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence


@dataclass
class PipelineConfig:
    mode: str = "quick"
    data_dir: Path = field(default_factory=Path)
    train_start: int = 20230601
    train_end: int = 20231115
    valid_start: int = 20231116
    valid_end: int = 20231130
    test_start: int = 20231201
    test_end: int = 20231231
    quick_train_start: int = 20230601
    quick_train_end: int = 20230605
    quick_valid_start: int = 20230606
    quick_valid_end: int = 20230607
    quick_test_start: int = 20230608
    quick_test_end: int = 20230609
    rolling_windows: Sequence[int] = (6, 12, 24)
    ewm_spans: Sequence[int] = (12, 24)
    cross_section_cols: Sequence[str] = (
        "ret_12",
        "ret_24",
        "imbalance_5",
        "spread",
        "turnover_imbalance_5",
        "depth_5",
        "trade_qty_imb",
        "trade_turnover_imb",
        "add_qty_imb",
        "upward_order_pressure",
    )
    ridge_alpha: float = 0.5
    lgbm_params: dict = field(default_factory=dict)
    ensemble_weight_lgbm: float = 0.8
    ensemble_weight_ridge: float = 0.2
    experiment_path: Path = field(default_factory=Path)
    docs_path: Path = field(default_factory=Path)
    feature_cache_dir: Path = field(default_factory=Path)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_config(mode: str | None = None) -> PipelineConfig:
    repo_root = _default_repo_root()
    default_data_dir = repo_root.parent / "data"
    mode_value = (mode or os.getenv("MEOW_MODE", "quick")).strip().lower()
    if mode_value not in {"quick", "full"}:
        mode_value = "quick"

    cfg = PipelineConfig(
        mode=mode_value,
        data_dir=Path(os.getenv("MEOW_DATA_DIR", str(default_data_dir))).resolve(),
        experiment_path=repo_root / "experiments" / "exp001_core_feature_pipeline.md",
        docs_path=repo_root / "docs",
        feature_cache_dir=repo_root / "cache",
    )

    if mode_value == "full":
        cfg.rolling_windows = (3, 6, 12, 24, 60)
        cfg.ewm_spans = (6, 12, 24)
    else:
        cfg.rolling_windows = (6, 12, 24)
        cfg.ewm_spans = (12, 24)

    cfg.lgbm_params = {
        "objective": "regression",
        "n_estimators": 350,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": -1,
        "min_child_samples": 120,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "random_state": 42,
        "n_jobs": -1,
    }
    return cfg
