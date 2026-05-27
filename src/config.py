from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


def _default_stage2_raw_passthrough_cols() -> tuple[str, ...]:
    size_level_cols = tuple(
        f"{prefix}{level}"
        for prefix in ("bsize", "asize")
        for level in range(5, 20)
    )
    return (
        "midpx",
        "bid0",
        "ask0",
        "bid4",
        "ask4",
        "bid9",
        "ask9",
        "bid19",
        "ask19",
        "bsize0_4",
        "asize0_4",
        "bsize5_9",
        "asize5_9",
        "bsize10_19",
        "asize10_19",
        "tradeBuyQty",
        "tradeBuyTurnover",
        "tradeSellQty",
        "tradeSellTurnover",
        "tradeBuyHigh",
        "tradeBuyLow",
        "tradeSellHigh",
        "tradeSellLow",
        "addBuyTurnover",
        "addSellTurnover",
        "cxlBuyTurnover",
        "cxlSellTurnover",
        *size_level_cols,
    )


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
    lite_train_start: int = 20230601
    lite_train_end: int = 20230630
    lite_valid_start: int = 20230703
    lite_valid_end: int = 20230714
    lite_test_start: int = 20230717
    lite_test_end: int = 20230731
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
    quick_lgbm_params: dict = field(default_factory=dict)
    lite_lgbm_params: dict = field(default_factory=dict)
    full_lgbm_params: dict = field(default_factory=dict)
    ensemble_weight_lgbm: float = 0.8
    ensemble_weight_ridge: float = 0.2
    experiment_path: Path = field(default_factory=Path)
    docs_path: Path = field(default_factory=Path)
    feature_cache_dir: Path = field(default_factory=Path)
    stage2_raw_passthrough_cols: Sequence[str] = field(default_factory=_default_stage2_raw_passthrough_cols)

    def selected_lgbm_params(self) -> dict:
        if self.mode == "full":
            return dict(self.full_lgbm_params)
        if self.mode in {"lite", "full-lite"}:
            return dict(self.lite_lgbm_params)
        return dict(self.quick_lgbm_params)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_config(mode: str | None = None) -> PipelineConfig:
    repo_root = _default_repo_root()
    default_data_dir = repo_root.parent / "data"
    mode_value = (mode or os.getenv("MEOW_MODE", "quick")).strip().lower()
    if mode_value not in {"quick", "lite", "full-lite", "full"}:
        mode_value = "quick"

    cfg = PipelineConfig(
        mode=mode_value,
        data_dir=Path(os.getenv("MEOW_DATA_DIR", str(default_data_dir))).resolve(),
        experiment_path=repo_root / "experiments" / "exp001_core_feature_pipeline.md",
        docs_path=repo_root / "docs",
        feature_cache_dir=repo_root / "cache",
    )

    if mode_value == "full":
        cfg.rolling_windows = (6, 12, 24)
        cfg.ewm_spans = (6, 12, 24)
    elif mode_value in {"lite", "full-lite"}:
        cfg.rolling_windows = (6, 12, 24)
        cfg.ewm_spans = (12, 24)
    else:
        cfg.rolling_windows = (6, 12, 24)
        cfg.ewm_spans = (12, 24)

    cfg.quick_lgbm_params = {
        "objective": "regression",
        "n_estimators": 250,
        "learning_rate": 0.08,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 80,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.05,
        "reg_lambda": 0.05,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
        "device_type": "cpu",
    }
    cfg.lite_lgbm_params = {
        "objective": "regression",
        "n_estimators": 500,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": -1,
        "min_child_samples": 120,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 0.2,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
        "device_type": "cpu",
    }
    cfg.full_lgbm_params = {
        "objective": "regression",
        "n_estimators": 1000,
        "learning_rate": 0.03,
        "num_leaves": 63,
        "max_depth": -1,
        "min_child_samples": 150,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.2,
        "reg_lambda": 0.3,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
        "device_type": "cpu",
    }
    return cfg
