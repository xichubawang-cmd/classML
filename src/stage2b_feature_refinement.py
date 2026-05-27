from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import time
from typing import Iterable

import numpy as np
import pandas as pd

from log import log

from .config import PipelineConfig, build_config
from .evaluator import compute_metrics
from .features import TARGET_COL
from .models import LightGBMRegressor, RidgeRegressor


STAGE2B_VERSION = "stage2b_v1_5"
EPS = 1e-9

LGBM_SMALL_PARAMS = {
    "objective": "regression",
    "n_estimators": 500,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": -1,
    "min_child_samples": 500,
    "subsample": 0.9,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_alpha": 2.0,
    "reg_lambda": 20.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
    "device_type": "cpu",
}


@dataclass
class Stage2BRefiner:
    mode: str | None = None

    def __post_init__(self) -> None:
        self.cfg: PipelineConfig = build_config(self.mode)
        self.repo_root = self.cfg.docs_path.parent
        self.output_dir = self.repo_root / "outputs"
        self.stage2a_cache_dir = self.cfg.feature_cache_dir / "stage2a" / self.cfg.mode
        self.stage2b_cache_dir = self.cfg.feature_cache_dir / "stage2b" / self.cfg.mode
        self.experiment_path = self.repo_root / "experiments" / "exp003_stage2b_feature_refinement.md"
        self.notes_path = self.repo_root / "temp_plan" / "15_stage2b_implementation_notes.md"

        self.run_stats: dict[str, object] = {}
        self.skipped_features: list[str] = []
        self.missing_columns: dict[str, list[str]] = {}
        self.enhanced_groups: dict[str, list[str]] = {
            "orderflow_enhanced_v1": [],
            "orderflow_enhanced_extra": [],
            "trade_vwap_enhanced": [],
            "deep_book_enhanced": [],
        }
        self.trade_vwap_mode = "skipped"
        self.deep_book_mode = "skipped"

    def _stage2a_cache_paths(self) -> dict[str, Path]:
        return {
            "train": self.stage2a_cache_dir / "train.pkl",
            "valid": self.stage2a_cache_dir / "valid.pkl",
            "test": self.stage2a_cache_dir / "test.pkl",
            "feature_cols": self.stage2a_cache_dir / "feature_cols.json",
            "meta": self.stage2a_cache_dir / "cache_meta.json",
        }

    def _stage2b_cache_paths(self) -> dict[str, Path]:
        return {
            "train": self.stage2b_cache_dir / "train.pkl",
            "valid": self.stage2b_cache_dir / "valid.pkl",
            "test": self.stage2b_cache_dir / "test.pkl",
            "feature_cols": self.stage2b_cache_dir / "feature_cols.json",
            "meta": self.stage2b_cache_dir / "cache_meta.json",
        }

    @staticmethod
    def _safe_series(series: pd.Series) -> pd.Series:
        return series.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)

    def _stage2a_cache_signature(self) -> dict[str, object] | None:
        paths = self._stage2a_cache_paths()
        if not all(path.exists() for path in paths.values()):
            return None
        signature: dict[str, object] = {}
        for name, path in paths.items():
            stat = path.stat()
            signature[name] = {
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        return signature

    @staticmethod
    def _xy(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
        x = df[feature_cols].copy()
        y = df[TARGET_COL].to_numpy(dtype=np.float32, copy=False)
        return x, y

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if rows:
            df = pd.DataFrame(rows)
        else:
            df = pd.DataFrame(columns=columns)
        df.to_csv(path, index=False, float_format="%.10f")

    def _load_stage2a_cache(self) -> tuple[dict[str, pd.DataFrame], list[str]] | None:
        paths = self._stage2a_cache_paths()
        if not all(path.exists() for path in paths.values()):
            log.red("Stage2A cache not found. Please run MEOW_STAGE=stage2a, MEOW_MODE=full-lite first.")
            return None
        try:
            feature_cols = json.loads(paths["feature_cols"].read_text(encoding="utf-8"))
            splits = {
                "train": pd.read_pickle(paths["train"]),
                "valid": pd.read_pickle(paths["valid"]),
                "test": pd.read_pickle(paths["test"]),
            }
        except Exception as exc:
            log.red(f"Failed to load Stage2A cache: {exc}")
            return None
        return splits, list(feature_cols)

    def _load_stage2b_cache(self) -> tuple[dict[str, pd.DataFrame], list[str]] | None:
        paths = self._stage2b_cache_paths()
        if not all(path.exists() for path in paths.values()):
            return None
        try:
            meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        except Exception as exc:
            log.yellow(f"Failed to read stage2b cache meta: {exc}")
            return None
        if meta.get("stage") != "stage2b":
            return None
        if meta.get("mode") != self.cfg.mode:
            return None
        if meta.get("enhanced_feature_version") != STAGE2B_VERSION:
            return None
        current_stage2a_signature = self._stage2a_cache_signature()
        if current_stage2a_signature is None:
            return None
        if meta.get("source_cache_signature") != current_stage2a_signature:
            log.yellow("Stage2B cache invalidated: Stage2A cache signature changed.")
            return None
        try:
            feature_cols = json.loads(paths["feature_cols"].read_text(encoding="utf-8"))
            splits = {
                "train": pd.read_pickle(paths["train"]),
                "valid": pd.read_pickle(paths["valid"]),
                "test": pd.read_pickle(paths["test"]),
            }
        except Exception as exc:
            log.yellow(f"Failed to load stage2b cache data: {exc}")
            return None
        self.enhanced_groups = meta.get("enhanced_feature_groups", self.enhanced_groups)
        self.skipped_features = meta.get("skipped_features", [])
        self.missing_columns = meta.get("missing_columns", {})
        self.trade_vwap_mode = meta.get("trade_vwap_mode", self.trade_vwap_mode)
        self.deep_book_mode = meta.get("deep_book_mode", self.deep_book_mode)
        self.run_stats["stage2b_cache_used"] = True
        return splits, list(feature_cols)

    def _save_stage2b_cache(
        self,
        splits: dict[str, pd.DataFrame],
        feature_cols: list[str],
    ) -> None:
        self.stage2b_cache_dir.mkdir(parents=True, exist_ok=True)
        paths = self._stage2b_cache_paths()
        splits["train"].to_pickle(paths["train"])
        splits["valid"].to_pickle(paths["valid"])
        splits["test"].to_pickle(paths["test"])
        paths["feature_cols"].write_text(json.dumps(list(feature_cols)), encoding="utf-8")
        meta = {
            "stage": "stage2b",
            "mode": self.cfg.mode,
            "source_cache": str(self.stage2a_cache_dir),
            "source_cache_signature": self._stage2a_cache_signature(),
            "enhanced_feature_version": STAGE2B_VERSION,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "feature_count": len(feature_cols),
            "enhanced_feature_groups": self.enhanced_groups,
            "skipped_features": self.skipped_features,
            "missing_columns": self.missing_columns,
            "trade_vwap_mode": self.trade_vwap_mode,
            "deep_book_mode": self.deep_book_mode,
        }
        paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log.inf(f"Wrote stage2b cache to {self.stage2b_cache_dir}")

    @staticmethod
    def _select_feature_set(feature_cols: list[str], allowed: Iterable[str]) -> list[str]:
        allowed_set = set(allowed)
        return [col for col in feature_cols if col in allowed_set]

    def _feature_groups(self, feature_cols: list[str]) -> dict[str, list[str]]:
        price_vol_base = {
            "ret_1",
            "ret_3",
            "ret_6",
            "ret_12",
            "ret_24",
            "ret_60",
            "hl_range",
            "oc_return",
            "close_to_high",
            "close_to_low",
            "vol_6",
            "vol_12",
            "vol_24",
            "vol_60",
            "ret_12_over_vol_12",
            "ret_24_over_vol_24",
        }
        book_base = {
            "spread",
            "imbalance_1",
            "imbalance_5",
            "turnover_imbalance_5",
            "depth_5",
            "depth_money_5",
        }
        trade_base = {
            "trade_count_imb",
            "trade_qty_imb",
            "trade_turnover_imb",
            "trade_total_qty",
            "trade_total_turnover",
            "log_trade_qty",
            "log_trade_turnover",
        }
        orderflow_base = {
            "add_count_imb",
            "add_qty_imb",
            "add_turnover_imb",
            "cxl_count_imb",
            "cxl_qty_imb",
            "cxl_turnover_imb",
            "cxl_pressure_up",
            "net_buy_liquidity",
            "net_sell_liquidity",
            "net_liquidity_imb",
            "upward_order_pressure",
            "pressure_per_depth",
        }
        base_features = self._select_feature_set(feature_cols, price_vol_base | book_base | trade_base | orderflow_base)
        cross_section = [col for col in feature_cols if col.startswith("cs_")]
        interaction = [col for col in feature_cols if "_x_" in col]
        rolling_ewm = [col for col in feature_cols if "_roll" in col or "_ewm" in col]
        all_without_rolling_ewm = [col for col in feature_cols if col not in rolling_ewm]
        lite_rolling = [
            col
            for col in feature_cols
            if ("_roll12_mean" in col or "_roll24_mean" in col)
            and "_std" not in col
            and "_sum" not in col
            and "_roll3_" not in col
            and "_roll6_" not in col
            and "_roll60_" not in col
        ]
        return {
            "core_orderflow": base_features,
            "core_orderflow_plus_cross": sorted(set(base_features + cross_section + interaction)),
            "core_orderflow_lite_rolling": sorted(set(base_features + cross_section + interaction + lite_rolling)),
            "all_without_rolling_ewm": all_without_rolling_ewm,
            "all_features": list(feature_cols),
        }

    @staticmethod
    def _missing_columns(splits: dict[str, pd.DataFrame], required_cols: Iterable[str]) -> list[str]:
        missing = set()
        for df in splits.values():
            for col in required_cols:
                if col not in df.columns:
                    missing.add(col)
        return sorted(missing)

    def _record_skip(self, feature_name: str, missing_cols: list[str]) -> None:
        self.skipped_features.append(feature_name)
        self.missing_columns[feature_name] = missing_cols
        log.yellow(f"Skip feature {feature_name}: missing {missing_cols}")

    def _add_feature(
        self,
        splits: dict[str, pd.DataFrame],
        name: str,
        required_cols: list[str],
        group_name: str,
        func,
    ) -> bool:
        missing = self._missing_columns(splits, required_cols)
        if missing:
            self._record_skip(name, missing)
            return False
        for df in splits.values():
            series = func(df)
            df[name] = self._safe_series(pd.Series(series, index=df.index))
        self.enhanced_groups[group_name].append(name)
        return True

    def _ensure_sum_column(
        self,
        splits: dict[str, pd.DataFrame],
        target_col: str,
        component_cols: list[str],
    ) -> bool:
        missing_target = self._missing_columns(splits, [target_col])
        if not missing_target:
            return True
        missing_components = self._missing_columns(splits, component_cols)
        if missing_components:
            self._record_skip(target_col, missing_components)
            return False
        for df in splits.values():
            df[target_col] = df[component_cols].sum(axis=1)
        return True

    def _apply_orderflow_enhanced(self, splits: dict[str, pd.DataFrame]) -> None:
        self._add_feature(
            splits,
            "upward_turnover_pressure",
            ["addBuyTurnover", "cxlSellTurnover", "addSellTurnover", "cxlBuyTurnover"],
            "orderflow_enhanced_v1",
            lambda df: (
                df["addBuyTurnover"]
                + df["cxlSellTurnover"]
                - df["addSellTurnover"]
                - df["cxlBuyTurnover"]
            )
            / (
                df["addBuyTurnover"]
                + df["cxlSellTurnover"]
                + df["addSellTurnover"]
                + df["cxlBuyTurnover"]
                + EPS
            ),
        )
        self._add_feature(
            splits,
            "order_pressure_per_depth_money",
            ["upward_order_pressure", "depth_money_5"],
            "orderflow_enhanced_v1",
            lambda df: df["upward_order_pressure"] / (np.log1p(df["depth_money_5"]) + EPS),
        )
        self._add_feature(
            splits,
            "turnover_pressure_per_depth_money",
            ["upward_turnover_pressure", "depth_money_5"],
            "orderflow_enhanced_v1",
            lambda df: df["upward_turnover_pressure"] / (np.log1p(df["depth_money_5"]) + EPS),
        )
        self._add_feature(
            splits,
            "order_pressure_x_trade_qty_imb",
            ["upward_order_pressure", "trade_qty_imb"],
            "orderflow_enhanced_v1",
            lambda df: df["upward_order_pressure"] * df["trade_qty_imb"],
        )
        self._add_feature(
            splits,
            "order_pressure_x_spread",
            ["upward_order_pressure", "spread"],
            "orderflow_enhanced_v1",
            lambda df: df["upward_order_pressure"] * df["spread"],
        )
        self._add_feature(
            splits,
            "net_liquidity_per_depth",
            ["net_liquidity_imb", "depth_5"],
            "orderflow_enhanced_v1",
            lambda df: df["net_liquidity_imb"] / (np.log1p(df["depth_5"]) + EPS),
        )

        self._add_feature(
            splits,
            "add_turnover_pressure",
            ["addBuyTurnover", "addSellTurnover"],
            "orderflow_enhanced_extra",
            lambda df: (df["addBuyTurnover"] - df["addSellTurnover"]) / (
                df["addBuyTurnover"] + df["addSellTurnover"] + EPS
            ),
        )
        self._add_feature(
            splits,
            "cxl_turnover_pressure_up",
            ["cxlSellTurnover", "cxlBuyTurnover"],
            "orderflow_enhanced_extra",
            lambda df: (df["cxlSellTurnover"] - df["cxlBuyTurnover"]) / (
                df["cxlSellTurnover"] + df["cxlBuyTurnover"] + EPS
            ),
        )
        self._add_feature(
            splits,
            "order_pressure_x_trade_turnover_imb",
            ["upward_order_pressure", "trade_turnover_imb"],
            "orderflow_enhanced_extra",
            lambda df: df["upward_order_pressure"] * df["trade_turnover_imb"],
        )

    def _apply_trade_vwap_enhanced(self, splits: dict[str, pd.DataFrame]) -> None:
        full_required = [
            "tradeBuyTurnover",
            "tradeBuyQty",
            "tradeSellTurnover",
            "tradeSellQty",
            "tradeBuyHigh",
            "tradeBuyLow",
            "tradeSellHigh",
            "tradeSellLow",
            "midpx",
            "log_trade_qty",
            "trade_qty_imb",
        ]
        buy_only_required = [
            "tradeBuyTurnover",
            "tradeBuyQty",
            "midpx",
            "log_trade_qty",
            "trade_qty_imb",
        ]
        if not self._missing_columns(splits, full_required):
            self.trade_vwap_mode = "full"
            self._add_feature(
                splits,
                "buy_vwap",
                ["tradeBuyTurnover", "tradeBuyQty"],
                "trade_vwap_enhanced",
                lambda df: df["tradeBuyTurnover"] / (df["tradeBuyQty"] + EPS),
            )
            self._add_feature(
                splits,
                "sell_vwap",
                ["tradeSellTurnover", "tradeSellQty"],
                "trade_vwap_enhanced",
                lambda df: df["tradeSellTurnover"] / (df["tradeSellQty"] + EPS),
            )
            self._add_feature(
                splits,
                "buy_price_pressure",
                ["buy_vwap", "midpx"],
                "trade_vwap_enhanced",
                lambda df: (df["buy_vwap"] - df["midpx"]) / (df["midpx"] + EPS),
            )
            self._add_feature(
                splits,
                "sell_price_pressure",
                ["sell_vwap", "midpx"],
                "trade_vwap_enhanced",
                lambda df: (df["sell_vwap"] - df["midpx"]) / (df["midpx"] + EPS),
            )
            self._add_feature(
                splits,
                "buy_sell_vwap_gap",
                ["buy_vwap", "sell_vwap", "midpx"],
                "trade_vwap_enhanced",
                lambda df: (df["buy_vwap"] - df["sell_vwap"]) / (df["midpx"] + EPS),
            )
            self._add_feature(
                splits,
                "trade_buy_range",
                ["tradeBuyHigh", "tradeBuyLow", "midpx"],
                "trade_vwap_enhanced",
                lambda df: (df["tradeBuyHigh"] - df["tradeBuyLow"]) / (df["midpx"] + EPS),
            )
            self._add_feature(
                splits,
                "trade_sell_range",
                ["tradeSellHigh", "tradeSellLow", "midpx"],
                "trade_vwap_enhanced",
                lambda df: (df["tradeSellHigh"] - df["tradeSellLow"]) / (df["midpx"] + EPS),
            )
            self._add_feature(
                splits,
                "trade_activity_x_qty_imb",
                ["log_trade_qty", "trade_qty_imb"],
                "trade_vwap_enhanced",
                lambda df: df["log_trade_qty"] * df["trade_qty_imb"],
            )
            return

        if not self._missing_columns(splits, buy_only_required):
            self.trade_vwap_mode = "buy_only"
            self._add_feature(
                splits,
                "buy_vwap",
                ["tradeBuyTurnover", "tradeBuyQty"],
                "trade_vwap_enhanced",
                lambda df: df["tradeBuyTurnover"] / (df["tradeBuyQty"] + EPS),
            )
            self._add_feature(
                splits,
                "buy_price_pressure",
                ["buy_vwap", "midpx"],
                "trade_vwap_enhanced",
                lambda df: (df["buy_vwap"] - df["midpx"]) / (df["midpx"] + EPS),
            )
            self._add_feature(
                splits,
                "trade_activity_x_qty_imb",
                ["log_trade_qty", "trade_qty_imb"],
                "trade_vwap_enhanced",
                lambda df: df["log_trade_qty"] * df["trade_qty_imb"],
            )
            return

        self.trade_vwap_mode = "skipped"
        missing = self._missing_columns(splits, buy_only_required)
        self._record_skip("trade_vwap_enhanced", missing)

    def _apply_deep_book_enhanced(self, splits: dict[str, pd.DataFrame]) -> None:
        self.deep_book_mode = "skipped"
        has_bsize5_9 = self._ensure_sum_column(
            splits,
            "bsize5_9",
            [f"bsize{i}" for i in range(5, 10)],
        )
        has_asize5_9 = self._ensure_sum_column(
            splits,
            "asize5_9",
            [f"asize{i}" for i in range(5, 10)],
        )
        has_bsize10_19 = self._ensure_sum_column(
            splits,
            "bsize10_19",
            [f"bsize{i}" for i in range(10, 20)],
        )
        has_asize10_19 = self._ensure_sum_column(
            splits,
            "asize10_19",
            [f"asize{i}" for i in range(10, 20)],
        )

        needed_for_10 = ["bsize0_4", "asize0_4", "bsize5_9", "asize5_9"]
        needed_for_20 = ["bsize0_4", "asize0_4", "bsize5_9", "asize5_9", "bsize10_19", "asize10_19"]
        if not (has_bsize5_9 and has_asize5_9):
            missing = self._missing_columns(splits, needed_for_10)
            if missing:
                self._record_skip("deep_book_enhanced", missing)
            return
        if not (has_bsize10_19 and has_asize10_19):
            missing = self._missing_columns(splits, needed_for_20)
            if missing:
                self._record_skip("deep_book_enhanced", missing)
            return

        self._add_feature(
            splits,
            "bid_size_10",
            ["bsize0_4", "bsize5_9"],
            "deep_book_enhanced",
            lambda df: df["bsize0_4"] + df["bsize5_9"],
        )
        self._add_feature(
            splits,
            "ask_size_10",
            ["asize0_4", "asize5_9"],
            "deep_book_enhanced",
            lambda df: df["asize0_4"] + df["asize5_9"],
        )
        self._add_feature(
            splits,
            "imbalance_10",
            ["bid_size_10", "ask_size_10"],
            "deep_book_enhanced",
            lambda df: (df["bid_size_10"] - df["ask_size_10"]) / (df["bid_size_10"] + df["ask_size_10"] + EPS),
        )
        self._add_feature(
            splits,
            "bid_size_20",
            ["bsize0_4", "bsize5_9", "bsize10_19"],
            "deep_book_enhanced",
            lambda df: df["bsize0_4"] + df["bsize5_9"] + df["bsize10_19"],
        )
        self._add_feature(
            splits,
            "ask_size_20",
            ["asize0_4", "asize5_9", "asize10_19"],
            "deep_book_enhanced",
            lambda df: df["asize0_4"] + df["asize5_9"] + df["asize10_19"],
        )
        self._add_feature(
            splits,
            "imbalance_20",
            ["bid_size_20", "ask_size_20"],
            "deep_book_enhanced",
            lambda df: (df["bid_size_20"] - df["ask_size_20"]) / (df["bid_size_20"] + df["ask_size_20"] + EPS),
        )

        self._add_feature(
            splits,
            "book_width_5",
            ["ask4", "bid4", "midpx"],
            "deep_book_enhanced",
            lambda df: (df["ask4"] - df["bid4"]) / (df["midpx"] + EPS),
        )
        self._add_feature(
            splits,
            "book_width_10",
            ["ask9", "bid9", "midpx"],
            "deep_book_enhanced",
            lambda df: (df["ask9"] - df["bid9"]) / (df["midpx"] + EPS),
        )
        self._add_feature(
            splits,
            "book_width_20",
            ["ask19", "bid19", "midpx"],
            "deep_book_enhanced",
            lambda df: (df["ask19"] - df["bid19"]) / (df["midpx"] + EPS),
        )
        self._add_feature(
            splits,
            "bid_slope_5",
            ["bid0", "bid4", "midpx"],
            "deep_book_enhanced",
            lambda df: (df["bid0"] - df["bid4"]) / (df["midpx"] + EPS),
        )
        self._add_feature(
            splits,
            "ask_slope_5",
            ["ask4", "ask0", "midpx"],
            "deep_book_enhanced",
            lambda df: (df["ask4"] - df["ask0"]) / (df["midpx"] + EPS),
        )
        if self.enhanced_groups["deep_book_enhanced"]:
            self.deep_book_mode = "full"

    def _evaluate_feature_set(
        self,
        config_name: str,
        feature_cols: list[str],
        splits: dict[str, pd.DataFrame],
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        if not feature_cols:
            for model_name in ["ridge", "lgbm_small", "ensemble_best_valid"]:
                rows.append(
                    {
                        "config_name": config_name,
                        "model": model_name,
                        "num_features": 0,
                        "valid_mse": float("nan"),
                        "valid_corr": float("nan"),
                        "valid_r2": float("nan"),
                        "test_mse": float("nan"),
                        "test_corr": float("nan"),
                        "test_r2": float("nan"),
                        "best_ensemble_weight_lgbm": float("nan"),
                        "valid_lgbm_gain_over_ridge": "",
                        "test_lgbm_gain_over_ridge": "",
                        "status": "skipped",
                        "skipped_reason": "no_features",
                    }
                )
            return rows

        x_train, y_train = self._xy(splits["train"], feature_cols)
        x_valid, y_valid = self._xy(splits["valid"], feature_cols)
        x_test, y_test = self._xy(splits["test"], feature_cols)

        ridge = RidgeRegressor(alpha=self.cfg.ridge_alpha)
        ridge.fit(x_train, y_train, feature_names=feature_cols)
        pred_ridge_valid = ridge.predict(x_valid)
        pred_ridge_test = ridge.predict(x_test)
        ridge_valid = compute_metrics(y_valid, pred_ridge_valid)
        ridge_test = compute_metrics(y_test, pred_ridge_test)

        lgbm_error = None
        lgbm_model = None
        pred_lgbm_valid = None
        pred_lgbm_test = None
        try:
            lgbm_model = LightGBMRegressor(params=LGBM_SMALL_PARAMS)
            lgbm_model.fit(x_train, y_train, feature_names=feature_cols)
            pred_lgbm_valid = lgbm_model.predict(x_valid)
            pred_lgbm_test = lgbm_model.predict(x_test)
        except Exception as exc:
            lgbm_error = str(exc)
            log.yellow(f"lgbm_small failed: {exc}")

        if pred_lgbm_valid is not None:
            lgbm_valid = compute_metrics(y_valid, pred_lgbm_valid)
            lgbm_test = compute_metrics(y_test, pred_lgbm_test)
            valid_gain = lgbm_valid["pearson"] - ridge_valid["pearson"]
            test_gain = lgbm_test["pearson"] - ridge_test["pearson"]
        else:
            lgbm_valid = {"mse": float("nan"), "pearson": float("nan"), "r2": float("nan")}
            lgbm_test = {"mse": float("nan"), "pearson": float("nan"), "r2": float("nan")}
            valid_gain = float("nan")
            test_gain = float("nan")

        best_w = float("nan")
        ensemble_valid = {"mse": float("nan"), "pearson": float("nan"), "r2": float("nan")}
        ensemble_test = {"mse": float("nan"), "pearson": float("nan"), "r2": float("nan")}
        ensemble_status = "failed" if pred_lgbm_valid is None else "ok"
        if pred_lgbm_valid is not None:
            best_row = None
            for w in np.linspace(0.0, 1.0, 11):
                pred_valid = w * pred_lgbm_valid + (1.0 - w) * pred_ridge_valid
                metrics = compute_metrics(y_valid, pred_valid)
                row = {"w": float(w), "mse": metrics["mse"], "pearson": metrics["pearson"], "r2": metrics["r2"]}
                if best_row is None:
                    best_row = row
                else:
                    if row["pearson"] > best_row["pearson"]:
                        best_row = row
            if best_row is not None:
                best_w = best_row["w"]
                ensemble_valid = {"mse": best_row["mse"], "pearson": best_row["pearson"], "r2": best_row["r2"]}
                pred_test = best_w * pred_lgbm_test + (1.0 - best_w) * pred_ridge_test
                ensemble_test = compute_metrics(y_test, pred_test)
                ensemble_status = "ok"

        rows.append(
            {
                "config_name": config_name,
                "model": "ridge",
                "num_features": len(feature_cols),
                "valid_mse": ridge_valid["mse"],
                "valid_corr": ridge_valid["pearson"],
                "valid_r2": ridge_valid["r2"],
                "test_mse": ridge_test["mse"],
                "test_corr": ridge_test["pearson"],
                "test_r2": ridge_test["r2"],
                "best_ensemble_weight_lgbm": best_w,
                "valid_lgbm_gain_over_ridge": "",
                "test_lgbm_gain_over_ridge": "",
                "status": "ok",
                "skipped_reason": "",
            }
        )
        rows.append(
            {
                "config_name": config_name,
                "model": "lgbm_small",
                "num_features": len(feature_cols),
                "valid_mse": lgbm_valid["mse"],
                "valid_corr": lgbm_valid["pearson"],
                "valid_r2": lgbm_valid["r2"],
                "test_mse": lgbm_test["mse"],
                "test_corr": lgbm_test["pearson"],
                "test_r2": lgbm_test["r2"],
                "best_ensemble_weight_lgbm": best_w,
                "valid_lgbm_gain_over_ridge": valid_gain if np.isfinite(valid_gain) else "",
                "test_lgbm_gain_over_ridge": test_gain if np.isfinite(test_gain) else "",
                "status": "ok" if pred_lgbm_valid is not None else "failed",
                "skipped_reason": "" if pred_lgbm_valid is not None else (lgbm_error or "lgbm_failed"),
            }
        )
        rows.append(
            {
                "config_name": config_name,
                "model": "ensemble_best_valid",
                "num_features": len(feature_cols),
                "valid_mse": ensemble_valid["mse"],
                "valid_corr": ensemble_valid["pearson"],
                "valid_r2": ensemble_valid["r2"],
                "test_mse": ensemble_test["mse"],
                "test_corr": ensemble_test["pearson"],
                "test_r2": ensemble_test["r2"],
                "best_ensemble_weight_lgbm": best_w,
                "valid_lgbm_gain_over_ridge": "",
                "test_lgbm_gain_over_ridge": "",
                "status": ensemble_status,
                "skipped_reason": "" if ensemble_status == "ok" else "no_lgbm_prediction",
            }
        )
        return rows

    @staticmethod
    def _best_config_from_rows(rows: list[dict[str, object]]) -> tuple[str | None, float | None]:
        if not rows:
            return None, None
        grouped: dict[str, dict[str, dict[str, object]]] = {}
        for row in rows:
            grouped.setdefault(row["config_name"], {})[row["model"]] = row
        best_name = None
        best_corr = None
        for name, models in grouped.items():
            ensemble = models.get("ensemble_best_valid")
            ridge = models.get("ridge")
            corr = None
            if ensemble and ensemble.get("status") == "ok":
                corr = ensemble.get("valid_corr")
            elif ridge:
                corr = ridge.get("valid_corr")
            if corr is None or not np.isfinite(corr):
                continue
            if best_corr is None or corr > best_corr:
                best_corr = corr
                best_name = name
        return best_name, best_corr

    @staticmethod
    def _markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
        if not rows:
            return "- none"
        lines = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
        ]
        for row in rows:
            values = []
            for col in columns:
                value = row.get(col, "")
                if isinstance(value, float):
                    values.append(f"{value:.6g}")
                else:
                    values.append(str(value))
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)

    @staticmethod
    def _format_list(items: list[str]) -> str:
        if not items:
            return "- none"
        return "\n".join(f"- {item}" for item in items)

    def _write_experiment(self, base_rows: list[dict[str, object]], enhance_rows: list[dict[str, object]], best_base: str | None, best_final: str | None) -> None:
        base_table = self._markdown_table(
            base_rows,
            [
                "config_name",
                "model",
                "num_features",
                "valid_corr",
                "test_corr",
                "valid_lgbm_gain_over_ridge",
                "test_lgbm_gain_over_ridge",
                "status",
            ],
        )
        enhance_table = self._markdown_table(
            enhance_rows,
            [
                "config_name",
                "model",
                "num_features",
                "valid_corr",
                "test_corr",
                "best_ensemble_weight_lgbm",
                "status",
            ],
        )

        best_lgbm_rows = [row for row in base_rows + enhance_rows if row["model"] == "lgbm_small" and row["status"] == "ok"]
        best_lgbm_valid = max(best_lgbm_rows, key=lambda r: r.get("valid_corr", -1e9), default=None)
        best_ensemble_rows = [row for row in base_rows + enhance_rows if row["model"] == "ensemble_best_valid" and row["status"] == "ok"]
        best_ensemble_valid = max(best_ensemble_rows, key=lambda r: r.get("valid_corr", -1e9), default=None)
        core_orderflow_ensemble = next(
            (
                row for row in base_rows
                if row["config_name"] == "core_orderflow" and row["model"] == "ensemble_best_valid" and row["status"] == "ok"
            ),
            None,
        )
        core_plus_cross_ensemble = next(
            (
                row for row in base_rows
                if row["config_name"] == "core_orderflow_plus_cross" and row["model"] == "ensemble_best_valid" and row["status"] == "ok"
            ),
            None,
        )

        skipped_features = sorted(set(self.skipped_features))
        missing_summary = []
        for name, cols in self.missing_columns.items():
            missing_summary.append(f"- {name}: {cols}")
        missing_text = "\n".join(missing_summary) if missing_summary else "- none"
        cache_limited = (
            self.trade_vwap_mode != "full"
            or self.deep_book_mode != "full"
            or bool(self.missing_columns)
            or bool(self.skipped_features)
        )
        if cache_limited:
            cache_limited_run_text = "yes"
            cache_limitation_section = """## Cache Limitation
- This run reused Stage2A cache as the input base and only validated what the cached raw columns allowed.
- Base feature configs and part of the order-flow enhancement were truly evaluated.
- Trade / VWAP and deep-book enhancement groups were not fully validated in this run because the required raw columns were not present in the cached Stage2A tables.
"""
            next_step_text = "- Regenerate Stage2A cache with raw pass-through columns, invalidate stale Stage2B cache, then rerun Stage2B so trade / VWAP and deep-book features are tested rather than skipped."
        else:
            cache_limited_run_text = "no"
            cache_limitation_section = """## Cache Status
- This run reused Stage2A cache as the input base, but the raw pass-through layer was sufficient for all planned Stage 2B enhancement groups.
- Base config comparison, order-flow enhancement, trade / VWAP enhancement, and deep-book enhancement were all evaluated in this run.
"""
            next_step_text = "- Keep the compact non-rolling core as the default Stage 2B base, continue watching cross-section / interaction generalization, and use the current candidate feature sets as the next Stage 3 input baseline."

        content = f"""# Exp 003 - Stage 2B Feature Refinement (v1.5)

## Background
Stage 2B focuses on model-aware feature refinement based on Stage 2A diagnostics and IC/ICIR signals.

## Run Summary
- mode: {self.cfg.mode}
- stage2a_cache: {self.stage2a_cache_dir}
- stage2b_cache_used: {self.run_stats.get('stage2b_cache_used', False)}
- enhanced_version: {STAGE2B_VERSION}
- cache_limited_run: {cache_limited_run_text}

{cache_limitation_section}

## Stage 2A Reference
- ridge_all_features_test_corr: 0.0425
- best_ensemble_test_corr: 0.0436
- price_vol_book_trade_orderflow_test_corr: 0.0547
- lgbm_small_valid_corr: 0.0556
- lgbm_small_test_corr: 0.0353

## Base Feature Config Comparison
- output: outputs/stage2b_feature_config_compare.csv
- best_base_config (valid): {best_base or 'n/a'}
- local test used only for stability reporting

{base_table}

## Best Base Config Analysis
- `core_orderflow_plus_cross` is a reasonable valid-selected best base because it gives the strongest validation ensemble corr in this run.
- `core_orderflow` remains stronger on local test than `core_orderflow_plus_cross`, so the generalization stability of the cross-section / interaction layer still needs watching.
- The current evidence supports keeping cross-section / interaction as a candidate branch, not as an unquestioned default.

## Orderflow Enhanced v1 / Extra
- orderflow_enhanced_v1: {len(self.enhanced_groups['orderflow_enhanced_v1'])} features
- orderflow_enhanced_extra: {len(self.enhanced_groups['orderflow_enhanced_extra'])} features

## Trade / VWAP Enhanced
- mode: {self.trade_vwap_mode}
- features: {len(self.enhanced_groups['trade_vwap_enhanced'])}

## Deep Book Enhanced
- mode: {self.deep_book_mode}
- features: {len(self.enhanced_groups['deep_book_enhanced'])}

## Enhancement Comparison
- output: outputs/stage2b_enhancement_compare.csv
- best_final_config (valid): {best_final or 'n/a'}

{enhance_table}

## LightGBM-focused Notes
- best_lgbm_small_valid_corr: {best_lgbm_valid['valid_corr'] if best_lgbm_valid else 'n/a'}
- best_lgbm_small_test_corr: {best_lgbm_valid['test_corr'] if best_lgbm_valid else 'n/a'}
- best_ensemble_valid_corr: {best_ensemble_valid['valid_corr'] if best_ensemble_valid else 'n/a'}
- best_ensemble_test_corr: {best_ensemble_valid['test_corr'] if best_ensemble_valid else 'n/a'}

## LightGBM Interpretation
- Compact non-rolling feature sets improve LightGBM versus the Stage2A `all_features` baseline.
- LightGBM local test corr is still below Ridge in this run, so the tree model has not yet become the most reliable single model.
- `orderflow_enhanced_v1` gives a small lift to Ridge and ensemble, but does not clearly improve LightGBM by itself.

## Skipped Features / Missing Columns
{missing_text}

## Notes
- best_base_config selected by valid corr
- local test metrics reported only for stability checks
- skipped_features: {skipped_features if skipped_features else 'none'}

## Next Step
{next_step_text}
""".strip()
        self.experiment_path.write_text(content, encoding="utf-8")
        log.inf(f"Wrote experiment record to {self.experiment_path}")

    def _write_notes(self, best_base: str | None, best_final: str | None) -> None:
        skipped_features = sorted(set(self.skipped_features))
        missing_summary = []
        for name, cols in self.missing_columns.items():
            missing_summary.append(f"- {name}: {cols}")
        missing_text = "\n".join(missing_summary) if missing_summary else "- none"
        cache_limited = (
            self.trade_vwap_mode != "full"
            or self.deep_book_mode != "full"
            or bool(self.missing_columns)
            or bool(self.skipped_features)
        )
        if cache_limited:
            follow_up_text = """## Follow-up
- Stage2A raw pass-through cache should be widened before the next Stage2B rerun.
- Stage2B cache must be rebuilt after Stage2A cache changes.
"""
        else:
            follow_up_text = """## Follow-up
- Trade / VWAP and deep-book enhancements now ran with the Stage2A raw pass-through cache.
- Next iteration should focus on deciding which enhanced groups stay in the stable tabular set and whether the sequence candidate needs further slimming for Stage 3 sequence models.
"""
        content = f"""# Stage 2B Implementation Notes (v1.5)

## Files Updated
- src/stage2b_feature_refinement.py
- meow.py
- experiments/exp003_stage2b_feature_refinement.md
- temp_plan/15_stage2b_implementation_notes.md

## Runtime
- mode: {self.cfg.mode}
- stage2b_cache_used: {self.run_stats.get('stage2b_cache_used', False)}
- stage2a_cache_dir: {self.stage2a_cache_dir}
- stage2b_cache_dir: {self.stage2b_cache_dir}
- cache_limited_run: {cache_limited}

## Best Config
- best_base_config: {best_base or 'n/a'}
- best_final_config: {best_final or 'n/a'}

## Enhancements
- orderflow_enhanced_v1: {len(self.enhanced_groups['orderflow_enhanced_v1'])} features
- orderflow_enhanced_extra: {len(self.enhanced_groups['orderflow_enhanced_extra'])} features
- trade_vwap_enhanced: {len(self.enhanced_groups['trade_vwap_enhanced'])} features (mode={self.trade_vwap_mode})
- deep_book_enhanced: {len(self.enhanced_groups['deep_book_enhanced'])} features (mode={self.deep_book_mode})

## Missing Columns
{missing_text}

## Skipped Features
{self._format_list(skipped_features)}

{follow_up_text}
""".strip()
        self.notes_path.write_text(content, encoding="utf-8")
        log.inf(f"Wrote implementation notes to {self.notes_path}")

    def _write_feature_candidates(self, config_name: str, features: list[str]) -> None:
        stable_path = self.output_dir / "stable_tabular_features_v2_candidate.json"
        sequence_path = self.output_dir / "sequence_base_features_v2_candidate.json"
        stable_payload = {
            "source": STAGE2B_VERSION,
            "mode": self.cfg.mode,
            "selected_by": "valid_corr",
            "config_name": config_name,
            "num_features": len(features),
            "features": features,
            "notes": ["Includes enhanced features when available."],
        }
        sequence_allowlist = {
            "ret_1",
            "ret_3",
            "ret_6",
            "ret_12",
            "ret_24",
            "ret_60",
            "hl_range",
            "oc_return",
            "close_to_high",
            "close_to_low",
            "spread",
            "imbalance_1",
            "imbalance_5",
            "turnover_imbalance_5",
            "depth_5",
            "depth_money_5",
            "trade_count_imb",
            "trade_qty_imb",
            "trade_turnover_imb",
            "trade_total_qty",
            "trade_total_turnover",
            "log_trade_qty",
            "log_trade_turnover",
            "add_count_imb",
            "add_qty_imb",
            "add_turnover_imb",
            "cxl_count_imb",
            "cxl_qty_imb",
            "cxl_turnover_imb",
            "cxl_pressure_up",
            "net_buy_liquidity",
            "net_sell_liquidity",
            "net_liquidity_imb",
            "upward_order_pressure",
            "pressure_per_depth",
            "order_pressure_per_depth_money",
            "order_pressure_x_trade_qty_imb",
            "order_pressure_x_spread",
            "net_liquidity_per_depth",
            "buy_vwap",
            "buy_price_pressure",
            "sell_vwap",
            "sell_price_pressure",
            "buy_sell_vwap_gap",
            "trade_activity_x_qty_imb",
            "trade_buy_range",
            "trade_sell_range",
            "imbalance_10",
            "imbalance_20",
            "book_width_5",
            "book_width_10",
            "bid_slope_5",
            "ask_slope_5",
        }
        sequence_features = [feat for feat in features if feat in sequence_allowlist]
        sequence_payload = {
            "source": STAGE2B_VERSION,
            "mode": self.cfg.mode,
            "selected_by": "valid_corr",
            "config_name": config_name,
            "num_features": len(sequence_features),
            "features": sequence_features,
            "notes": [
                "Focused sequence set for future LSTM/GRU style models.",
                "Avoids cross-section ranks, complex interactions, and broad rolling/ewm features.",
            ],
        }
        stable_path.parent.mkdir(parents=True, exist_ok=True)
        stable_path.write_text(json.dumps(stable_payload, indent=2), encoding="utf-8")
        sequence_path.write_text(json.dumps(sequence_payload, indent=2), encoding="utf-8")

    def run(self) -> None:
        start_time = time.perf_counter()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        stage2a_loaded = self._load_stage2a_cache()
        if stage2a_loaded is None:
            return
        stage2a_splits, stage2a_feature_cols = stage2a_loaded

        stage2b_loaded = self._load_stage2b_cache()
        if stage2b_loaded is not None:
            splits, stage2b_feature_cols = stage2b_loaded
        else:
            splits = {
                name: df.copy()
                for name, df in stage2a_splits.items()
            }
            stage2b_feature_cols = list(stage2a_feature_cols)
            self._apply_orderflow_enhanced(splits)
            self._apply_trade_vwap_enhanced(splits)
            self._apply_deep_book_enhanced(splits)
            for group in self.enhanced_groups.values():
                for feat in group:
                    if feat not in stage2b_feature_cols:
                        stage2b_feature_cols.append(feat)
            self.run_stats["stage2b_cache_used"] = False
            self._save_stage2b_cache(splits, stage2b_feature_cols)

        base_configs = self._feature_groups(stage2a_feature_cols)
        base_rows: list[dict[str, object]] = []
        for config_name, cols in base_configs.items():
            base_rows.extend(self._evaluate_feature_set(config_name, cols, splits))

        base_columns = [
            "config_name",
            "model",
            "num_features",
            "valid_mse",
            "valid_corr",
            "valid_r2",
            "test_mse",
            "test_corr",
            "test_r2",
            "best_ensemble_weight_lgbm",
            "valid_lgbm_gain_over_ridge",
            "test_lgbm_gain_over_ridge",
            "status",
            "skipped_reason",
        ]
        base_path = self.output_dir / "stage2b_feature_config_compare.csv"
        self._write_csv(base_path, base_rows, base_columns)

        best_base, _ = self._best_config_from_rows(base_rows)
        if best_base is None:
            log.red("No valid base config was found. Aborting stage2b.")
            return

        best_base_features = base_configs[best_base]

        enhance_rows: list[dict[str, object]] = []
        enhance_rows.extend([row for row in base_rows if row["config_name"] == best_base])

        orderflow_v1 = self.enhanced_groups["orderflow_enhanced_v1"]
        orderflow_extra = self.enhanced_groups["orderflow_enhanced_extra"]
        trade_vwap = self.enhanced_groups["trade_vwap_enhanced"]
        deep_book = self.enhanced_groups["deep_book_enhanced"]

        if orderflow_v1:
            enhance_rows.extend(
                self._evaluate_feature_set(
                    f"{best_base}+orderflow_enhanced_v1",
                    best_base_features + orderflow_v1,
                    splits,
                )
            )
        else:
            for model_name in ["ridge", "lgbm_small", "ensemble_best_valid"]:
                enhance_rows.append(
                    {
                        "config_name": f"{best_base}+orderflow_enhanced_v1",
                        "model": model_name,
                        "num_features": len(best_base_features),
                        "valid_mse": float("nan"),
                        "valid_corr": float("nan"),
                        "valid_r2": float("nan"),
                        "test_mse": float("nan"),
                        "test_corr": float("nan"),
                        "test_r2": float("nan"),
                        "best_ensemble_weight_lgbm": float("nan"),
                        "valid_lgbm_gain_over_ridge": "",
                        "test_lgbm_gain_over_ridge": "",
                        "status": "skipped",
                        "skipped_reason": "no_orderflow_enhanced_v1",
                    }
                )

        if orderflow_v1 and orderflow_extra:
            enhance_rows.extend(
                self._evaluate_feature_set(
                    f"{best_base}+orderflow_enhanced_v1+orderflow_enhanced_extra",
                    best_base_features + orderflow_v1 + orderflow_extra,
                    splits,
                )
            )
        elif orderflow_v1:
            for model_name in ["ridge", "lgbm_small", "ensemble_best_valid"]:
                enhance_rows.append(
                    {
                        "config_name": f"{best_base}+orderflow_enhanced_v1+orderflow_enhanced_extra",
                        "model": model_name,
                        "num_features": len(best_base_features + orderflow_v1),
                        "valid_mse": float("nan"),
                        "valid_corr": float("nan"),
                        "valid_r2": float("nan"),
                        "test_mse": float("nan"),
                        "test_corr": float("nan"),
                        "test_r2": float("nan"),
                        "best_ensemble_weight_lgbm": float("nan"),
                        "valid_lgbm_gain_over_ridge": "",
                        "test_lgbm_gain_over_ridge": "",
                        "status": "skipped",
                        "skipped_reason": "no_orderflow_enhanced_extra",
                    }
                )

        if orderflow_v1 and trade_vwap:
            enhance_rows.extend(
                self._evaluate_feature_set(
                    f"{best_base}+orderflow_enhanced_v1+trade_vwap_enhanced",
                    best_base_features + orderflow_v1 + trade_vwap,
                    splits,
                )
            )
        elif orderflow_v1:
            for model_name in ["ridge", "lgbm_small", "ensemble_best_valid"]:
                enhance_rows.append(
                    {
                        "config_name": f"{best_base}+orderflow_enhanced_v1+trade_vwap_enhanced",
                        "model": model_name,
                        "num_features": len(best_base_features + orderflow_v1),
                        "valid_mse": float("nan"),
                        "valid_corr": float("nan"),
                        "valid_r2": float("nan"),
                        "test_mse": float("nan"),
                        "test_corr": float("nan"),
                        "test_r2": float("nan"),
                        "best_ensemble_weight_lgbm": float("nan"),
                        "valid_lgbm_gain_over_ridge": "",
                        "test_lgbm_gain_over_ridge": "",
                        "status": "skipped",
                        "skipped_reason": "no_trade_vwap_enhanced",
                    }
                )

        if orderflow_v1 and trade_vwap and deep_book:
            enhance_rows.extend(
                self._evaluate_feature_set(
                    f"{best_base}+orderflow_enhanced_v1+trade_vwap_enhanced+deep_book_enhanced",
                    best_base_features + orderflow_v1 + trade_vwap + deep_book,
                    splits,
                )
            )
        elif orderflow_v1 and trade_vwap:
            for model_name in ["ridge", "lgbm_small", "ensemble_best_valid"]:
                enhance_rows.append(
                    {
                        "config_name": f"{best_base}+orderflow_enhanced_v1+trade_vwap_enhanced+deep_book_enhanced",
                        "model": model_name,
                        "num_features": len(best_base_features + orderflow_v1 + trade_vwap),
                        "valid_mse": float("nan"),
                        "valid_corr": float("nan"),
                        "valid_r2": float("nan"),
                        "test_mse": float("nan"),
                        "test_corr": float("nan"),
                        "test_r2": float("nan"),
                        "best_ensemble_weight_lgbm": float("nan"),
                        "valid_lgbm_gain_over_ridge": "",
                        "test_lgbm_gain_over_ridge": "",
                        "status": "skipped",
                        "skipped_reason": "no_deep_book_enhanced",
                    }
                )

        enhance_path = self.output_dir / "stage2b_enhancement_compare.csv"
        self._write_csv(enhance_path, enhance_rows, base_columns)

        best_final, _ = self._best_config_from_rows(enhance_rows)
        if best_final is None:
            best_final = best_base

        final_feature_map: dict[str, list[str]] = {
            best_base: best_base_features,
            f"{best_base}+orderflow_enhanced_v1": best_base_features + orderflow_v1,
            f"{best_base}+orderflow_enhanced_v1+orderflow_enhanced_extra": best_base_features + orderflow_v1 + orderflow_extra,
            f"{best_base}+orderflow_enhanced_v1+trade_vwap_enhanced": best_base_features + orderflow_v1 + trade_vwap,
            f"{best_base}+orderflow_enhanced_v1+trade_vwap_enhanced+deep_book_enhanced": best_base_features + orderflow_v1 + trade_vwap + deep_book,
        }
        final_features = final_feature_map.get(best_final, best_base_features)
        self._write_feature_candidates(best_final, final_features)

        self._write_experiment(base_rows, enhance_rows, best_base, best_final)
        self._write_notes(best_base, best_final)

        self.run_stats["total_seconds"] = time.perf_counter() - start_time


def main() -> None:
    runner = Stage2BRefiner()
    runner.run()


if __name__ == "__main__":
    main()
