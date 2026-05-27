from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Iterable
import time

import numpy as np
import pandas as pd
from tradingcalendar import Calendar

from log import log

from .config import PipelineConfig, build_config
from .data import MarketDataLoader
from .evaluator import compute_metrics
from .features import FeatureEngineer, TARGET_COL
from .models import LightGBMRegressor, RidgeRegressor, blend_predictions

STAGE2A_CACHE_VERSION = "stage2a_v2_raw_passthrough"


@dataclass
class SplitResult:
    name: str
    data: pd.DataFrame
    feature_cols: list[str]


class Stage2AValidator:
    def __init__(self, cfg: PipelineConfig | None = None):
        self.cfg = cfg or build_config()
        self.repo_root = self.cfg.docs_path.parent
        self.output_dir = self.repo_root / "outputs"
        self.cache_dir = self.cfg.feature_cache_dir / "stage2a" / self.cfg.mode
        self.experiment_path = self.repo_root / "experiments" / "exp002_feature_validation.md"
        self.loader = MarketDataLoader(self.cfg.data_dir)
        self.calendar = Calendar()
        self.engineer = FeatureEngineer(
            rolling_windows=self.cfg.rolling_windows,
            ewm_spans=self.cfg.ewm_spans,
            cross_section_cols=self.cfg.cross_section_cols,
            passthrough_cols=self.cfg.stage2_raw_passthrough_cols,
        )
        self.run_stats: dict[str, object] = {}
        self.failures: list[str] = []

    def _dates(self, start: int, end: int) -> list[int]:
        dates = self.calendar.range(start, end)
        if not dates:
            raise ValueError(f"No trading days in range [{start}, {end}]")
        return list(dates)

    def _split_date_ranges(self) -> dict[str, tuple[int, int]]:
        if self.cfg.mode == "quick":
            return {
                "train": (self.cfg.quick_train_start, self.cfg.quick_train_end),
                "valid": (self.cfg.quick_valid_start, self.cfg.quick_valid_end),
                "test": (self.cfg.quick_test_start, self.cfg.quick_test_end),
            }
        if self.cfg.mode in {"lite", "full-lite"}:
            return {
                "train": (self.cfg.lite_train_start, self.cfg.lite_train_end),
                "valid": (self.cfg.lite_valid_start, self.cfg.lite_valid_end),
                "test": (self.cfg.lite_test_start, self.cfg.lite_test_end),
            }
        return {
            "train": (self.cfg.train_start, self.cfg.train_end),
            "valid": (self.cfg.valid_start, self.cfg.valid_end),
            "test": (self.cfg.test_start, self.cfg.test_end),
        }

    def _load_and_transform_days(self, dates: Iterable[int], split_name: str) -> SplitResult:
        split_start = time.perf_counter()
        raw_cols = self.engineer.required_raw_columns()
        frames: list[pd.DataFrame] = []
        feature_cols: list[str] = []
        seen: set[str] = set()

        for date in dates:
            day_df = self.loader.load_day(int(date), columns=raw_cols)
            feat_df, day_feature_cols = self.engineer.transform(day_df)
            frames.append(feat_df)
            for col in day_feature_cols:
                if col not in seen:
                    seen.add(col)
                    feature_cols.append(col)

        if not frames:
            raise ValueError("No feature frames were produced")

        data = pd.concat(frames, ignore_index=True)
        data = self._align_features(data, feature_cols)
        split_elapsed = time.perf_counter() - split_start
        self.run_stats[f"{split_name}_feature_seconds"] = split_elapsed
        self.run_stats[f"{split_name}_feature_rows"] = int(data.shape[0])
        self.run_stats[f"{split_name}_feature_cols"] = int(len(feature_cols))
        return SplitResult(name=split_name, data=data, feature_cols=feature_cols)

    @staticmethod
    def _align_features(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        out = df.copy()
        for col in feature_cols:
            if col not in out.columns:
                out[col] = 0.0
        out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
        if TARGET_COL in out.columns:
            out[TARGET_COL] = pd.to_numeric(out[TARGET_COL], errors="coerce")
        out = out.dropna(subset=[TARGET_COL]).reset_index(drop=True)
        return out

    @staticmethod
    def _xy(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
        x = df[feature_cols].copy()
        y = df[TARGET_COL].to_numpy(dtype=np.float32, copy=False)
        return x, y

    @staticmethod
    def _summary_stats(values: np.ndarray) -> dict[str, float]:
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return {
                "mean": float("nan"),
                "std": float("nan"),
                "min": float("nan"),
                "p01": float("nan"),
                "p50": float("nan"),
                "p99": float("nan"),
                "max": float("nan"),
            }
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "min": float(np.min(arr)),
            "p01": float(np.quantile(arr, 0.01)),
            "p50": float(np.quantile(arr, 0.50)),
            "p99": float(np.quantile(arr, 0.99)),
            "max": float(np.max(arr)),
        }

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, object]], columns: list[str] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if rows:
            df = pd.DataFrame(rows)
        else:
            df = pd.DataFrame(columns=columns or [])
        df.to_csv(path, index=False, float_format="%.10f")

    def _fit_lgbm(self, params: dict, x_train: pd.DataFrame, y_train: np.ndarray, feature_cols: list[str]) -> tuple[LightGBMRegressor | None, str | None]:
        try:
            model = LightGBMRegressor(params=params)
            model.fit(x_train, y_train, feature_names=feature_cols)
            return model, None
        except Exception as exc:
            return None, str(exc)

    def _diagnostic_row(
        self,
        split_name: str,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray | None,
        status: str,
    ) -> dict[str, object]:
        if y_pred is None:
            metrics = {"mse": float("nan"), "pearson": float("nan"), "r2": float("nan")}
            pred_stats = {
                "mean": float("nan"),
                "std": float("nan"),
                "min": float("nan"),
                "p01": float("nan"),
                "p50": float("nan"),
                "p99": float("nan"),
                "max": float("nan"),
            }
        else:
            metrics = compute_metrics(y_true, y_pred)
            pred_stats = self._summary_stats(y_pred)
        y_stats = self._summary_stats(y_true)
        return {
            "split": split_name,
            "model": model_name,
            "y_mean": y_stats["mean"],
            "y_std": y_stats["std"],
            "y_min": y_stats["min"],
            "y_p01": y_stats["p01"],
            "y_p50": y_stats["p50"],
            "y_p99": y_stats["p99"],
            "y_max": y_stats["max"],
            "pred_mean": pred_stats["mean"],
            "pred_std": pred_stats["std"],
            "pred_min": pred_stats["min"],
            "pred_p01": pred_stats["p01"],
            "pred_p50": pred_stats["p50"],
            "pred_p99": pred_stats["p99"],
            "pred_max": pred_stats["max"],
            "mse": metrics["mse"],
            "pearson_corr": metrics["pearson"],
            "r2": metrics["r2"],
            "status": status,
        }

    def _build_feature_splits(self) -> tuple[dict[str, SplitResult], list[str]]:
        cached = self._load_cached_splits()
        if cached is not None:
            self.run_stats["feature_cache_used"] = True
            return cached

        split_ranges = self._split_date_ranges()
        split_dates = {
            split_name: self._dates(start, end)
            for split_name, (start, end) in split_ranges.items()
        }
        log.inf(f"Running stage2a in mode={self.cfg.mode}")
        train_split = self._load_and_transform_days(split_dates["train"], "train")
        valid_split = self._load_and_transform_days(split_dates["valid"], "valid")
        test_split = self._load_and_transform_days(split_dates["test"], "test")

        feature_cols = train_split.feature_cols
        valid_split.data = self._align_features(valid_split.data, feature_cols)
        test_split.data = self._align_features(test_split.data, feature_cols)
        splits = {"train": train_split, "valid": valid_split, "test": test_split}
        self._save_cached_splits(splits, feature_cols)
        self.run_stats["feature_cache_used"] = False
        return splits, feature_cols

    def _cache_paths(self) -> dict[str, Path]:
        return {
            "train": self.cache_dir / "train.pkl",
            "valid": self.cache_dir / "valid.pkl",
            "test": self.cache_dir / "test.pkl",
            "feature_cols": self.cache_dir / "feature_cols.json",
            "meta": self.cache_dir / "cache_meta.json",
        }

    def _load_cached_splits(self) -> tuple[dict[str, SplitResult], list[str]] | None:
        if os.getenv("MEOW_STAGE2_CACHE", "1") != "1":
            return None
        paths = self._cache_paths()
        if not all(path.exists() for path in paths.values()):
            return None
        try:
            meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
            if meta.get("cache_version") != STAGE2A_CACHE_VERSION:
                return None
            if meta.get("mode") != self.cfg.mode:
                return None
            feature_cols = json.loads(paths["feature_cols"].read_text(encoding="utf-8"))
            train_df = pd.read_pickle(paths["train"])
            valid_df = pd.read_pickle(paths["valid"])
            test_df = pd.read_pickle(paths["test"])
        except Exception as exc:
            log.yellow(f"Failed to load cache, recomputing: {exc}")
            return None
        splits = {
            "train": SplitResult(name="train", data=train_df, feature_cols=list(feature_cols)),
            "valid": SplitResult(name="valid", data=valid_df, feature_cols=list(feature_cols)),
            "test": SplitResult(name="test", data=test_df, feature_cols=list(feature_cols)),
        }
        log.inf(f"Loaded cached features from {self.cache_dir}")
        return splits, list(feature_cols)

    def _save_cached_splits(self, splits: dict[str, SplitResult], feature_cols: list[str]) -> None:
        if os.getenv("MEOW_STAGE2_CACHE", "1") != "1":
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        paths = self._cache_paths()
        paths["train"].parent.mkdir(parents=True, exist_ok=True)
        splits["train"].data.to_pickle(paths["train"])
        splits["valid"].data.to_pickle(paths["valid"])
        splits["test"].data.to_pickle(paths["test"])
        paths["feature_cols"].write_text(json.dumps(list(feature_cols)), encoding="utf-8")
        meta = {
            "stage": "stage2a",
            "mode": self.cfg.mode,
            "cache_version": STAGE2A_CACHE_VERSION,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "feature_count": len(feature_cols),
            "stage2_raw_passthrough_cols": list(self.cfg.stage2_raw_passthrough_cols),
        }
        paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log.inf(f"Cached features to {self.cache_dir}")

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
        }

        def select_by_set(name_set: set[str]) -> list[str]:
            return [col for col in feature_cols if col in name_set]

        price_vol = select_by_set(price_vol_base)
        price_vol_book = select_by_set(price_vol_base | book_base)
        price_vol_book_trade = select_by_set(price_vol_base | book_base | trade_base)
        price_vol_book_trade_orderflow = select_by_set(price_vol_base | book_base | trade_base | orderflow_base)
        all_without_rolling_ewm = [
            col for col in feature_cols if "_roll" not in col and "_ewm" not in col
        ]
        all_features = list(feature_cols)

        return {
            "price_vol": price_vol,
            "price_vol_book": price_vol_book,
            "price_vol_book_trade": price_vol_book_trade,
            "price_vol_book_trade_orderflow": price_vol_book_trade_orderflow,
            "all_without_rolling_ewm": all_without_rolling_ewm,
            "all_features": all_features,
        }

    def _write_lgbm_importance(self, model: LightGBMRegressor | None, path: Path, error: str | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if model is None or error is not None:
            df = pd.DataFrame([
                {"feature": "__error__", "importance_gain": float("nan"), "importance_split": float("nan")}
            ])
            df.to_csv(path, index=False, float_format="%.10f")
            return

        booster = model.model.booster_
        gain = booster.feature_importance(importance_type="gain")
        split = booster.feature_importance(importance_type="split")
        names = booster.feature_name()
        df = pd.DataFrame({
            "feature": names,
            "importance_gain": gain.astype(float),
            "importance_split": split.astype(float),
        })
        df = df.sort_values("importance_gain", ascending=False)
        df.to_csv(path, index=False, float_format="%.10f")

    def run(self) -> None:
        run_start = time.perf_counter()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        splits, feature_cols = self._build_feature_splits()
        train_df = splits["train"].data
        valid_df = splits["valid"].data
        test_df = splits["test"].data

        x_train, y_train = self._xy(train_df, feature_cols)
        x_valid, y_valid = self._xy(valid_df, feature_cols)
        x_test, y_test = self._xy(test_df, feature_cols)

        self.run_stats["feature_count"] = len(feature_cols)

        ridge = RidgeRegressor(alpha=self.cfg.ridge_alpha)
        ridge.fit(x_train, y_train, feature_names=feature_cols)
        pred_ridge_valid = ridge.predict(x_valid)
        pred_ridge_test = ridge.predict(x_test)

        baseline_params = self.cfg.selected_lgbm_params()
        baseline_lgbm, baseline_error = self._fit_lgbm(baseline_params, x_train, y_train, feature_cols)
        if baseline_error:
            self.failures.append(f"baseline_lgbm failed: {baseline_error}")
            log.yellow(f"baseline_lgbm failed: {baseline_error}")
        pred_lgbm_valid = baseline_lgbm.predict(x_valid) if baseline_lgbm else None
        pred_lgbm_test = baseline_lgbm.predict(x_test) if baseline_lgbm else None

        fixed_ensemble_valid = None
        fixed_ensemble_test = None
        if pred_lgbm_valid is not None:
            fixed_ensemble_valid = blend_predictions(
                pred_lgbm_valid, pred_ridge_valid, self.cfg.ensemble_weight_lgbm, self.cfg.ensemble_weight_ridge
            )
            fixed_ensemble_test = blend_predictions(
                pred_lgbm_test, pred_ridge_test, self.cfg.ensemble_weight_lgbm, self.cfg.ensemble_weight_ridge
            )

        diagnostics_rows: list[dict[str, object]] = []
        for split_name, y_true, pred_ridge, pred_lgbm, pred_fixed in [
            ("valid", y_valid, pred_ridge_valid, pred_lgbm_valid, fixed_ensemble_valid),
            ("test", y_test, pred_ridge_test, pred_lgbm_test, fixed_ensemble_test),
        ]:
            diagnostics_rows.append(self._diagnostic_row(split_name, "ridge", y_true, pred_ridge, "ok"))
            diagnostics_rows.append(
                self._diagnostic_row(
                    split_name,
                    "baseline_lgbm",
                    y_true,
                    pred_lgbm,
                    "ok" if pred_lgbm is not None else "failed",
                )
            )
            diagnostics_rows.append(
                self._diagnostic_row(
                    split_name,
                    "ensemble_fixed_0.8_lgbm_0.2_ridge",
                    y_true,
                    pred_fixed,
                    "ok" if pred_fixed is not None else "failed",
                )
            )

        diagnostics_path = self.output_dir / "prediction_diagnostics.csv"
        diagnostic_columns = [
            "split",
            "model",
            "y_mean",
            "y_std",
            "y_min",
            "y_p01",
            "y_p50",
            "y_p99",
            "y_max",
            "pred_mean",
            "pred_std",
            "pred_min",
            "pred_p01",
            "pred_p50",
            "pred_p99",
            "pred_max",
            "mse",
            "pearson_corr",
            "r2",
            "status",
        ]
        self._write_csv(diagnostics_path, diagnostics_rows, diagnostic_columns)

        ensemble_rows: list[dict[str, object]] = []
        best_w = None
        best_valid_corr = None
        best_valid_metrics = None
        best_valid_pred_test = None
        if pred_lgbm_valid is not None:
            for w in np.linspace(0.0, 1.0, 11):
                pred_valid = w * pred_lgbm_valid + (1.0 - w) * pred_ridge_valid
                metrics = compute_metrics(y_valid, pred_valid)
                ensemble_rows.append(
                    {
                        "weight_lgbm": float(w),
                        "weight_ridge": float(1.0 - w),
                        "mse": metrics["mse"],
                        "pearson_corr": metrics["pearson"],
                        "r2": metrics["r2"],
                        "status": "ok",
                    }
                )
            ranked = sorted(
                ensemble_rows,
                key=lambda item: (-(item["pearson_corr"] if np.isfinite(item["pearson_corr"]) else -1e9), item["mse"]),
            )
            if ranked:
                best_row = ranked[0]
                best_w = best_row["weight_lgbm"]
                best_valid_corr = best_row["pearson_corr"]
                best_valid_metrics = best_row
                best_valid_pred_test = best_w * pred_lgbm_test + (1.0 - best_w) * pred_ridge_test
        else:
            ensemble_rows.append(
                {
                    "weight_lgbm": float("nan"),
                    "weight_ridge": float("nan"),
                    "mse": float("nan"),
                    "pearson_corr": float("nan"),
                    "r2": float("nan"),
                    "status": "failed",
                }
            )

        ensemble_scan_path = self.output_dir / "ensemble_weight_scan.csv"
        ensemble_columns = ["weight_lgbm", "weight_ridge", "mse", "pearson_corr", "r2", "status"]
        self._write_csv(ensemble_scan_path, ensemble_rows, ensemble_columns)

        if best_valid_pred_test is not None:
            test_metrics = compute_metrics(y_test, best_valid_pred_test)
            ensemble_rows.append(
                {
                    "weight_lgbm": float(best_w),
                    "weight_ridge": float(1.0 - best_w),
                    "mse": test_metrics["mse"],
                    "pearson_corr": test_metrics["pearson"],
                    "r2": test_metrics["r2"],
                    "status": "best_valid_on_test",
                }
            )
            self._write_csv(ensemble_scan_path, ensemble_rows, ensemble_columns)
            diagnostics_rows.append(
                self._diagnostic_row(
                    "valid",
                    "ensemble_best_valid",
                    y_valid,
                    best_w * pred_lgbm_valid + (1.0 - best_w) * pred_ridge_valid,
                    "ok",
                )
            )
            diagnostics_rows.append(
                self._diagnostic_row("test", "ensemble_best_valid", y_test, best_valid_pred_test, "ok")
            )
            self._write_csv(diagnostics_path, diagnostics_rows, diagnostic_columns)

        lgbm_param_groups = {
            "baseline_lgbm": baseline_params,
            "lgbm_regularized": {
                "objective": "regression",
                "n_estimators": 800,
                "learning_rate": 0.03,
                "num_leaves": 31,
                "max_depth": -1,
                "min_child_samples": 300,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.7,
                "reg_alpha": 1.0,
                "reg_lambda": 10.0,
                "random_state": 42,
                "n_jobs": -1,
                "verbosity": -1,
                "device_type": "cpu",
            },
            "lgbm_small": {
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
            },
        }

        param_rows: list[dict[str, object]] = []
        lgbm_models: dict[str, LightGBMRegressor | None] = {}
        lgbm_errors: dict[str, str | None] = {}
        for name, params in lgbm_param_groups.items():
            model, error = self._fit_lgbm(params, x_train, y_train, feature_cols)
            if error:
                self.failures.append(f"{name} failed: {error}")
                log.yellow(f"{name} failed: {error}")
            lgbm_models[name] = model
            lgbm_errors[name] = error
            for split_name, y_true, x_data in [
                ("valid", y_valid, x_valid),
                ("test", y_test, x_test),
            ]:
                if model is None:
                    metrics = {"mse": float("nan"), "pearson": float("nan"), "r2": float("nan")}
                else:
                    pred = model.predict(x_data)
                    metrics = compute_metrics(y_true, pred)
                row = {
                    "param_group": name,
                    "split": split_name,
                    "num_features": len(feature_cols),
                    "mse": metrics["mse"],
                    "pearson_corr": metrics["pearson"],
                    "r2": metrics["r2"],
                    "n_estimators": params.get("n_estimators"),
                    "learning_rate": params.get("learning_rate"),
                    "num_leaves": params.get("num_leaves"),
                    "min_child_samples": params.get("min_child_samples"),
                    "subsample": params.get("subsample"),
                    "colsample_bytree": params.get("colsample_bytree"),
                    "reg_alpha": params.get("reg_alpha"),
                    "reg_lambda": params.get("reg_lambda"),
                    "status": "ok" if model is not None else "failed",
                }
                param_rows.append(row)

        param_scan_path = self.output_dir / "lgbm_param_scan.csv"
        param_columns = [
            "param_group",
            "split",
            "num_features",
            "mse",
            "pearson_corr",
            "r2",
            "n_estimators",
            "learning_rate",
            "num_leaves",
            "min_child_samples",
            "subsample",
            "colsample_bytree",
            "reg_alpha",
            "reg_lambda",
            "status",
        ]
        self._write_csv(param_scan_path, param_rows, param_columns)

        for name in ["baseline_lgbm", "lgbm_regularized", "lgbm_small"]:
            importance_path = self.output_dir / f"feature_importance_lgbm_{name}.csv"
            self._write_lgbm_importance(lgbm_models.get(name), importance_path, lgbm_errors.get(name))

        ablation_rows: list[dict[str, object]] = []
        group_map = self._feature_groups(feature_cols)
        for group_name, group_cols in group_map.items():
            if len(group_cols) < 5:
                log.yellow(f"Skip ablation {group_name}: not enough features ({len(group_cols)})")
                continue
            ridge_group = RidgeRegressor(alpha=self.cfg.ridge_alpha)
            ridge_group.fit(x_train[group_cols], y_train, feature_names=group_cols)
            pred_valid = ridge_group.predict(x_valid[group_cols])
            pred_test = ridge_group.predict(x_test[group_cols])
            valid_metrics = compute_metrics(y_valid, pred_valid)
            test_metrics = compute_metrics(y_test, pred_test)
            ablation_rows.append(
                {
                    "group_name": group_name,
                    "model": "ridge",
                    "num_features": len(group_cols),
                    "valid_mse": valid_metrics["mse"],
                    "valid_corr": valid_metrics["pearson"],
                    "valid_r2": valid_metrics["r2"],
                    "test_mse": test_metrics["mse"],
                    "test_corr": test_metrics["pearson"],
                    "test_r2": test_metrics["r2"],
                }
            )

        ablation_path = self.output_dir / "feature_group_ablation.csv"
        ablation_columns = [
            "group_name",
            "model",
            "num_features",
            "valid_mse",
            "valid_corr",
            "valid_r2",
            "test_mse",
            "test_corr",
            "test_r2",
        ]
        self._write_csv(ablation_path, ablation_rows, ablation_columns)

        self.run_stats["total_seconds"] = time.perf_counter() - run_start
        self._write_experiment_record(
            splits=splits,
            diagnostics_rows=diagnostics_rows,
            ensemble_rows=ensemble_rows,
            best_valid_w=best_w,
            best_valid_metrics=best_valid_metrics,
            ablation_rows=ablation_rows,
            param_rows=param_rows,
        )

    def _write_experiment_record(
        self,
        splits: dict[str, SplitResult],
        diagnostics_rows: list[dict[str, object]],
        ensemble_rows: list[dict[str, object]],
        best_valid_w: float | None,
        best_valid_metrics: dict[str, object] | None,
        ablation_rows: list[dict[str, object]],
        param_rows: list[dict[str, object]],
    ) -> None:
        split_ranges = self._split_date_ranges()
        train_dates = sorted(set(splits["train"].data["date"].unique().tolist()))
        valid_dates = sorted(set(splits["valid"].data["date"].unique().tolist()))
        test_dates = sorted(set(splits["test"].data["date"].unique().tolist()))

        def format_metric_rows(rows: list[dict[str, object]], split_name: str) -> list[dict[str, object]]:
            return [row for row in rows if row["split"] == split_name and row["status"] == "ok"]

        valid_models = format_metric_rows(diagnostics_rows, "valid")
        test_models = format_metric_rows(diagnostics_rows, "test")

        def best_by_corr(rows: list[dict[str, object]]) -> dict[str, object] | None:
            if not rows:
                return None
            return sorted(rows, key=lambda r: r["pearson_corr"], reverse=True)[0]

        best_valid_model = best_by_corr(valid_models)
        best_group = None
        if ablation_rows:
            best_group = sorted(ablation_rows, key=lambda r: r["valid_corr"], reverse=True)[0]

        lgbm_valid = [row for row in param_rows if row["split"] == "valid" and row["param_group"] == "baseline_lgbm"]
        lgbm_valid = lgbm_valid[0] if lgbm_valid else None

        failures_text = "\n".join(f"- {item}" for item in self.failures) or "- none"
        feature_count = self.run_stats.get("feature_count", "n/a")
        valid_diag_rows = [row for row in diagnostics_rows if row["split"] == "valid" and row["status"] == "ok"]
        test_diag_rows = [row for row in diagnostics_rows if row["split"] == "test" and row["status"] == "ok"]
        best_valid_ensemble_test = next(
            (row for row in test_diag_rows if row["model"] == "ensemble_best_valid"),
            None,
        )
        fixed_ensemble_valid = next(
            (row for row in valid_diag_rows if row["model"] == "ensemble_fixed_0.8_lgbm_0.2_ridge"),
            None,
        )
        fixed_ensemble_test = next(
            (row for row in test_diag_rows if row["model"] == "ensemble_fixed_0.8_lgbm_0.2_ridge"),
            None,
        )
        ridge_valid = next((row for row in valid_diag_rows if row["model"] == "ridge"), None)
        ridge_test = next((row for row in test_diag_rows if row["model"] == "ridge"), None)
        baseline_lgbm_valid = next((row for row in valid_diag_rows if row["model"] == "baseline_lgbm"), None)
        baseline_lgbm_test = next((row for row in test_diag_rows if row["model"] == "baseline_lgbm"), None)
        param_table = self._markdown_table(
            param_rows,
            ["param_group", "split", "pearson_corr", "r2", "mse", "status"],
        )
        ablation_table = self._markdown_table(
            ablation_rows,
            ["group_name", "num_features", "valid_corr", "test_corr", "valid_mse", "test_mse"],
        )
        top_importance_text = self._top_importance_markdown()
        content = f"""# Exp 002 - Feature Validation & Model Diagnosis

## Run Summary
- run_mode: {self.cfg.mode}
- total_seconds: {self.run_stats.get('total_seconds', 'n/a')}
- data_dir: {self.cfg.data_dir}
- feature_count: {feature_count}

## Background
Stage 2A focuses on validating which feature groups help and diagnosing why LightGBM underperforms Ridge.

## Time Split
- Train: {split_ranges['train'][0]} ~ {split_ranges['train'][1]}
- Valid: {split_ranges['valid'][0]} ~ {split_ranges['valid'][1]}
- Local Test: {split_ranges['test'][0]} ~ {split_ranges['test'][1]}

## Dates Used
- train_dates: {train_dates[:5]} ... total={len(train_dates)}
- valid_dates: {valid_dates[:5]} ... total={len(valid_dates)}
- test_dates: {test_dates[:5]} ... total={len(test_dates)}

## Prediction Diagnostics Summary
- output: outputs/prediction_diagnostics.csv
- best_valid_model: {best_valid_model['model'] if best_valid_model else 'n/a'}
- best_valid_corr: {best_valid_model['pearson_corr'] if best_valid_model else 'n/a'}
- ridge_valid_corr: {ridge_valid['pearson_corr'] if ridge_valid else 'n/a'}
- ridge_test_corr: {ridge_test['pearson_corr'] if ridge_test else 'n/a'}
- baseline_lgbm_valid_corr: {baseline_lgbm_valid['pearson_corr'] if baseline_lgbm_valid else 'n/a'}
- baseline_lgbm_test_corr: {baseline_lgbm_test['pearson_corr'] if baseline_lgbm_test else 'n/a'}

## Ensemble Weight Scan
- output: outputs/ensemble_weight_scan.csv
- best_valid_w: {best_valid_w if best_valid_w is not None else 'n/a'}
- best_valid_corr: {best_valid_metrics['pearson_corr'] if best_valid_metrics else 'n/a'}
- best_valid_test_corr: {best_valid_ensemble_test['pearson_corr'] if best_valid_ensemble_test else 'n/a'}
- fixed_valid_corr: {fixed_ensemble_valid['pearson_corr'] if fixed_ensemble_valid else 'n/a'}
- fixed_test_corr: {fixed_ensemble_test['pearson_corr'] if fixed_ensemble_test else 'n/a'}

## LightGBM Param Scan
- output: outputs/lgbm_param_scan.csv
- baseline_valid_corr: {lgbm_valid['pearson_corr'] if lgbm_valid else 'n/a'}

{param_table}

## Feature Group Ablation (Ridge)
- output: outputs/feature_group_ablation.csv
- best_group: {best_group['group_name'] if best_group else 'n/a'}
- best_group_valid_corr: {best_group['valid_corr'] if best_group else 'n/a'}

{ablation_table}

## LightGBM Feature Importance
- outputs/feature_importance_lgbm_baseline_lgbm.csv
- outputs/feature_importance_lgbm_lgbm_regularized.csv
- outputs/feature_importance_lgbm_lgbm_small.csv

{top_importance_text}

## Conclusion
- current_most_reliable_model: {best_valid_model['model'] if best_valid_model else 'n/a'}
- most_effective_feature_group: {best_group['group_name'] if best_group else 'n/a'}
- possible_lgbm_vs_ridge_gap: regularized/small LGBM improves over baseline but still trails Ridge and best ensemble
- stage2b_priority: start from all_without_rolling_ewm, then selectively reintroduce useful rolling/ewm or enhance book/trade/order-flow families based on ablation

## Failures / Warnings
{failures_text}

## Next Step: Stage 2B
Use 2A results to decide which feature family to enhance first.
""".strip()
        self.experiment_path.write_text(content, encoding="utf-8")
        log.inf(f"Wrote experiment record to {self.experiment_path}")

    @staticmethod
    def _markdown_table(rows: list[dict[str, object]], columns: list[str]) -> str:
        if not rows:
            return "- unavailable"
        lines = [
            "| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |",
        ]
        for row in rows:
            values = []
            for col in columns:
                value = row.get(col, "")
                if isinstance(value, float):
                    values.append(f"{value:.8g}")
                else:
                    values.append(str(value))
            lines.append("| " + " | ".join(values) + " |")
        return "\n".join(lines)

    def _top_importance_markdown(self) -> str:
        sections: list[str] = []
        for group_name in ["baseline_lgbm", "lgbm_regularized", "lgbm_small"]:
            path = self.output_dir / f"feature_importance_lgbm_{group_name}.csv"
            if not path.exists():
                sections.append(f"### {group_name}\n- unavailable")
                continue
            try:
                df = pd.read_csv(path).head(30)
            except Exception as exc:
                sections.append(f"### {group_name}\n- failed to read: {exc}")
                continue
            rows = df[["feature", "importance_gain", "importance_split"]].to_dict("records")
            sections.append(f"### {group_name}\n{self._markdown_table(rows, ['feature', 'importance_gain', 'importance_split'])}")
        return "\n\n".join(sections)


def main() -> None:
    runner = Stage2AValidator()
    runner.run()


if __name__ == "__main__":
    main()
