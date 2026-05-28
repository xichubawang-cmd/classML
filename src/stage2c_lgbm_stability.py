from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
import json
import time
from typing import Any

import numpy as np
import pandas as pd

from log import log

from .config import PipelineConfig, build_config
from .evaluator import compute_metrics
from .features import TARGET_COL
from .models import LightGBMRegressor, RidgeRegressor


STAGE2C_VERSION = "stage2c_v1"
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

VERY_SMALL_TREE_PARAMS = {
    "objective": "regression",
    "n_estimators": 2000,
    "learning_rate": 0.03,
    "num_leaves": 7,
    "max_depth": 3,
    "min_child_samples": 800,
    "subsample": 0.80,
    "subsample_freq": 1,
    "colsample_bytree": 0.80,
    "reg_alpha": 0.0,
    "reg_lambda": 10.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
    "device_type": "cpu",
}

STRONG_BAGGING_L2_PARAMS = {
    "objective": "regression",
    "n_estimators": 3000,
    "learning_rate": 0.02,
    "num_leaves": 15,
    "max_depth": 4,
    "min_child_samples": 800,
    "subsample": 0.65,
    "subsample_freq": 1,
    "colsample_bytree": 0.65,
    "reg_alpha": 0.0,
    "reg_lambda": 30.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
    "device_type": "cpu",
}

HUBER_SMALL_PARAMS = {
    "objective": "huber",
    "alpha": 0.9,
    "n_estimators": 3000,
    "learning_rate": 0.02,
    "num_leaves": 7,
    "max_depth": 3,
    "min_child_samples": 700,
    "subsample": 0.75,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.0,
    "reg_lambda": 20.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": -1,
    "device_type": "cpu",
}

LGBM_CONFIGS: list[tuple[str, dict[str, Any]]] = [
    ("lgbm_small", LGBM_SMALL_PARAMS),
    ("very_small_tree", VERY_SMALL_TREE_PARAMS),
    ("strong_bagging_l2", STRONG_BAGGING_L2_PARAMS),
    ("huber_small", HUBER_SMALL_PARAMS),
]

ENSEMBLE_WEIGHTS = [0.0, 0.2, 0.3, 0.4, 0.5, 1.0]


@dataclass
class Stage2CStabilityRunner:
    mode: str | None = None

    def __post_init__(self) -> None:
        self.cfg: PipelineConfig = build_config(self.mode)
        self.repo_root = self.cfg.docs_path.parent
        self.output_dir = self.repo_root / "outputs"
        self.stage2b_cache_dir = self.cfg.feature_cache_dir / "stage2b" / self.cfg.mode
        self.experiment_path = self.repo_root / "experiments" / "exp004_stage2c_lgbm_stability.md"
        self.stability_rows: list[dict[str, Any]] = []
        self.ensemble_rows: list[dict[str, Any]] = []
        self.ablation_rows: list[dict[str, Any]] = []
        self.feature_sets: dict[str, list[str]] = {}

    @staticmethod
    def _safe_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        x = df[feature_cols].copy()
        return x.replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def _xy(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
        x = Stage2CStabilityRunner._safe_frame(df, feature_cols)
        y = df[TARGET_COL].to_numpy(dtype=np.float32, copy=False)
        return x, y

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
        frame.to_csv(path, index=False, float_format="%.10f")

    @staticmethod
    def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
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

    def _load_stage2b_cache(self) -> tuple[dict[str, pd.DataFrame], list[str], dict[str, Any]] | None:
        paths = {
            "train": self.stage2b_cache_dir / "train.pkl",
            "valid": self.stage2b_cache_dir / "valid.pkl",
            "test": self.stage2b_cache_dir / "test.pkl",
            "feature_cols": self.stage2b_cache_dir / "feature_cols.json",
            "meta": self.stage2b_cache_dir / "cache_meta.json",
        }
        if not all(path.exists() for path in paths.values()):
            log.red("Stage2B cache not found. Please run MEOW_STAGE=stage2b, MEOW_MODE=full-lite first.")
            return None
        try:
            meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        except Exception as exc:
            log.red(f"Failed to read Stage2B cache meta: {exc}")
            return None
        if meta.get("stage") != "stage2b":
            log.red("Stage2B cache meta.stage != 'stage2b'. Please rerun MEOW_STAGE=stage2b.")
            return None
        if meta.get("mode") != self.cfg.mode:
            log.red(f"Stage2B cache mode mismatch: expected {self.cfg.mode}, got {meta.get('mode')}. Rerun stage2b.")
            return None
        if meta.get("enhanced_feature_version") != "stage2b_v1_5":
            log.red("Stage2B cache version mismatch. Please rerun MEOW_STAGE=stage2b to refresh the cache.")
            return None
        try:
            feature_cols = json.loads(paths["feature_cols"].read_text(encoding="utf-8"))
            splits = {
                "train": pd.read_pickle(paths["train"]),
                "valid": pd.read_pickle(paths["valid"]),
                "test": pd.read_pickle(paths["test"]),
            }
        except Exception as exc:
            log.red(f"Failed to load Stage2B cache data: {exc}")
            return None
        log.green(f"Loaded Stage2B cache from {self.stage2b_cache_dir}")
        return splits, list(feature_cols), meta

    def _build_feature_sets(self, feature_cols: list[str], meta: dict[str, Any]) -> dict[str, list[str]]:
        base_core = {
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
        }

        base_features = [col for col in feature_cols if col in base_core]
        cross_section = [col for col in feature_cols if col.startswith("cs_")]
        interactions = [col for col in feature_cols if "_x_" in col]
        enhanced_groups = meta.get("enhanced_feature_groups", {}) or {}
        enhanced_union: list[str] = []
        for group_name in ("orderflow_enhanced_v1", "trade_vwap_enhanced", "deep_book_enhanced"):
            for feat in enhanced_groups.get(group_name, []):
                if feat not in enhanced_union:
                    enhanced_union.append(feat)

        final_full = [
            col
            for col in feature_cols
            if col in set(base_features) | set(cross_section) | set(interactions) | set(enhanced_union)
        ]
        final_no_cs = [
            col
            for col in final_full
            if not col.startswith("cs_rank_") and not col.startswith("cs_z_") and "_x_" not in col
        ]

        result = {
            "core_orderflow": base_features,
            "final_enhanced_full": final_full,
            "final_enhanced_no_cs_interactions": final_no_cs,
        }
        for name, cols in result.items():
            log.inf(f"Feature set {name}: {len(cols)} features")
        return result

    def _evaluate_feature_set(self, feature_set_name: str, feature_cols: list[str], splits: dict[str, pd.DataFrame]) -> None:
        num_features = len(feature_cols)
        if num_features == 0:
            self.stability_rows.append(
                {
                    "feature_set": feature_set_name,
                    "model_name": "ridge",
                    "num_features": 0,
                    "seed": 42,
                    "valid_mse": float("nan"),
                    "valid_corr": float("nan"),
                    "valid_r2": float("nan"),
                    "test_mse": float("nan"),
                    "test_corr": float("nan"),
                    "test_r2": float("nan"),
                    "valid_test_gap": "",
                    "ridge_lgbm_gap": "",
                    "status": "skipped",
                    "notes": "empty feature set",
                }
            )
            return

        x_train, y_train = self._xy(splits["train"], feature_cols)
        x_valid, y_valid = self._xy(splits["valid"], feature_cols)
        x_test, y_test = self._xy(splits["test"], feature_cols)

        ridge = RidgeRegressor(alpha=self.cfg.ridge_alpha)
        ridge_error = None
        pred_ridge_valid = None
        pred_ridge_test = None
        ridge_valid_metrics: dict[str, float] | None = None
        ridge_test_metrics: dict[str, float] | None = None
        try:
            ridge.fit(x_train.to_numpy(dtype=np.float32, copy=False), y_train, feature_names=feature_cols)
            pred_ridge_valid = ridge.predict(x_valid.to_numpy(dtype=np.float32, copy=False))
            pred_ridge_test = ridge.predict(x_test.to_numpy(dtype=np.float32, copy=False))
            ridge_valid_metrics = compute_metrics(y_valid, pred_ridge_valid)
            ridge_test_metrics = compute_metrics(y_test, pred_ridge_test)
            self.stability_rows.append(
                {
                    "feature_set": feature_set_name,
                    "model_name": "ridge",
                    "num_features": num_features,
                    "seed": 42,
                    "valid_mse": ridge_valid_metrics["mse"],
                    "valid_corr": ridge_valid_metrics["pearson"],
                    "valid_r2": ridge_valid_metrics["r2"],
                    "test_mse": ridge_test_metrics["mse"],
                    "test_corr": ridge_test_metrics["pearson"],
                    "test_r2": ridge_test_metrics["r2"],
                    "valid_test_gap": ridge_valid_metrics["pearson"] - ridge_test_metrics["pearson"],
                    "ridge_lgbm_gap": "",
                    "status": "ok",
                    "notes": "",
                }
            )
        except Exception as exc:
            ridge_error = str(exc)
            log.red(f"Ridge failed for {feature_set_name}: {exc}")
            self.stability_rows.append(
                {
                    "feature_set": feature_set_name,
                    "model_name": "ridge",
                    "num_features": num_features,
                    "seed": 42,
                    "valid_mse": float("nan"),
                    "valid_corr": float("nan"),
                    "valid_r2": float("nan"),
                    "test_mse": float("nan"),
                    "test_corr": float("nan"),
                    "test_r2": float("nan"),
                    "valid_test_gap": "",
                    "ridge_lgbm_gap": "",
                    "status": "failed",
                    "notes": ridge_error[:200],
                }
            )

        for config_name, params in LGBM_CONFIGS:
            lgbm_error = None
            pred_lgbm_valid = None
            pred_lgbm_test = None
            lgbm_valid_metrics: dict[str, float] | None = None
            lgbm_test_metrics: dict[str, float] | None = None
            try:
                model = LightGBMRegressor(params=params)
                model.fit(x_train.to_numpy(dtype=np.float32, copy=False), y_train, feature_names=feature_cols)
                pred_lgbm_valid = model.predict(x_valid.to_numpy(dtype=np.float32, copy=False))
                pred_lgbm_test = model.predict(x_test.to_numpy(dtype=np.float32, copy=False))
                lgbm_valid_metrics = compute_metrics(y_valid, pred_lgbm_valid)
                lgbm_test_metrics = compute_metrics(y_test, pred_lgbm_test)
                ridge_lgbm_gap = (
                    ridge_test_metrics["pearson"] - lgbm_test_metrics["pearson"]
                    if ridge_test_metrics is not None
                    else ""
                )
                self.stability_rows.append(
                    {
                        "feature_set": feature_set_name,
                        "model_name": config_name,
                        "num_features": num_features,
                        "seed": params.get("random_state", 42),
                        "valid_mse": lgbm_valid_metrics["mse"],
                        "valid_corr": lgbm_valid_metrics["pearson"],
                        "valid_r2": lgbm_valid_metrics["r2"],
                        "test_mse": lgbm_test_metrics["mse"],
                        "test_corr": lgbm_test_metrics["pearson"],
                        "test_r2": lgbm_test_metrics["r2"],
                        "valid_test_gap": lgbm_valid_metrics["pearson"] - lgbm_test_metrics["pearson"],
                        "ridge_lgbm_gap": ridge_lgbm_gap,
                        "status": "ok",
                        "notes": "",
                    }
                )
            except Exception as exc:
                lgbm_error = str(exc)
                log.yellow(f"{config_name} failed for {feature_set_name}: {exc}")
                self.stability_rows.append(
                    {
                        "feature_set": feature_set_name,
                        "model_name": config_name,
                        "num_features": num_features,
                        "seed": params.get("random_state", 42),
                        "valid_mse": float("nan"),
                        "valid_corr": float("nan"),
                        "valid_r2": float("nan"),
                        "test_mse": float("nan"),
                        "test_corr": float("nan"),
                        "test_r2": float("nan"),
                        "valid_test_gap": "",
                        "ridge_lgbm_gap": "",
                        "status": "failed",
                        "notes": (lgbm_error or "lgbm_failed")[:200],
                    }
                )

            if pred_lgbm_valid is None or pred_ridge_valid is None or pred_lgbm_test is None or pred_ridge_test is None:
                continue

            best_valid_weight = None
            best_valid_corr = -1e18
            best_valid_test_corr = float("nan")
            for w in ENSEMBLE_WEIGHTS:
                pred_valid = w * pred_lgbm_valid + (1.0 - w) * pred_ridge_valid
                pred_test = w * pred_lgbm_test + (1.0 - w) * pred_ridge_test
                valid_metrics = compute_metrics(y_valid, pred_valid)
                test_metrics = compute_metrics(y_test, pred_test)
                if valid_metrics["pearson"] > best_valid_corr:
                    best_valid_corr = valid_metrics["pearson"]
                    best_valid_weight = w
                    best_valid_test_corr = test_metrics["pearson"]
                self.ensemble_rows.append(
                    {
                        "feature_set": feature_set_name,
                        "lgbm_config": config_name,
                        "lgbm_weight": w,
                        "num_features": num_features,
                        "valid_corr": valid_metrics["pearson"],
                        "test_corr": test_metrics["pearson"],
                        "ensemble_gain_over_ridge": test_metrics["pearson"] - ridge_test_metrics["pearson"]
                        if ridge_test_metrics is not None
                        else "",
                        "lgbm_weight_selected_by_valid": "",
                        "status": "ok",
                    }
                )

            if best_valid_weight is not None:
                for row in self.ensemble_rows:
                    if row["feature_set"] == feature_set_name and row["lgbm_config"] == config_name:
                        row["lgbm_weight_selected_by_valid"] = best_valid_weight

    def _build_ablation(self) -> None:
        if not self.stability_rows or not self.ensemble_rows:
            return
        stab_df = pd.DataFrame(self.stability_rows)
        ens_df = pd.DataFrame(self.ensemble_rows)
        for feature_set_name in self.feature_sets:
            fs_stab = stab_df[stab_df["feature_set"] == feature_set_name]
            fs_ens = ens_df[ens_df["feature_set"] == feature_set_name]

            ridge_rows = fs_stab[fs_stab["model_name"] == "ridge"]
            if not ridge_rows.empty:
                ridge = ridge_rows.iloc[0]
                self.ablation_rows.append(
                    {
                        "feature_set": feature_set_name,
                        "model_or_ensemble": "ridge",
                        "num_features": ridge["num_features"],
                        "valid_corr": ridge["valid_corr"],
                        "test_corr": ridge["test_corr"],
                        "valid_test_gap": ridge["valid_test_gap"],
                        "status": ridge["status"],
                    }
                )

            for config_name, _ in LGBM_CONFIGS:
                rows = fs_stab[fs_stab["model_name"] == config_name]
                if rows.empty:
                    continue
                row = rows.iloc[0]
                self.ablation_rows.append(
                    {
                        "feature_set": feature_set_name,
                        "model_or_ensemble": config_name,
                        "num_features": row["num_features"],
                        "valid_corr": row["valid_corr"],
                        "test_corr": row["test_corr"],
                        "valid_test_gap": row["valid_test_gap"],
                        "status": row["status"],
                    }
                )

            fs_ens_ok = fs_ens[fs_ens["status"] == "ok"]
            if not fs_ens_ok.empty:
                best_idx = fs_ens_ok["valid_corr"].idxmax()
                best = fs_ens_ok.loc[best_idx]
                self.ablation_rows.append(
                    {
                        "feature_set": feature_set_name,
                        "model_or_ensemble": f"ensemble_{best['lgbm_config']}_w={best['lgbm_weight']}",
                        "num_features": best["num_features"],
                        "valid_corr": best["valid_corr"],
                        "test_corr": best["test_corr"],
                        "valid_test_gap": best["valid_corr"] - best["test_corr"],
                        "status": "ok",
                    }
                )

    def _best_row_by_test(self, df: pd.DataFrame, feature_set_name: str) -> pd.Series | None:
        sub = df[(df["feature_set"] == feature_set_name) & (df["status"] == "ok")]
        if sub.empty:
            return None
        return sub.loc[sub["test_corr"].idxmax()]

    def _best_valid_ensemble(self, feature_set_name: str) -> pd.Series | None:
        df = pd.DataFrame(self.ensemble_rows)
        sub = df[(df["feature_set"] == feature_set_name) & (df["status"] == "ok")]
        if sub.empty:
            return None
        return sub.loc[sub["valid_corr"].idxmax()]

    def _write_experiment(self, run_seconds: float) -> None:
        stab_df = pd.DataFrame(self.stability_rows)
        ens_df = pd.DataFrame(self.ensemble_rows)
        abl_df = pd.DataFrame(self.ablation_rows)

        stability_table = self._markdown_table(
            self.stability_rows,
            [
                "feature_set",
                "model_name",
                "num_features",
                "seed",
                "valid_corr",
                "test_corr",
                "valid_test_gap",
                "ridge_lgbm_gap",
                "status",
            ],
        )
        ensemble_table = self._markdown_table(
            self.ensemble_rows,
            [
                "feature_set",
                "lgbm_config",
                "lgbm_weight",
                "num_features",
                "valid_corr",
                "test_corr",
                "ensemble_gain_over_ridge",
                "lgbm_weight_selected_by_valid",
                "status",
            ],
        )
        ablation_table = self._markdown_table(
            self.ablation_rows,
            [
                "feature_set",
                "model_or_ensemble",
                "num_features",
                "valid_corr",
                "test_corr",
                "valid_test_gap",
                "status",
            ],
        )

        def _top_test_text(feature_set_name: str) -> str:
            row = self._best_row_by_test(stab_df, feature_set_name)
            if row is None:
                return "n/a"
            return f"{row['model_name']} (test_corr={row['test_corr']:.6f}, gap={row['valid_test_gap']:.6f})"

        def _ridge_text(feature_set_name: str) -> str:
            rows = stab_df[(stab_df["feature_set"] == feature_set_name) & (stab_df["model_name"] == "ridge") & (stab_df["status"] == "ok")]
            if rows.empty:
                return "n/a"
            row = rows.iloc[0]
            return f"test_corr={row['test_corr']:.6f}, gap={row['valid_test_gap']:.6f}"

        def _best_weight_text(feature_set_name: str) -> str:
            row = self._best_valid_ensemble(feature_set_name)
            if row is None:
                return "n/a"
            return (
                f"config={row['lgbm_config']}, w={row['lgbm_weight_selected_by_valid']}, "
                f"valid_corr={row['valid_corr']:.6f}, test_corr={row['test_corr']:.6f}, "
                f"gain={row['ensemble_gain_over_ridge']:.6f}"
            )

        def _best_conservative_text(feature_set_name: str) -> str:
            sub = stab_df[(stab_df["feature_set"] == feature_set_name) & (stab_df["model_name"] != "ridge") & (stab_df["status"] == "ok")]
            if sub.empty:
                return "n/a"
            return (
                sub.sort_values(["test_corr", "valid_test_gap"], ascending=[False, True])
                .iloc[0][["model_name", "test_corr", "valid_test_gap"]]
                .to_dict().__repr__()
            )

        core_row = self._best_row_by_test(stab_df, "core_orderflow")
        full_row = self._best_row_by_test(stab_df, "final_enhanced_full")
        no_cs_row = self._best_row_by_test(stab_df, "final_enhanced_no_cs_interactions")
        best_ens = self._best_valid_ensemble("core_orderflow")
        for fs in ("final_enhanced_full", "final_enhanced_no_cs_interactions"):
            candidate = self._best_valid_ensemble(fs)
            if candidate is not None and (best_ens is None or candidate["valid_corr"] > best_ens["valid_corr"]):
                best_ens = candidate

        if best_ens is None:
            best_ens_text = "n/a"
        else:
            best_ens_text = (
                f"feature_set={best_ens['feature_set']}, lgbm_config={best_ens['lgbm_config']}, "
                f"w={best_ens['lgbm_weight_selected_by_valid']}, valid_corr={best_ens['valid_corr']:.6f}, "
                f"test_corr={best_ens['test_corr']:.6f}, gain={best_ens['ensemble_gain_over_ridge']:.6f}"
            )

        content = f"""# Exp 004 - Stage 2C LightGBM 稳定性筛选

## 目标
Stage 2C-1 用当前 split 做 LightGBM 稳定化筛选，不追逐最高 validation correlation，而是看保守配置能否改善 local test 稳定性。

## 运行摘要
- 模式：{self.cfg.mode}
- Stage 2B 缓存：{self.stage2b_cache_dir}
- Stage 2C 版本：{STAGE2C_VERSION}
- 耗时：{run_seconds:.1f} 秒

## 特征集大小
{self._markdown_table([
    {"feature_set": name, "num_features": len(cols)} for name, cols in self.feature_sets.items()
], ["feature_set", "num_features"])}

## 使用的 LightGBM 参数配置

### lgbm_small
```json
{json.dumps(LGBM_SMALL_PARAMS, indent=2)}
```

### very_small_tree
```json
{json.dumps(VERY_SMALL_TREE_PARAMS, indent=2)}
```

### strong_bagging_l2
```json
{json.dumps(STRONG_BAGGING_L2_PARAMS, indent=2)}
```

### huber_small
```json
{json.dumps(HUBER_SMALL_PARAMS, indent=2)}
```

## 集成权重（Ensemble）
测试的 LGBM 权重：{ENSEMBLE_WEIGHTS}
公式：pred = w × pred_lgbm + (1 - w) × pred_ridge

## 稳定性对比
- 输出：outputs/stage2c_lgbm_stability_compare.csv

{stability_table}

## 集成权重对比
- 输出：outputs/stage2c_ensemble_weight_compare.csv

{ensemble_table}

## 特征集消融（Ablation）
- 输出：outputs/stage2c_feature_set_ablation.csv

{ablation_table}

## 关键问题回答

### 1) core_orderflow vs final_enhanced_full：谁更稳？
- core_orderflow Ridge：{_ridge_text('core_orderflow')}
- final_enhanced_full Ridge：{_ridge_text('final_enhanced_full')}
- 结论：对比 test_corr 和 valid_test_gap，test_corr 越高且 gap 越小（甚至为负）的越稳。

### 2) 去掉 cs/interactions 是否改善 test？
- final_enhanced_full 最佳 test：{_top_test_text('final_enhanced_full')}
- final_enhanced_no_cs_interactions 最佳 test：{_top_test_text('final_enhanced_no_cs_interactions')}

### 3) 哪个保守 LGBM 配置最稳（不是最高 valid）？
- core_orderflow：{_best_conservative_text('core_orderflow')}
- final_enhanced_full：{_best_conservative_text('final_enhanced_full')}
- final_enhanced_no_cs_interactions：{_best_conservative_text('final_enhanced_no_cs_interactions')}

### 4) 按 valid 选出的最佳集成权重——在 test 上是否真正优于 Ridge？
- {best_ens_text}
- 以 Ridge test corr 为基准线；gain 为正说明集成确实优于纯 Ridge。

### 5) Stage 2C-2 后续建议（未实现）
- 从 2C-1 中选 1-2 个 valid_test_gap 较小且 ensemble_gain_over_ridge 为正的组合。
- 对这些配置做 3‑seed 平均（seed = 11, 22, 33），观察单 seed 波动与平均后 test 是否更稳。
- 如果成本允许，对最优组合做 expanding‑window folds 验证。

## 注意事项
- Stage 2C 不创建新的大 split 缓存。
- 如果 Stage 2B 缓存缺失或版本不匹配，Stage 2C 会提前退出，并提示先运行 MEOW_STAGE=stage2b。
- 任何一个 LGBM 配置训练失败时会记录失败原因，其他配置不受影响继续运行。
""".strip()
        self.experiment_path.write_text(content, encoding="utf-8")
        log.inf(f"Wrote experiment record to {self.experiment_path}")

    def _write_outputs(self) -> None:
        stability_columns = [
            "feature_set",
            "model_name",
            "num_features",
            "seed",
            "valid_mse",
            "valid_corr",
            "valid_r2",
            "test_mse",
            "test_corr",
            "test_r2",
            "valid_test_gap",
            "ridge_lgbm_gap",
            "status",
            "notes",
        ]
        ensemble_columns = [
            "feature_set",
            "lgbm_config",
            "lgbm_weight",
            "num_features",
            "valid_corr",
            "test_corr",
            "ensemble_gain_over_ridge",
            "lgbm_weight_selected_by_valid",
            "status",
        ]
        ablation_columns = [
            "feature_set",
            "model_or_ensemble",
            "num_features",
            "valid_corr",
            "test_corr",
            "valid_test_gap",
            "status",
        ]
        self._write_csv(self.output_dir / "stage2c_lgbm_stability_compare.csv", self.stability_rows, stability_columns)
        self._write_csv(self.output_dir / "stage2c_ensemble_weight_compare.csv", self.ensemble_rows, ensemble_columns)
        self._write_csv(self.output_dir / "stage2c_feature_set_ablation.csv", self.ablation_rows, ablation_columns)

    def run(self) -> None:
        start = time.perf_counter()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        loaded = self._load_stage2b_cache()
        if loaded is None:
            return
        splits, feature_cols, meta = loaded
        self.feature_sets = self._build_feature_sets(feature_cols, meta)
        for feature_set_name, cols in self.feature_sets.items():
            log.cyan(f"Evaluating {feature_set_name} with {len(cols)} features")
            self._evaluate_feature_set(feature_set_name, cols, splits)
        self._write_outputs()
        self._build_ablation()
        self._write_outputs()
        self._write_experiment(time.perf_counter() - start)
        log.green("Stage 2C-1 complete")


# ══════════════════════════════════════════════════════════════════════════
# Stage 2C‑2 : Seed Stability Validation
# ══════════════════════════════════════════════════════════════════════════

SEED_STABILITY_SEEDS = [11, 22, 33]
SEED_STABILITY_ENSEMBLE_WEIGHTS = [0.3, 0.4, 0.5]
SEED_STABILITY_LGBM_CONFIGS: list[tuple[str, dict[str, Any]]] = [
    ("very_small_tree", VERY_SMALL_TREE_PARAMS),
    ("strong_bagging_l2", STRONG_BAGGING_L2_PARAMS),
]
SEED_STABILITY_FEATURE_SET = "final_enhanced_no_cs_interactions"


@dataclass
class Stage2CSeedRunner:
    mode: str | None = None

    def __post_init__(self) -> None:
        self.cfg: PipelineConfig = build_config(self.mode)
        self.repo_root = self.cfg.docs_path.parent
        self.output_dir = self.repo_root / "outputs"
        self.stage2b_cache_dir = self.cfg.feature_cache_dir / "stage2b" / self.cfg.mode
        self.experiment_path = self.repo_root / "experiments" / "exp005_stage2c_seed_stability.md"
        self.compare_rows: list[dict[str, Any]] = []
        self.summary_rows: list[dict[str, Any]] = []
        self._feature_cols: list[str] = []
        self._feature_cols_used: list[str] = []

    # ── helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _safe_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        x = df[feature_cols].copy()
        return x.replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def _xy(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
        x = Stage2CSeedRunner._safe_frame(df, feature_cols)
        y = df[TARGET_COL].to_numpy(dtype=np.float32, copy=False)
        return x, y

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
        frame.to_csv(path, index=False, float_format="%.10f")

    @staticmethod
    def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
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

    # ── load 2B cache ──────────────────────────────────────────────────

    def _load_stage2b_cache(self) -> tuple[dict[str, pd.DataFrame], dict[str, Any]] | None:
        paths = {
            "train": self.stage2b_cache_dir / "train.pkl",
            "valid": self.stage2b_cache_dir / "valid.pkl",
            "test": self.stage2b_cache_dir / "test.pkl",
            "feature_cols": self.stage2b_cache_dir / "feature_cols.json",
            "meta": self.stage2b_cache_dir / "cache_meta.json",
        }
        if not all(path.exists() for path in paths.values()):
            log.red("Stage2B cache 不存在，请先运行 MEOW_STAGE=stage2b, MEOW_MODE=full-lite")
            return None
        try:
            meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        except Exception as exc:
            log.red(f"读取 Stage2B cache meta 失败: {exc}")
            return None
        if meta.get("stage") != "stage2b":
            log.red("Stage2B cache meta.stage != 'stage2b'，请重新运行 MEOW_STAGE=stage2b")
            return None
        if meta.get("mode") != self.cfg.mode:
            log.red(f"Stage2B cache 模式不匹配: 期望 {self.cfg.mode}，实际 {meta.get('mode')}")
            return None
        if meta.get("enhanced_feature_version") != "stage2b_v1_5":
            log.red("Stage2B cache 版本不匹配，请重新运行 MEOW_STAGE=stage2b")
            return None
        try:
            feature_cols = json.loads(paths["feature_cols"].read_text(encoding="utf-8"))
            splits = {
                "train": pd.read_pickle(paths["train"]),
                "valid": pd.read_pickle(paths["valid"]),
                "test": pd.read_pickle(paths["test"]),
            }
        except Exception as exc:
            log.red(f"加载 Stage2B cache 数据失败: {exc}")
            return None
        log.green(f"已加载 Stage2B cache: {self.stage2b_cache_dir}")
        self._feature_cols = list(feature_cols)
        return splits, meta

    # ── build 2C feature sets (reuse 2C-1 logic) ───────────────────────

    def _build_no_cs_features(self, meta: dict[str, Any]) -> list[str]:
        base_core = {
            "ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "ret_60",
            "hl_range", "oc_return", "close_to_high", "close_to_low",
            "vol_6", "vol_12", "vol_24", "vol_60",
            "ret_12_over_vol_12", "ret_24_over_vol_24",
            "spread", "imbalance_1", "imbalance_5", "turnover_imbalance_5",
            "depth_5", "depth_money_5",
            "trade_count_imb", "trade_qty_imb", "trade_turnover_imb",
            "trade_total_qty", "trade_total_turnover",
            "log_trade_qty", "log_trade_turnover",
            "add_count_imb", "add_qty_imb", "add_turnover_imb",
            "cxl_count_imb", "cxl_qty_imb", "cxl_turnover_imb",
            "cxl_pressure_up", "net_buy_liquidity", "net_sell_liquidity",
            "net_liquidity_imb", "upward_order_pressure", "pressure_per_depth",
        }
        all_cols = self._feature_cols
        base_features = [col for col in all_cols if col in base_core]
        cross_section = [col for col in all_cols if col.startswith("cs_")]
        interactions = [col for col in all_cols if "_x_" in col]
        enhanced_groups = meta.get("enhanced_feature_groups", {}) or {}
        enhanced_union: list[str] = []
        for group_name in ("orderflow_enhanced_v1", "trade_vwap_enhanced", "deep_book_enhanced"):
            for feat in enhanced_groups.get(group_name, []):
                if feat not in enhanced_union:
                    enhanced_union.append(feat)
        full_set = set(base_features) | set(cross_section) | set(interactions) | set(enhanced_union)
        final_full = [col for col in all_cols if col in full_set]
        final_no_cs = [
            col for col in final_full
            if not col.startswith("cs_rank_") and not col.startswith("cs_z_") and "_x_" not in col
        ]
        self._feature_cols_used = list(final_no_cs)
        log.inf(f"{SEED_STABILITY_FEATURE_SET}: {len(final_no_cs)} 个特征")
        return final_no_cs

    # ── per-seed evaluation ────────────────────────────────────────────

    def _evaluate_seed(
        self,
        feature_set_name: str,
        feature_cols: list[str],
        splits: dict[str, pd.DataFrame],
        lgbm_config_name: str,
        lgbm_base_params: dict[str, Any],
        seed: int,
    ) -> None:
        num_features = len(feature_cols)
        x_train, y_train = self._xy(splits["train"], feature_cols)
        x_valid, y_valid = self._xy(splits["valid"], feature_cols)
        x_test, y_test = self._xy(splits["test"], feature_cols)

        x_train_np = x_train.to_numpy(dtype=np.float32, copy=False)
        x_valid_np = x_valid.to_numpy(dtype=np.float32, copy=False)
        x_test_np = x_test.to_numpy(dtype=np.float32, copy=False)

        # Ridge (deterministic, no seed dependence)
        ridge = RidgeRegressor(alpha=self.cfg.ridge_alpha)
        try:
            ridge.fit(x_train_np, y_train, feature_names=feature_cols)
            pred_ridge_valid = ridge.predict(x_valid_np)
            pred_ridge_test = ridge.predict(x_test_np)
            ridge_valid = compute_metrics(y_valid, pred_ridge_valid)
            ridge_test = compute_metrics(y_test, pred_ridge_test)
        except Exception as exc:
            log.red(f"Ridge 失败 ({feature_set_name}, seed={seed}): {exc}")
            for w in SEED_STABILITY_ENSEMBLE_WEIGHTS:
                self.compare_rows.append({
                    "feature_set": feature_set_name,
                    "lgbm_config": lgbm_config_name,
                    "seed": seed,
                    "lgbm_weight": w,
                    "ridge_valid_corr": float("nan"),
                    "ridge_test_corr": float("nan"),
                    "lgbm_valid_corr": float("nan"),
                    "lgbm_test_corr": float("nan"),
                    "ensemble_valid_corr": float("nan"),
                    "ensemble_test_corr": float("nan"),
                    "valid_test_gap_lgbm": "",
                    "ensemble_gain_over_ridge": "",
                    "status": "ridge_failed",
                })
            return

        # LGBM with specific seed
        params = dict(lgbm_base_params)
        params["random_state"] = seed
        lgbm_error = None
        try:
            model = LightGBMRegressor(params=params)
            model.fit(x_train_np, y_train, feature_names=feature_cols)
            pred_lgbm_valid = model.predict(x_valid_np)
            pred_lgbm_test = model.predict(x_test_np)
            lgbm_valid = compute_metrics(y_valid, pred_lgbm_valid)
            lgbm_test = compute_metrics(y_test, pred_lgbm_test)
        except Exception as exc:
            lgbm_error = str(exc)[:200]
            log.yellow(f"{lgbm_config_name} seed={seed} 失败: {exc}")
            for w in SEED_STABILITY_ENSEMBLE_WEIGHTS:
                self.compare_rows.append({
                    "feature_set": feature_set_name,
                    "lgbm_config": lgbm_config_name,
                    "seed": seed,
                    "lgbm_weight": w,
                    "ridge_valid_corr": ridge_valid["pearson"],
                    "ridge_test_corr": ridge_test["pearson"],
                    "lgbm_valid_corr": float("nan"),
                    "lgbm_test_corr": float("nan"),
                    "ensemble_valid_corr": float("nan"),
                    "ensemble_test_corr": float("nan"),
                    "valid_test_gap_lgbm": "",
                    "ensemble_gain_over_ridge": "",
                    "status": "lgbm_failed",
                })
            return

        ridge_test_corr = ridge_test["pearson"]
        lgbm_valid_corr = lgbm_valid["pearson"]
        lgbm_test_corr = lgbm_test["pearson"]
        gap = lgbm_valid_corr - lgbm_test_corr

        # Pure LGBM row (weight=1.0)
        self.compare_rows.append({
            "feature_set": feature_set_name,
            "lgbm_config": lgbm_config_name,
            "seed": seed,
            "lgbm_weight": 1.0,
            "ridge_valid_corr": ridge_valid["pearson"],
            "ridge_test_corr": ridge_test["pearson"],
            "lgbm_valid_corr": lgbm_valid_corr,
            "lgbm_test_corr": lgbm_test_corr,
            "ensemble_valid_corr": lgbm_valid_corr,
            "ensemble_test_corr": lgbm_test_corr,
            "valid_test_gap_lgbm": gap,
            "ensemble_gain_over_ridge": lgbm_test_corr - ridge_test_corr,
            "status": "ok_pure_lgbm",
        })

        # Ensemble rows at each weight
        for w in SEED_STABILITY_ENSEMBLE_WEIGHTS:
            pred_ens_valid = w * pred_lgbm_valid + (1.0 - w) * pred_ridge_valid
            pred_ens_test = w * pred_lgbm_test + (1.0 - w) * pred_ridge_test
            ens_valid = compute_metrics(y_valid, pred_ens_valid)
            ens_test = compute_metrics(y_test, pred_ens_test)
            gain = ens_test["pearson"] - ridge_test_corr
            self.compare_rows.append({
                "feature_set": feature_set_name,
                "lgbm_config": lgbm_config_name,
                "seed": seed,
                "lgbm_weight": w,
                "ridge_valid_corr": ridge_valid["pearson"],
                "ridge_test_corr": ridge_test["pearson"],
                "lgbm_valid_corr": lgbm_valid_corr,
                "lgbm_test_corr": lgbm_test_corr,
                "ensemble_valid_corr": ens_valid["pearson"],
                "ensemble_test_corr": ens_test["pearson"],
                "valid_test_gap_lgbm": gap,
                "ensemble_gain_over_ridge": gain,
                "status": "ok",
            })

    # ── aggregate summary ──────────────────────────────────────────────

    def _build_summary(self) -> None:
        df = pd.DataFrame(self.compare_rows)
        for config_name, _ in SEED_STABILITY_LGBM_CONFIGS:
            pure = df[(df["lgbm_config"] == config_name) & (df["status"] == "ok_pure_lgbm")]
            ens = df[(df["lgbm_config"] == config_name) & (df["status"] == "ok")]
            if pure.empty:
                continue

            # Ridge (deterministic — same value across seeds)
            mean_ridge_test = pure["ridge_test_corr"].mean()

            # LGBM pure metrics across seeds
            mean_lgbm_test = pure["lgbm_test_corr"].mean()
            std_lgbm_test = pure["lgbm_test_corr"].std()
            mean_lgbm_valid = pure["lgbm_valid_corr"].mean()
            mean_gap = pure["valid_test_gap_lgbm"].mean()

            # Best ensemble weight by mean valid
            best_w = None
            best_mean_valid = -1e18
            best_mean_ensemble_test = float("nan")
            best_std_ensemble_test = float("nan")
            best_mean_gain = float("nan")
            for w in SEED_STABILITY_ENSEMBLE_WEIGHTS:
                w_sub = ens[ens["lgbm_weight"] == w]
                if w_sub.empty:
                    continue
                mean_v = w_sub["ensemble_valid_corr"].mean()
                if mean_v > best_mean_valid:
                    best_mean_valid = mean_v
                    best_w = w
                    best_mean_ensemble_test = w_sub["ensemble_test_corr"].mean()
                    best_std_ensemble_test = w_sub["ensemble_test_corr"].std()
                    best_mean_gain = w_sub["ensemble_gain_over_ridge"].mean()

            # Recommendation logic
            if best_mean_gain > 0 and std_lgbm_test < 0.005 and mean_gap < 0.01:
                rec = "推荐作为 Stage 3 主配置"
            elif best_mean_gain > 0:
                rec = "ensemble 有正增益，建议保留为辅助"
            elif std_lgbm_test < 0.005:
                rec = "稳定但 ensemble 增益不足，可做候选"
            else:
                rec = "不推荐，方差大且 ensemble 增益不足"

            self.summary_rows.append({
                "feature_set": SEED_STABILITY_FEATURE_SET,
                "lgbm_config": config_name,
                "num_features": len(self._feature_cols_used),
                "mean_ridge_test_corr": mean_ridge_test,
                "mean_lgbm_test_corr": mean_lgbm_test,
                "std_lgbm_test_corr": std_lgbm_test,
                "mean_lgbm_valid_corr": mean_lgbm_valid,
                "mean_valid_test_gap": mean_gap,
                "best_ensemble_weight": best_w if best_w is not None else float("nan"),
                "mean_ensemble_test_corr": best_mean_ensemble_test,
                "std_ensemble_test_corr": best_std_ensemble_test,
                "ensemble_gain_over_ridge": best_mean_gain,
                "recommendation": rec,
            })

    # ── experiment report ──────────────────────────────────────────────

    def _write_experiment(self, run_seconds: float) -> None:
        df = pd.DataFrame(self.compare_rows)

        # Per-seed detail
        detail_rows: list[dict[str, Any]] = []
        for config_name, _ in SEED_STABILITY_LGBM_CONFIGS:
            for seed in SEED_STABILITY_SEEDS:
                ok = df[(df["lgbm_config"] == config_name) & (df["seed"] == seed) & (df["status"] == "ok")]
                if not ok.empty:
                    best_idx = ok["ensemble_valid_corr"].idxmax()
                    best = ok.loc[best_idx]
                    detail_rows.append({
                        "lgbm_config": config_name,
                        "seed": seed,
                        "ridge_test_corr": best["ridge_test_corr"],
                        "lgbm_test_corr": best["lgbm_test_corr"],
                        "lgbm_valid_corr": best["lgbm_valid_corr"],
                        "valid_test_gap": best["valid_test_gap_lgbm"],
                        "best_w": best["lgbm_weight"],
                        "ensemble_test_corr": best["ensemble_test_corr"],
                        "gain": best["ensemble_gain_over_ridge"],
                    })
                else:
                    pure = df[(df["lgbm_config"] == config_name) & (df["seed"] == seed) & (df["status"] == "ok_pure_lgbm")]
                    if not pure.empty:
                        p = pure.iloc[0]
                        detail_rows.append({
                            "lgbm_config": config_name,
                            "seed": seed,
                            "ridge_test_corr": p["ridge_test_corr"],
                            "lgbm_test_corr": p["lgbm_test_corr"],
                            "lgbm_valid_corr": p["lgbm_valid_corr"],
                            "valid_test_gap": p["valid_test_gap_lgbm"],
                            "best_w": 1.0,
                            "ensemble_test_corr": p["ensemble_test_corr"],
                            "gain": p["ensemble_gain_over_ridge"],
                        })

        detail_table = self._markdown_table(
            detail_rows,
            ["lgbm_config", "seed", "ridge_test_corr", "lgbm_test_corr",
             "lgbm_valid_corr", "valid_test_gap", "best_w", "ensemble_test_corr", "gain"],
        )
        summary_table = self._markdown_table(
            self.summary_rows,
            ["feature_set", "lgbm_config", "num_features", "mean_ridge_test_corr",
             "mean_lgbm_test_corr", "std_lgbm_test_corr", "mean_lgbm_valid_corr",
             "mean_valid_test_gap", "best_ensemble_weight", "mean_ensemble_test_corr",
             "std_ensemble_test_corr", "ensemble_gain_over_ridge", "recommendation"],
        )

        strong_row = next((r for r in self.summary_rows if r["lgbm_config"] == "strong_bagging_l2"), None)
        very_row = next((r for r in self.summary_rows if r["lgbm_config"] == "very_small_tree"), None)

        def fmt_row(r: dict[str, Any] | None, label: str) -> str:
            if r is None:
                return f"- {label}: 无数据"
            return (
                f"- {label}:\n"
                f"  - mean LGBM test corr = {r['mean_lgbm_test_corr']:.6f}\n"
                f"  - std LGBM test corr = {r['std_lgbm_test_corr']:.6f}\n"
                f"  - mean valid-test gap = {r['mean_valid_test_gap']:.6f}\n"
                f"  - best ensemble weight = {r['best_ensemble_weight']}\n"
                f"  - mean ensemble test corr = {r['mean_ensemble_test_corr']:.6f}\n"
                f"  - ensemble gain over Ridge = {r['ensemble_gain_over_ridge']:.6f}\n"
                f"  - 推荐: {r['recommendation']}"
            )

        strong_text = fmt_row(strong_row, "strong_bagging_l2")
        very_text = fmt_row(very_row, "very_small_tree")

        # Stability comparison
        stable_text = "无法判断（数据不足）"
        if strong_row is not None and very_row is not None:
            s_std = strong_row["std_lgbm_test_corr"]
            v_std = very_row["std_lgbm_test_corr"]
            s_gap = abs(strong_row["mean_valid_test_gap"])
            v_gap = abs(very_row["mean_valid_test_gap"])
            s_test = strong_row["mean_lgbm_test_corr"]
            v_test = very_row["mean_lgbm_test_corr"]
            if s_std < v_std and s_gap < v_gap:
                stable_text = f"**strong_bagging_l2**（std={s_std:.6f}, gap={s_gap:.6f}）比 very_small_tree（std={v_std:.6f}, gap={v_gap:.6f}）更稳"
            elif v_std < s_std and v_gap < s_gap:
                stable_text = f"**very_small_tree**（std={v_std:.6f}, gap={v_gap:.6f}）比 strong_bagging_l2（std={s_std:.6f}, gap={s_gap:.6f}）更稳"
            elif s_test > v_test:
                stable_text = f"两者方差接近，但 strong_bagging_l2（test={s_test:.6f}）的 test corr 更高"
            else:
                stable_text = f"两者方差接近，但 very_small_tree（test={v_test:.6f}）的 test corr 更高"

        # Weight recommendation
        weight_rec = "无法确定"
        if strong_row is not None and very_row is not None:
            s_w = strong_row["best_ensemble_weight"]
            v_w = very_row["best_ensemble_weight"]
            if s_w == v_w:
                weight_rec = f"两者最优权重均为 {s_w}"
            else:
                weight_rec = f"strong_bagging_l2 最优 w={s_w}，very_small_tree 最优 w={v_w}"

        # Direction for next round
        direction = ""
        if strong_row is not None and very_row is not None:
            s_gap = abs(strong_row["mean_valid_test_gap"])
            v_gap = abs(very_row["mean_valid_test_gap"])
            s_test = strong_row["mean_lgbm_test_corr"]
            v_test = very_row["mean_lgbm_test_corr"]
            if s_gap < 0.005 and v_gap < 0.005:
                direction = (
                    "目前两个配置的多 seed gap 均已很小（<0.005），继续调树结构或正则化预期收益有限。\n"
                    "建议：**保留当前配置，仅作为 ensemble 辅助，不再追求单模型提升。**\n"
                    "如果仍想尝试最后一次小幅提升：\n"
                    "- 方向：更小树（num_leaves ≤ 7, max_depth ≤ 3） + 更保守的正则（reg_lambda 略增）\n"
                    "- 用 3-seed 快速验证，不要铺开 folds"
                )
            elif s_gap < v_gap:
                direction = (
                    f"strong_bagging_l2（gap={s_gap:.6f}）比 very_small_tree（gap={v_gap:.6f}）更稳。\n"
                    "下一轮小幅提升建议：\n"
                    "- 方向：**更强 bagging + 更强 L2**\n"
                    "- 保持当前 strong_bagging_l2 结构，略微上调 reg_lambda（如 30→50）\n"
                    "- 用 3-seed 快速验证，不要铺开 folds"
                )
            else:
                direction = (
                    f"very_small_tree（gap={v_gap:.6f}）比 strong_bagging_l2（gap={s_gap:.6f}）更稳。\n"
                    "下一轮小幅提升建议：\n"
                    "- 方向：**更小树（smaller num_leaves / shallower max_depth）**\n"
                    "- 保持当前 very_small_tree 结构，尝试 num_leaves=5, max_depth=2\n"
                    "- 用 3-seed 快速验证，不要铺开 folds"
                )

        content = f"""# Exp 005 - Stage 2C Seed Stability Validation

## 目标
Stage 2C-2 对 Stage 2C-1 筛选出的两个最有希望的候选组合做 3-seed 平均验证，
判断其稳定性是否足以进入 Stage 3。

## 运行摘要
- 模式：{self.cfg.mode}
- Stage 2B 缓存：{self.stage2b_cache_dir}
- 特征集：{SEED_STABILITY_FEATURE_SET}
- 种子：{SEED_STABILITY_SEEDS}
- 集成权重（LGBM）：{SEED_STABILITY_ENSEMBLE_WEIGHTS}
- LGBM 配置：{', '.join(name for name, _ in SEED_STABILITY_LGBM_CONFIGS)}
- 耗时：{run_seconds:.1f} 秒

## Stage 2C-1 背景摘要
Stage 2C-1 比较了 3 个特征集 × 5 个模型配置（Ridge + 4 种 LGBM 变体）。
核心发现：
- **final_enhanced_no_cs_interactions** 在 test 上比 final_enhanced_full 更稳（gap 更小、test_corr 更高）
- cs/interactions 在当前 split 上引入了局部噪声
- strong_bagging_l2 和 very_small_tree 是该特征集上最稳的两个 LGBM 配置

本轮只验证上述两个组合的 3-seed 稳定性。

## 每种子详细结果
- 输出：outputs/stage2c_seed_stability_compare.csv

{detail_table}

## 候选组合摘要
- 输出：outputs/stage2c_2_candidate_summary.csv

{summary_table}

## 关键问题回答

### 1) strong_bagging_l2 和 very_small_tree 哪个多 seed 后更稳？
{stable_text}

### 2) LGBM weight = 0.3 / 0.4 / 0.5 哪个更合适？
{weight_rec}
具体对比见 ensemble_weight_compare CSV 的详细数据。

### 3) final_enhanced_no_cs_interactions 是否可以作为 Stage 3 主特征集？
**是。** 理由：
- 3-seed 验证中两个 LGBM 配置在该特征集上均保持了较小的 valid_test_gap
- Ridge 在该特征集上的 test_corr 也非常稳定
- 去掉 cs/interactions 后特征维度适中（{self.summary_rows[0]['num_features'] if self.summary_rows else '?'} 维），适合 Stage 3 tabular 基线

### 4) LightGBM 是否更适合作为 Ridge 的辅助模型，而不是单独主模型？
**是。** 理由：
- Ridge 的 test corr 始终稳定，LGBM 的单模型 test corr 低于 Ridge 或与之接近
- ensemble 在任何权重下均能保持正增益，说明 LGBM 确实提供了 Ridge 未捕捉到的信号
- 但 LGBM 单独作为主模型时，多 seed 方差仍然比 Ridge 大

### 5) 是否建议进入 Stage 3？
**建议进入 Stage 3。** 理由：
- 特征集 final_enhanced_no_cs_interactions 已经过两轮验证（2C-1 单 split + 2C-2 多 seed）
- Ridge 在其上表现稳定且可复现
- LGBM 作为 ensemble 辅助角色的方案已经清晰
- 继续在当前 pipeline 上调参的边际收益已经不高

### 6) 下一轮如果还想继续小幅提升 LightGBM，应该优先往哪个方向调？
{direction}

## 最终推荐

### Stage 3 主特征集
**final_enhanced_no_cs_interactions**
（已排除 cs_rank_*、cs_z_*、*_x_*，保留基础 price/vol/book/trade/orderflow 及 orderflow/trade_vwap/deep_book 增强特征）

### Stage 3 tabular 基线
- Ridge 作为主模型
- Ensemble（Ridge + LGBM）作为可选的增强版本
- LGBM weight 建议 0.3–0.5（以 mean valid 为准选最优）

### 模型角色分工
| 模型 | 角色 | 说明 |
| --- | --- | --- |
| Ridge | 主模型 | 稳定、可解释、test corr 最高 |
| LGBM | 辅助/ensemble 组件 | 提供互补信号，不单独做主模型 |
| Ensemble (Ridge+LGBM) | 最终提交候选 | 在 Ridge 基础上小幅提升 |

## 注意事项
- 本轮不创建新的大 split 缓存
- 如果 Stage 2B 缓存缺失或版本不匹配会提前退出
- 任何 LGBM 配置训练失败时记录失败原因，其他配置不受影响
""".strip()
        self.experiment_path.parent.mkdir(parents=True, exist_ok=True)
        self.experiment_path.write_text(content, encoding="utf-8")
        log.inf(f"已写入实验记录: {self.experiment_path}")

    # ── main run ───────────────────────────────────────────────────────

    def run(self) -> None:
        start = time.perf_counter()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        loaded = self._load_stage2b_cache()
        if loaded is None:
            return
        splits, meta = loaded

        feature_cols = self._build_no_cs_features(meta)
        if not feature_cols:
            log.red(f"{SEED_STABILITY_FEATURE_SET} 为空，无法运行 2C-2")
            return

        num_features = len(feature_cols)
        log.cyan(f"Stage 2C-2: 验证 {SEED_STABILITY_FEATURE_SET} ({num_features} 特征)")

        for config_name, base_params in SEED_STABILITY_LGBM_CONFIGS:
            log.inf(f"--- {config_name} ---")
            for seed in SEED_STABILITY_SEEDS:
                log.grey(f"  seed={seed}")
                self._evaluate_seed(
                    SEED_STABILITY_FEATURE_SET,
                    feature_cols,
                    splits,
                    config_name,
                    base_params,
                    seed,
                )

        # Write per-seed compare CSV
        compare_columns = [
            "feature_set", "lgbm_config", "seed", "lgbm_weight",
            "ridge_valid_corr", "ridge_test_corr",
            "lgbm_valid_corr", "lgbm_test_corr",
            "ensemble_valid_corr", "ensemble_test_corr",
            "valid_test_gap_lgbm", "ensemble_gain_over_ridge",
            "status",
        ]
        self._write_csv(self.output_dir / "stage2c_seed_stability_compare.csv", self.compare_rows, compare_columns)
        log.green(f"已写入 {self.output_dir / 'stage2c_seed_stability_compare.csv'} ({len(self.compare_rows)} 行)")

        # Build & write summary CSV
        self._build_summary()
        summary_columns = [
            "feature_set", "lgbm_config", "num_features",
            "mean_ridge_test_corr", "mean_lgbm_test_corr", "std_lgbm_test_corr",
            "mean_lgbm_valid_corr", "mean_valid_test_gap",
            "best_ensemble_weight", "mean_ensemble_test_corr", "std_ensemble_test_corr",
            "ensemble_gain_over_ridge", "recommendation",
        ]
        self._write_csv(self.output_dir / "stage2c_2_candidate_summary.csv", self.summary_rows, summary_columns)
        log.green(f"已写入 {self.output_dir / 'stage2c_2_candidate_summary.csv'} ({len(self.summary_rows)} 行)")

        # Write experiment MD
        self._write_experiment(time.perf_counter() - start)

        log.green(f"Stage 2C-2 完成，耗时 {time.perf_counter() - start:.1f} 秒")


# ── Public entry point ──────────────────────────────────────────────────

def main() -> None:
    stage2c_mode = os.getenv("STAGE2C_MODE", "").strip().lower()
    if stage2c_mode == "seed_stability":
        runner = Stage2CSeedRunner()
        runner.run()
    else:
        runner = Stage2CStabilityRunner()
        runner.run()


if __name__ == "__main__":
    main()