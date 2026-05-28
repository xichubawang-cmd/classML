from __future__ import annotations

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

        content = f"""# Exp 004 - Stage 2C LightGBM Stability Screening

## Goal
Stage 2C-1 checks whether conservative LightGBM variants can improve local test stability without chasing the highest validation correlation.

## Run Summary
- mode: {self.cfg.mode}
- stage2b_cache: {self.stage2b_cache_dir}
- stage2c_version: {STAGE2C_VERSION}
- elapsed_seconds: {run_seconds:.1f}

## Feature Set Sizes
{self._markdown_table([
    {"feature_set": name, "num_features": len(cols)} for name, cols in self.feature_sets.items()
], ["feature_set", "num_features"])}

## LightGBM Configs Used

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

## Ensemble Weights
Weights tested: {ENSEMBLE_WEIGHTS}
Formula: pred = w * pred_lgbm + (1 - w) * pred_ridge

## Stability Compare
- output: outputs/stage2c_lgbm_stability_compare.csv

{stability_table}

## Ensemble Weight Compare
- output: outputs/stage2c_ensemble_weight_compare.csv

{ensemble_table}

## Feature Set Ablation
- output: outputs/stage2c_feature_set_ablation.csv

{ablation_table}

## Questions Answered

### 1) core_orderflow vs final_enhanced_full: which is more stable?
- core_orderflow: {_ridge_text('core_orderflow')}
- final_enhanced_full: {_ridge_text('final_enhanced_full')}
- practical read: compare the test_corr and valid_test_gap above; smaller gap with stronger test_corr is more stable.

### 2) Does removing cs/interactions help test?
- final_enhanced_full: {_top_test_text('final_enhanced_full')}
- final_enhanced_no_cs_interactions: {_top_test_text('final_enhanced_no_cs_interactions')}

### 3) Which conservative LGBM config is most stable?
- core_orderflow: {_best_conservative_text('core_orderflow')}
- final_enhanced_full: {_best_conservative_text('final_enhanced_full')}
- final_enhanced_no_cs_interactions: {_best_conservative_text('final_enhanced_no_cs_interactions')}

### 4) Best ensemble weight selected by valid
- {best_ens_text}
- ridge baseline on test is the reference; positive gain means ensemble beats Ridge.

### 5) Stage 2C-2 next step (not implemented)
- Pick 1-2 combinations with low valid_test_gap and positive ensemble_gain_over_ridge.
- Run 3-seed averaging with seeds 11, 22, 33.
- If budget allows, try expanding-window folds on the single best candidate.

## Notes
- Stage 2C does not create a new split cache.
- If Stage 2B cache is missing or version-mismatched, Stage 2C stops early.
- Any failed LightGBM config is recorded and does not stop the other configs.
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


def stage2c2_placeholder() -> None:
    log.yellow("Stage 2C-2 is not implemented yet. It remains a placeholder for 3-seed / expanding-window validation.")


def main() -> None:
    runner = Stage2CStabilityRunner()
    runner.run()


if __name__ == "__main__":
    main()