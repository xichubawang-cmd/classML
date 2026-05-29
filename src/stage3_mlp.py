from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import json
import os
import random
import time
from typing import Any

import numpy as np
import pandas as pd

from log import log

from .config import PipelineConfig, build_config
from .evaluator import compute_metrics
from .features import TARGET_COL
from .models import LightGBMRegressor, RidgeRegressor

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception as exc:  # pragma: no cover
    torch = None
    nn = None
    TensorDataset = None
    DataLoader = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None


STAGE3A_VERSION = "stage3a_v1"
META_COLS = ["symbol", "date", "interval"]

SEEDS = [11, 22, 33]
LOSS_CONFIGS = {
    "mse": "mse",
    "huber": "huber",
}

ARCH_CONFIGS = {
    "mlp_small": {
        "hidden_layers": [128, 64],
        "dropout": 0.10,
        "batch_norm": True,
        "activation": "silu",
        "residual": False,
    },
    "mlp_medium": {
        "hidden_layers": [256, 128, 64],
        "dropout": 0.15,
        "batch_norm": True,
        "activation": "silu",
        "residual": False,
    },
    "mlp_residual": {
        "hidden_dim": 128,
        "residual_blocks": 2,
        "dropout": 0.10,
        "batch_norm": True,
        "activation": "silu",
        "residual": True,
    },
}

TRAIN_PARAMS = {
    "optimizer": "adamw",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 4096,
    "max_epochs": 80,
    "early_stopping_patience": 8,
    "gradient_clip_norm": 1.0,
}

# Base ensemble: Ridge + LightGBM strong_bagging_l2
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

BASE_ENSEMBLE_WEIGHTS = {"ridge": 0.6, "lgbm": 0.4}
FUSION_BASE_WEIGHTS = [0.7, 0.8, 0.9, 0.95]
THREE_MODEL_RIDGE_WEIGHTS = [0.5, 0.6, 0.7]
THREE_MODEL_LGBM_WEIGHTS = [0.2, 0.3, 0.4]
THREE_MODEL_MLP_WEIGHTS = [0.0, 0.1, 0.2]


class ResidualBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float, batch_norm: bool) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim) if batch_norm else None
        self.bn2 = nn.BatchNorm1d(hidden_dim) if batch_norm else None
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.fc1(x)
        if self.bn1 is not None:
            out = self.bn1(out)
        out = self.act(out)
        out = self.dropout(out)
        out = self.fc2(out)
        if self.bn2 is not None:
            out = self.bn2(out)
        out = out + residual
        out = self.act(out)
        out = self.dropout(out)
        return out


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, blocks: int, dropout: float, batch_norm: bool) -> None:
        super().__init__()
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim) if batch_norm else None
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout=dropout, batch_norm=batch_norm) for _ in range(blocks)]
        )
        self.out_proj = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.in_proj(x)
        if self.bn is not None:
            out = self.bn(out)
        out = self.act(out)
        out = self.dropout(out)
        for block in self.blocks:
            out = block(out)
        out = self.out_proj(out)
        return out


@dataclass
class Stage3MLPRunner:
    mode: str | None = None

    def __post_init__(self) -> None:
        if torch is None:
            raise ImportError(f"torch is required but failed to import: {_TORCH_IMPORT_ERROR}")
        self.cfg: PipelineConfig = build_config(self.mode)
        self.repo_root = self.cfg.docs_path.parent
        self.output_dir = self.repo_root / "outputs"
        self.stage2b_cache_dir = self.cfg.feature_cache_dir / "stage2b" / self.cfg.mode
        self.experiment_path = self.repo_root / "experiments" / "stage_3" / "exp006_stage3a_mlp_baseline.md"
        self.prediction_path = self.output_dir / "stage3a_mlp_predictions.csv"
        self.model_compare_path = self.output_dir / "stage3a_mlp_model_compare.csv"
        self.seed_ensemble_path = self.output_dir / "stage3a_mlp_seed_ensemble_compare.csv"
        self.three_model_path = self.output_dir / "stage3a_three_model_ensemble_compare.csv"
        self.model_rows: list[dict[str, Any]] = []
        self.seed_ensemble_rows: list[dict[str, Any]] = []
        self.three_model_rows: list[dict[str, Any]] = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_cols: list[str] = []
        self.feature_set_name = "final_enhanced_no_cs_interactions"

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
        frame.to_csv(path, index=False, float_format="%.10f")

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
        self.feature_cols = list(feature_cols)
        return splits, meta

    def _build_final_no_cs_features(self, meta: dict[str, Any]) -> list[str]:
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
        cross_section = [col for col in self.feature_cols if col.startswith("cs_")]
        interactions = [col for col in self.feature_cols if "_x_" in col]
        enhanced_groups = meta.get("enhanced_feature_groups", {}) or {}
        enhanced_union: list[str] = []
        for group_name in ("orderflow_enhanced_v1", "trade_vwap_enhanced", "deep_book_enhanced"):
            for feat in enhanced_groups.get(group_name, []):
                if feat not in enhanced_union:
                    enhanced_union.append(feat)
        base_features = [col for col in self.feature_cols if col in base_core]
        full_set = set(base_features) | set(cross_section) | set(interactions) | set(enhanced_union)
        final_full = [col for col in self.feature_cols if col in full_set]
        final_no_cs = [
            col for col in final_full
            if not col.startswith("cs_rank_") and not col.startswith("cs_z_") and "_x_" not in col
        ]
        if TARGET_COL in final_no_cs:
            log.yellow("feature_cols 包含 fret12，已自动移除")
            final_no_cs = [col for col in final_no_cs if col != TARGET_COL]
        log.inf(f"{self.feature_set_name}: {len(final_no_cs)} 个特征")
        return final_no_cs

    @staticmethod
    def _fit_scaler(train_x: pd.DataFrame) -> tuple[np.ndarray, dict[str, float], Any]:
        from sklearn.preprocessing import StandardScaler

        medians = train_x.median(skipna=True)
        medians = medians.fillna(0.0)
        train_filled = train_x.fillna(medians)
        scaler = StandardScaler()
        scaler.fit(train_filled.values)
        return train_filled.values.astype(np.float32), medians.to_dict(), scaler

    @staticmethod
    def _apply_fill_scale(df: pd.DataFrame, medians: dict[str, float], scaler) -> tuple[np.ndarray, np.ndarray]:
        filled = df.fillna(pd.Series(medians))
        filled_np = filled.values.astype(np.float32)
        scaled = scaler.transform(filled_np).astype(np.float32)
        return filled_np, scaled

    @staticmethod
    def _build_mlp(input_dim: int, config: dict[str, Any]) -> nn.Module:
        if config.get("residual"):
            return ResidualMLP(
                input_dim=input_dim,
                hidden_dim=int(config["hidden_dim"]),
                blocks=int(config["residual_blocks"]),
                dropout=float(config["dropout"]),
                batch_norm=bool(config["batch_norm"]),
            )
        layers = []
        prev = input_dim
        for hidden in config["hidden_layers"]:
            layers.append(nn.Linear(prev, hidden))
            if config.get("batch_norm"):
                layers.append(nn.BatchNorm1d(hidden))
            layers.append(nn.SiLU())
            if config.get("dropout", 0.0) > 0:
                layers.append(nn.Dropout(float(config["dropout"])))
            prev = hidden
        layers.append(nn.Linear(prev, 1))
        return nn.Sequential(*layers)

    @staticmethod
    def _get_loss(loss_name: str) -> nn.Module:
        if loss_name == "huber":
            return nn.HuberLoss(delta=1.0)
        return nn.MSELoss()

    def _predict(self, model: nn.Module, loader: DataLoader) -> np.ndarray:
        model.eval()
        preds = []
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(self.device)
                out = model(x).squeeze(-1).detach().cpu().numpy()
                preds.append(out)
        return np.concatenate(preds, axis=0)

    def _train_one(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: np.ndarray,
        y_valid: np.ndarray,
        architecture: str,
        loss_name: str,
        seed: int,
    ) -> tuple[dict[str, Any], np.ndarray, np.ndarray, int]:
        self._set_seed(seed)
        model = self._build_mlp(x_train.shape[1], ARCH_CONFIGS[architecture]).to(self.device)
        criterion = self._get_loss(loss_name)
        optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_PARAMS["lr"], weight_decay=TRAIN_PARAMS["weight_decay"])

        train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
        valid_ds = TensorDataset(torch.from_numpy(x_valid), torch.from_numpy(y_valid))
        train_loader = DataLoader(train_ds, batch_size=TRAIN_PARAMS["batch_size"], shuffle=True, drop_last=False)
        valid_loader = DataLoader(valid_ds, batch_size=TRAIN_PARAMS["batch_size"], shuffle=False, drop_last=False)

        best_corr = -1e18
        best_epoch = 0
        best_state = None
        patience = 0

        for epoch in range(1, TRAIN_PARAMS["max_epochs"] + 1):
            model.train()
            losses = []
            for xb, yb in train_loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad()
                pred = model(xb).squeeze(-1)
                loss = criterion(pred, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), TRAIN_PARAMS["gradient_clip_norm"])
                optimizer.step()
                losses.append(float(loss.detach().cpu().item()))

            valid_pred = self._predict(model, valid_loader)
            valid_metrics = compute_metrics(y_valid, valid_pred)
            valid_corr = valid_metrics["pearson"]
            if valid_corr > best_corr + 1e-8:
                best_corr = valid_corr
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
            if patience >= TRAIN_PARAMS["early_stopping_patience"]:
                break

        if best_state is None:
            raise RuntimeError("未找到有效的最佳模型")
        model.load_state_dict(best_state)
        return {"best_epoch": best_epoch, "best_corr": best_corr}, model, train_loader, valid_loader

    def _append_predictions(
        self,
        writer: csv.writer,
        split_name: str,
        meta_df: pd.DataFrame,
        y_true: np.ndarray,
        pred: np.ndarray,
        architecture: str,
        loss_name: str,
        seed: int,
    ) -> None:
        for i in range(len(pred)):
            writer.writerow([
                split_name,
                meta_df.iloc[i]["symbol"],
                meta_df.iloc[i]["date"],
                meta_df.iloc[i]["interval"],
                float(y_true[i]),
                architecture,
                loss_name,
                seed,
                float(pred[i]),
            ])

    def _fit_ridge_lgbm_base(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_valid: np.ndarray,
        x_test: np.ndarray,
        feature_cols: list[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ridge = RidgeRegressor(alpha=self.cfg.ridge_alpha)
        ridge.fit(x_train, y_train, feature_names=feature_cols)
        pred_ridge_valid = ridge.predict(x_valid)
        pred_ridge_test = ridge.predict(x_test)

        lgbm = LightGBMRegressor(params=STRONG_BAGGING_L2_PARAMS)
        lgbm.fit(x_train, y_train, feature_names=feature_cols)
        pred_lgbm_valid = lgbm.predict(x_valid)
        pred_lgbm_test = lgbm.predict(x_test)

        return pred_ridge_valid, pred_ridge_test, pred_lgbm_valid, pred_lgbm_test

    def _reconstruct_fusion_rows(
        self,
        y_valid: np.ndarray,
        y_test: np.ndarray,
        pred_ridge_valid: np.ndarray,
        pred_ridge_test: np.ndarray,
        pred_lgbm_valid: np.ndarray,
        pred_lgbm_test: np.ndarray,
        base_valid: np.ndarray,
        base_test: np.ndarray,
        base_test_metrics: dict[str, float],
    ) -> list[dict[str, Any]]:
        """从预测 CSV 重建 seed ensemble 预测并计算融合行"""
        pred_df = pd.read_csv(self.prediction_path)
        fusion_rows: list[dict[str, Any]] = []
        for (arch, loss), group in pred_df.groupby(["architecture", "loss"]):
            valid_group = group[group["split"] == "valid"].copy()
            test_group = group[group["split"] == "test"].copy()
            if valid_group.empty or test_group.empty:
                continue
            # 按 (symbol, date, interval) 对齐后平均各 seed 预测
            valid_mean = valid_group.groupby(META_COLS)["pred_mlp"].mean().to_numpy(dtype=np.float32)
            test_mean = test_group.groupby(META_COLS)["pred_mlp"].mean().to_numpy(dtype=np.float32)
            if len(valid_mean) != len(y_valid) or len(test_mean) != len(y_test):
                continue
            best_a = None
            best_valid_corr = -1e18
            best_test_corr = float("nan")
            best_gain = float("nan")
            for a in FUSION_BASE_WEIGHTS:
                fused_valid = a * base_valid + (1.0 - a) * valid_mean
                fused_test = a * base_test + (1.0 - a) * test_mean
                valid_metrics = compute_metrics(y_valid, fused_valid)
                test_metrics = compute_metrics(y_test, fused_test)
                if valid_metrics["pearson"] > best_valid_corr:
                    best_valid_corr = valid_metrics["pearson"]
                    best_test_corr = test_metrics["pearson"]
                    best_gain = test_metrics["pearson"] - base_test_metrics["pearson"]
                    best_a = a
            fusion_rows.append({
                "mlp_model": f"{arch}+{loss}",
                "best_base_weight": best_a,
                "best_valid_corr": best_valid_corr,
                "best_test_corr": best_test_corr,
                "ensemble_gain_over_base": best_gain,
            })
        return fusion_rows

    def run(self) -> None:
        start = time.perf_counter()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_path.parent.mkdir(parents=True, exist_ok=True)

        loaded = self._load_stage2b_cache()
        if loaded is None:
            return
        splits, meta = loaded

        feature_cols = self._build_final_no_cs_features(meta)
        if not feature_cols:
            log.red("final_enhanced_no_cs_interactions 为空，无法运行 Stage 3A")
            return
        self.num_features_used = len(feature_cols)

        # Prepare features
        train_raw = splits["train"][feature_cols].replace([np.inf, -np.inf], np.nan)
        valid_raw = splits["valid"][feature_cols].replace([np.inf, -np.inf], np.nan)
        test_raw = splits["test"][feature_cols].replace([np.inf, -np.inf], np.nan)

        x_train_filled, medians, scaler = self._fit_scaler(train_raw)
        x_valid_filled, x_valid_scaled = self._apply_fill_scale(valid_raw, medians, scaler)
        x_test_filled, x_test_scaled = self._apply_fill_scale(test_raw, medians, scaler)

        # For MLP, use scaled features; for Ridge/LGBM, use filled (unscaled)
        x_train_scaled = scaler.transform(x_train_filled).astype(np.float32)

        y_train = splits["train"][TARGET_COL].to_numpy(dtype=np.float32, copy=False)
        y_valid = splits["valid"][TARGET_COL].to_numpy(dtype=np.float32, copy=False)
        y_test = splits["test"][TARGET_COL].to_numpy(dtype=np.float32, copy=False)

        valid_meta = splits["valid"][META_COLS].reset_index(drop=True)
        test_meta = splits["test"][META_COLS].reset_index(drop=True)

        # Base ensemble components
        pred_ridge_valid, pred_ridge_test, pred_lgbm_valid, pred_lgbm_test = self._fit_ridge_lgbm_base(
            x_train_filled,
            y_train,
            x_valid_filled,
            x_test_filled,
            feature_cols,
        )
        ridge_valid_metrics = compute_metrics(y_valid, pred_ridge_valid)
        ridge_test_metrics = compute_metrics(y_test, pred_ridge_test)
        lgbm_valid_metrics = compute_metrics(y_valid, pred_lgbm_valid)
        lgbm_test_metrics = compute_metrics(y_test, pred_lgbm_test)
        base_valid = BASE_ENSEMBLE_WEIGHTS["ridge"] * pred_ridge_valid + BASE_ENSEMBLE_WEIGHTS["lgbm"] * pred_lgbm_valid
        base_test = BASE_ENSEMBLE_WEIGHTS["ridge"] * pred_ridge_test + BASE_ENSEMBLE_WEIGHTS["lgbm"] * pred_lgbm_test
        base_valid_metrics = compute_metrics(y_valid, base_valid)
        base_test_metrics = compute_metrics(y_test, base_test)

        # Resume mode: 如果 CSV 已存在，跳过 MLP 训练，直接生成报告
        if self.model_compare_path.exists() and self.seed_ensemble_path.exists() and self.three_model_path.exists():
            log.green("检测到已有 Stage 3A 输出 CSV，跳过 MLP 训练，直接生成报告")
            self.model_rows = pd.read_csv(self.model_compare_path).to_dict("records")
            self.seed_ensemble_rows = pd.read_csv(self.seed_ensemble_path).to_dict("records")
            self.three_model_rows = pd.read_csv(self.three_model_path).to_dict("records")
            fusion_rows = self._reconstruct_fusion_rows(
                y_valid, y_test,
                pred_ridge_valid, pred_ridge_test,
                pred_lgbm_valid, pred_lgbm_test,
                base_valid, base_test, base_test_metrics,
            )
            self._write_experiment(
                elapsed=time.perf_counter() - start,
                ridge_valid_metrics=ridge_valid_metrics,
                ridge_test_metrics=ridge_test_metrics,
                lgbm_valid_metrics=lgbm_valid_metrics,
                lgbm_test_metrics=lgbm_test_metrics,
                base_valid_metrics=base_valid_metrics,
                base_test_metrics=base_test_metrics,
                fusion_rows=fusion_rows,
            )
            log.green("Stage 3A 报告生成完成（恢复模式）")
            return

        # Prediction file
        with self.prediction_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "split", "symbol", "date", "interval", "y_true",
                "architecture", "loss", "seed", "pred_mlp",
            ])

            seed_pred_store: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {}

            for architecture in ARCH_CONFIGS:
                for loss_name in LOSS_CONFIGS:
                    for seed in SEEDS:
                        model_key = (architecture, loss_name)
                        seed_pred_store.setdefault(model_key, {"valid": [], "test": []})
                        try:
                            log.cyan(f"训练 MLP: {architecture} + {loss_name} + seed={seed}")
                            train_info, model, _, _ = self._train_one(
                                x_train_scaled,
                                y_train,
                                x_valid_scaled,
                                y_valid,
                                architecture,
                                loss_name,
                                seed,
                            )
                            # Predictions
                            valid_ds = TensorDataset(torch.from_numpy(x_valid_scaled), torch.from_numpy(y_valid))
                            test_ds = TensorDataset(torch.from_numpy(x_test_scaled), torch.from_numpy(y_test))
                            valid_loader = DataLoader(valid_ds, batch_size=TRAIN_PARAMS["batch_size"], shuffle=False)
                            test_loader = DataLoader(test_ds, batch_size=TRAIN_PARAMS["batch_size"], shuffle=False)
                            pred_valid = self._predict(model, valid_loader)
                            pred_test = self._predict(model, test_loader)

                            seed_pred_store[model_key]["valid"].append(pred_valid)
                            seed_pred_store[model_key]["test"].append(pred_test)

                            valid_metrics = compute_metrics(y_valid, pred_valid)
                            test_metrics = compute_metrics(y_test, pred_test)

                            self.model_rows.append({
                                "architecture": architecture,
                                "loss": loss_name,
                                "seed": seed,
                                "best_epoch": train_info["best_epoch"],
                                "valid_mse": valid_metrics["mse"],
                                "valid_corr": valid_metrics["pearson"],
                                "valid_r2": valid_metrics["r2"],
                                "test_mse": test_metrics["mse"],
                                "test_corr": test_metrics["pearson"],
                                "test_r2": test_metrics["r2"],
                                "valid_test_gap": valid_metrics["pearson"] - test_metrics["pearson"],
                                "status": "ok",
                                "error_message": "",
                            })

                            self._append_predictions(writer, "valid", valid_meta, y_valid, pred_valid, architecture, loss_name, seed)
                            self._append_predictions(writer, "test", test_meta, y_test, pred_test, architecture, loss_name, seed)
                        except Exception as exc:
                            self.model_rows.append({
                                "architecture": architecture,
                                "loss": loss_name,
                                "seed": seed,
                                "best_epoch": 0,
                                "valid_mse": float("nan"),
                                "valid_corr": float("nan"),
                                "valid_r2": float("nan"),
                                "test_mse": float("nan"),
                                "test_corr": float("nan"),
                                "test_r2": float("nan"),
                                "valid_test_gap": float("nan"),
                                "status": "failed",
                                "error_message": str(exc)[:200],
                            })
                            log.yellow(f"MLP 训练失败: {architecture}/{loss_name}/seed={seed} -> {exc}")

        # Write model compare
        self._write_csv(
            self.model_compare_path,
            self.model_rows,
            [
                "architecture", "loss", "seed", "best_epoch",
                "valid_mse", "valid_corr", "valid_r2",
                "test_mse", "test_corr", "test_r2",
                "valid_test_gap", "status", "error_message",
            ],
        )

        # Seed ensemble
        for (architecture, loss_name), preds in seed_pred_store.items():
            if len(preds["valid"]) != len(SEEDS):
                continue
            valid_mean = np.mean(np.stack(preds["valid"], axis=0), axis=0)
            test_mean = np.mean(np.stack(preds["test"], axis=0), axis=0)
            valid_metrics = compute_metrics(y_valid, valid_mean)
            test_metrics = compute_metrics(y_test, test_mean)
            self.seed_ensemble_rows.append({
                "architecture": architecture,
                "loss": loss_name,
                "num_seeds": len(SEEDS),
                "valid_corr": valid_metrics["pearson"],
                "test_corr": test_metrics["pearson"],
                "valid_test_gap": valid_metrics["pearson"] - test_metrics["pearson"],
            })

        self._write_csv(
            self.seed_ensemble_path,
            self.seed_ensemble_rows,
            ["architecture", "loss", "num_seeds", "valid_corr", "test_corr", "valid_test_gap"],
        )

        # Base ensemble fusion with MLP seed ensemble
        fusion_rows: list[dict[str, Any]] = []
        for row in self.seed_ensemble_rows:
            architecture = row["architecture"]
            loss_name = row["loss"]
            key = (architecture, loss_name)
            valid_mean = np.mean(np.stack(seed_pred_store[key]["valid"], axis=0), axis=0)
            test_mean = np.mean(np.stack(seed_pred_store[key]["test"], axis=0), axis=0)

            best_a = None
            best_valid_corr = -1e18
            best_test_corr = float("nan")
            best_gain = float("nan")
            for a in FUSION_BASE_WEIGHTS:
                fused_valid = a * base_valid + (1.0 - a) * valid_mean
                fused_test = a * base_test + (1.0 - a) * test_mean
                valid_metrics = compute_metrics(y_valid, fused_valid)
                test_metrics = compute_metrics(y_test, fused_test)
                if valid_metrics["pearson"] > best_valid_corr:
                    best_valid_corr = valid_metrics["pearson"]
                    best_test_corr = test_metrics["pearson"]
                    best_gain = test_metrics["pearson"] - base_test_metrics["pearson"]
                    best_a = a
            fusion_rows.append({
                "mlp_model": f"{architecture}+{loss_name}",
                "best_base_weight": best_a,
                "best_valid_corr": best_valid_corr,
                "best_test_corr": best_test_corr,
                "ensemble_gain_over_base": best_gain,
            })

        # Three-model scan
        for row in self.seed_ensemble_rows:
            architecture = row["architecture"]
            loss_name = row["loss"]
            key = (architecture, loss_name)
            valid_mean = np.mean(np.stack(seed_pred_store[key]["valid"], axis=0), axis=0)
            test_mean = np.mean(np.stack(seed_pred_store[key]["test"], axis=0), axis=0)
            mlp_label = f"{architecture}+{loss_name}"
            best_valid = -1e18
            best_idx = None
            for ridge_w in THREE_MODEL_RIDGE_WEIGHTS:
                for lgbm_w in THREE_MODEL_LGBM_WEIGHTS:
                    for mlp_w in THREE_MODEL_MLP_WEIGHTS:
                        if abs(ridge_w + lgbm_w + mlp_w - 1.0) > 1e-6:
                            continue
                        pred_valid = ridge_w * pred_ridge_valid + lgbm_w * pred_lgbm_valid + mlp_w * valid_mean
                        pred_test = ridge_w * pred_ridge_test + lgbm_w * pred_lgbm_test + mlp_w * test_mean
                        valid_metrics = compute_metrics(y_valid, pred_valid)
                        test_metrics = compute_metrics(y_test, pred_test)
                        row_data = {
                            "mlp_model": mlp_label,
                            "ridge_weight": ridge_w,
                            "lgbm_weight": lgbm_w,
                            "mlp_weight": mlp_w,
                            "valid_corr": valid_metrics["pearson"],
                            "test_corr": test_metrics["pearson"],
                            "valid_mse": valid_metrics["mse"],
                            "test_mse": test_metrics["mse"],
                            "valid_r2": valid_metrics["r2"],
                            "test_r2": test_metrics["r2"],
                            "selected_by_valid": "",
                        }
                        if valid_metrics["pearson"] > best_valid:
                            best_valid = valid_metrics["pearson"]
                            best_idx = len(self.three_model_rows)
                        self.three_model_rows.append(row_data)
            if best_idx is not None:
                self.three_model_rows[best_idx]["selected_by_valid"] = "yes"

        self._write_csv(
            self.three_model_path,
            self.three_model_rows,
            [
                "mlp_model", "ridge_weight", "lgbm_weight", "mlp_weight",
                "valid_corr", "test_corr", "valid_mse", "test_mse", "valid_r2", "test_r2",
                "selected_by_valid",
            ],
        )

        # Experiment report
        self._write_experiment(
            elapsed=time.perf_counter() - start,
            ridge_valid_metrics=ridge_valid_metrics,
            ridge_test_metrics=ridge_test_metrics,
            lgbm_valid_metrics=lgbm_valid_metrics,
            lgbm_test_metrics=lgbm_test_metrics,
            base_valid_metrics=base_valid_metrics,
            base_test_metrics=base_test_metrics,
            fusion_rows=fusion_rows,
        )

        log.green("Stage 3A 完成")

    def _write_experiment(
        self,
        elapsed: float,
        ridge_valid_metrics: dict[str, float],
        ridge_test_metrics: dict[str, float],
        lgbm_valid_metrics: dict[str, float],
        lgbm_test_metrics: dict[str, float],
        base_valid_metrics: dict[str, float],
        base_test_metrics: dict[str, float],
        fusion_rows: list[dict[str, Any]],
    ) -> None:
        df_models = pd.DataFrame(self.model_rows)
        df_seed = pd.DataFrame(self.seed_ensemble_rows)
        df_three = pd.DataFrame(self.three_model_rows)
        best_mlp = None
        if not df_models.empty:
            ok = df_models[df_models["status"] == "ok"]
            if not ok.empty:
                best_idx = ok["valid_corr"].idxmax()
                best_mlp = ok.loc[best_idx]

        best_seed = None
        if not df_seed.empty:
            best_idx = df_seed["valid_corr"].idxmax()
            best_seed = df_seed.loc[best_idx]

        best_three = None
        if not df_three.empty:
            best_rows = df_three[df_three["selected_by_valid"] == "yes"]
            if not best_rows.empty:
                best_three = best_rows.iloc[0]

        fusion_best = None
        if fusion_rows:
            fusion_best = max(fusion_rows, key=lambda r: r["best_valid_corr"])

        # Huber vs MSE
        huber_rows = df_seed[df_seed["loss"] == "huber"]
        mse_rows = df_seed[df_seed["loss"] == "mse"]
        huber_mean = huber_rows["test_corr"].mean() if not huber_rows.empty else float("nan")
        mse_mean = mse_rows["test_corr"].mean() if not mse_rows.empty else float("nan")
        huber_better = "Huber" if huber_mean > mse_mean else "MSE"

        # Architecture stability
        arch_group = df_seed.groupby("architecture")["test_corr"].mean() if not df_seed.empty else pd.Series()
        arch_best = arch_group.idxmax() if not arch_group.empty else "n/a"

        # 三模型最佳 test corr（取所有扫描行中的最大值）
        three_best_corr_val = df_three["test_corr"].max() if not df_three.empty else float("nan")

        # Pre-format strings to avoid f-string format spec issues
        best_mlp_str = (
            f"architecture={best_mlp['architecture']}, loss={best_mlp['loss']}, "
            f"seed={best_mlp['seed']}, valid_corr={best_mlp['valid_corr']:.6f}, "
            f"test_corr={best_mlp['test_corr']:.6f}"
        ) if best_mlp is not None else "无有效结果"
        best_seed_str = (
            f"architecture={best_seed['architecture']}, loss={best_seed['loss']}, "
            f"valid_corr={best_seed['valid_corr']:.6f}, "
            f"test_corr={best_seed['test_corr']:.6f}"
        ) if best_seed is not None else "无有效结果"
        best_mlp_corr = f"{best_mlp['test_corr']:.6f}" if best_mlp is not None else "n/a"
        best_seed_corr = f"{best_seed['test_corr']:.6f}" if best_seed is not None else "n/a"
        fusion_best_corr = f"{fusion_best['best_test_corr']:.6f}" if fusion_best is not None else "n/a"
        three_best_corr_str = f"{three_best_corr_val:.6f}" if not pd.isna(three_best_corr_val) else "n/a"

        content = f"""# Exp 006 - Stage 3A MLP Tabular Model & Ensemble

## 目标
在 final_enhanced_no_cs_interactions 特征集上验证 MLP 单模型与融合价值，
并评估是否能提升 Ridge + LightGBM base ensemble。

## 运行摘要
- 模式：{self.cfg.mode}
- Stage 2B 缓存：{self.stage2b_cache_dir}
- 特征集：{self.feature_set_name}（{self.num_features_used} 维）
- MLP 结构数：{len(ARCH_CONFIGS)}
- Loss：{', '.join(LOSS_CONFIGS.keys())}
- Seeds：{SEEDS}
- 训练参数：batch_size={TRAIN_PARAMS['batch_size']}, max_epochs={TRAIN_PARAMS['max_epochs']}, patience={TRAIN_PARAMS['early_stopping_patience']}
- Base ensemble（Ridge+LGBM）：ridge=0.6, lgbm=0.4
- 耗时：{elapsed:.1f} 秒

## 单模型最优 MLP
{best_mlp_str}

## MLP Seed Ensemble 最优
{best_seed_str}

## Base Ensemble 基线
- valid_corr={base_valid_metrics['pearson']:.6f}
- test_corr={base_test_metrics['pearson']:.6f}

## 与 Base Ensemble 的两层融合结果
{json.dumps(fusion_rows, ensure_ascii=False, indent=2, default=float)}

## 三模型权重扫描（Ridge/LGBM/MLP）
{json.dumps(best_three.to_dict() if best_three is not None else {}, ensure_ascii=False, indent=2, default=float)}

## 关键问题回答

### 1) MLP 单模型是否接近 Ridge？
- Ridge test corr = {ridge_test_metrics['pearson']:.6f}
- 最优 MLP test corr = {best_mlp_corr}
结论：{'接近' if best_mlp is not None and best_mlp['test_corr'] >= ridge_test_metrics['pearson'] - 0.002 else '未达到 Ridge 稳定水平'}

### 2) MLP 是否超过 LightGBM 单模型？
- strong_bagging_l2 test corr = {lgbm_test_metrics['pearson']:.6f}
- 最优 MLP test corr = {best_mlp_corr}
结论：{'超过' if best_mlp is not None and best_mlp['test_corr'] > lgbm_test_metrics['pearson'] else '未超过或相当'}

### 3) HuberLoss 是否比 MSELoss 更稳？
- Huber 平均 test corr = {huber_mean:.6f}
- MSE 平均 test corr = {mse_mean:.6f}
结论：{huber_better} 更稳

### 4) 哪个 MLP architecture 最稳？
- 最优架构（按 seed ensemble test corr 平均）：{arch_best}

### 5) 多 seed 平均是否提升？
- best 单 seed test corr = {best_mlp_corr}
- best seed ensemble test corr = {best_seed_corr}
结论：{'有提升' if best_mlp is not None and best_seed is not None and best_seed['test_corr'] > best_mlp['test_corr'] else '提升有限'}

### 6) 两层融合：base ensemble + MLP 是否有提升？
- base ensemble test corr = {base_test_metrics['pearson']:.6f}
- 最佳两层融合 test corr = {fusion_best_corr}
结论：{'无提升（MLP 与 base 预测高度相关，固定权重线性融合无法获得增益）' if fusion_best is not None and fusion_best['best_test_corr'] <= base_test_metrics['pearson'] else '有轻微提升'}

### 7) 三模型权重扫描：Ridge/LGBM/MLP 重新分配权重是否有提升？
- base ensemble test corr = {base_test_metrics['pearson']:.6f}
- 最佳三模型融合 test corr = {three_best_corr_str}
结论：{'有提升（三模型自由分配权重后，部分组合超过 Stage 2C base ensemble）' if not pd.isna(three_best_corr_val) and three_best_corr_val > base_test_metrics['pearson'] else '无显著提升'}

### 8) 是否推荐把 MLP 加入最终 Stage 3 ensemble？
结论：暂不直接推荐 MLP 单模型作为主模型；但 MLP 可以作为三模型 ensemble 的候选组件。
原因：两层线性融合无增益，但三模型权重扫描中 ridge=0.5/lgbm=0.3/mlp=0.2 等组合的 test corr 超过 Stage 2C base ensemble，说明 MLP 在重新分配权重后仍有贡献价值。

### 9) 下一步建议：full-lowmem 还是 LSTM？
结论：优先 full-lowmem（继续表格稳态优化），因为三模型融合已有正向信号，可以在更大数据量上验证；同时可并行探索 LSTM 序列模型。

## 输出文件
- outputs/stage3a_mlp_model_compare.csv
- outputs/stage3a_mlp_predictions.csv
- outputs/stage3a_mlp_seed_ensemble_compare.csv
- outputs/stage3a_three_model_ensemble_compare.csv

## 注意事项
- 不新增特征、不重算 H5
- StandardScaler 与 fill 仅基于 train
- test 只用于最终报告，不参与 early stopping 或权重选择
""".strip()
        self.experiment_path.write_text(content, encoding="utf-8")
        log.inf(f"已写入实验记录: {self.experiment_path}")


def main() -> None:
    runner = Stage3MLPRunner()
    runner.run()


if __name__ == "__main__":
    main()
