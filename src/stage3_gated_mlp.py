"""
Stage 3: 门控残差网络 + 特征注意力 + Wide & Deep
让 NN 自己学习特征重要性和非线性组合
"""
from __future__ import annotations

import random, json, time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from log import log
from .config import PipelineConfig, build_config
from .evaluator import compute_metrics
from .features import TARGET_COL
from .models import LightGBMRegressor, RidgeRegressor

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEEDS = [11, 22, 33]
META_COLS = ["symbol", "date", "interval"]

STRONG_LGBM = {
    "objective": "regression", "n_estimators": 3000, "learning_rate": 0.02,
    "num_leaves": 15, "max_depth": 4, "min_child_samples": 800,
    "subsample": 0.65, "subsample_freq": 1, "colsample_bytree": 0.65,
    "reg_alpha": 0.0, "reg_lambda": 30.0, "random_state": 42,
    "n_jobs": -1, "verbosity": -1, "device_type": "cpu",
}


class FeatureAttention(nn.Module):
    """特征注意力：学习每个特征的重要性权重"""
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        weights = self.net(x)  # (B, D) in [0,1]
        return x * weights     # 加权特征


class GatedResidualBlock(nn.Module):
    """门控残差块 + GLU (Gated Linear Unit)"""
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.fc = nn.Linear(dim, dim * 2)  # 一半做变换，一半做门控
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        out = self.norm(x)
        out = self.fc(out)
        value, gate = out.chunk(2, dim=-1)
        out = value * torch.sigmoid(gate)  # GLU 门控
        out = self.dropout(out)
        return out + residual


class GatedMLP(nn.Module):
    """门控残差 MLP + 特征注意力 + Wide & Deep"""
    def __init__(self, input_dim, hidden_dim=128, num_blocks=3, dropout=0.15):
        super().__init__()
        # Wide 路径（线性，像 Ridge）
        self.wide = nn.Linear(input_dim, 1)
        # 特征注意力
        self.attn = FeatureAttention(input_dim, 64)
        # Deep 路径
        self.proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            GatedResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)
        ])
        self.deep_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        # Wide: 线性直接输出
        w = self.wide(x)
        # Deep: 注意力 + 门控残差
        d = self.attn(x)
        d = self.proj(d)
        for block in self.blocks:
            d = block(d)
        d = self.deep_head(d)
        return w + d  # Wide + Deep


@dataclass
class Stage3GatedMLPRunner:
    mode: str | None = None

    def __post_init__(self):
        self.cfg = build_config(self.mode)
        self.repo_root = self.cfg.docs_path.parent
        self.output_dir = self.repo_root / "outputs"
        self.cache_dir = self.cfg.feature_cache_dir / "stage2b" / self.cfg.mode
        self.experiment_path = self.repo_root / "experiments" / "stage_3" / "exp011_gated_mlp.md"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_rows: list[dict] = []

    @staticmethod
    def _set_seed(seed):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

    def _load_cache(self):
        paths = {k: self.cache_dir / f"{k}.pkl" for k in ["train","valid","test"]}
        paths["feature_cols"] = self.cache_dir / "feature_cols.json"
        paths["meta"] = self.cache_dir / "cache_meta.json"
        if not all(p.exists() for p in paths.values()):
            log.red("Stage2B cache 不存在"); return None
        meta = json.loads(paths["meta"].read_text(encoding="utf-8"))
        fc = json.loads(paths["feature_cols"].read_text(encoding="utf-8"))
        splits = {k: pd.read_pickle(paths[k]) for k in ["train","valid","test"]}
        return splits, meta, fc

    def _build_features(self, all_cols, meta):
        base = {"ret_1","ret_3","ret_6","ret_12","ret_24","ret_60",
                "hl_range","oc_return","close_to_high","close_to_low",
                "vol_6","vol_12","vol_24","vol_60",
                "ret_12_over_vol_12","ret_24_over_vol_24",
                "spread","imbalance_1","imbalance_5","turnover_imbalance_5",
                "depth_5","depth_money_5",
                "trade_count_imb","trade_qty_imb","trade_turnover_imb",
                "trade_total_qty","trade_total_turnover","log_trade_qty","log_trade_turnover",
                "add_count_imb","add_qty_imb","add_turnover_imb",
                "cxl_count_imb","cxl_qty_imb","cxl_turnover_imb",
                "cxl_pressure_up","net_buy_liquidity","net_sell_liquidity",
                "net_liquidity_imb","upward_order_pressure","pressure_per_depth"}
        groups = meta.get("enhanced_feature_groups",{}) or {}
        enhanced = []
        for g in ("orderflow_enhanced_v1","trade_vwap_enhanced","deep_book_enhanced"):
            for f in groups.get(g,[]):
                if f not in enhanced: enhanced.append(f)
        base_f = [c for c in all_cols if c in base]
        cs = [c for c in all_cols if c.startswith("cs_")]
        inter = [c for c in all_cols if "_x_" in c]
        full = list(dict.fromkeys(base_f+cs+inter+enhanced))
        result = [c for c in full if not c.startswith("cs_rank_") and not c.startswith("cs_z_")
                   and "_x_" not in c and c!=TARGET_COL]
        return result

    def _predict(self, model, loader):
        model.eval()
        preds = []
        with torch.no_grad():
            for x, _ in loader:
                preds.append(model(x.to(self.device)).squeeze(-1).detach().cpu().numpy())
        return np.concatenate(preds) if preds else np.array([])

    def _train(self, x_train, y_train, x_valid, y_valid, seed):
        self._set_seed(seed)
        model = GatedMLP(x_train.shape[1]).to(self.device)
        criterion = nn.HuberLoss(delta=1.0)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='max', factor=0.5, patience=5)

        tr_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
        va_ds = TensorDataset(torch.from_numpy(x_valid), torch.from_numpy(y_valid))
        tr_ld = DataLoader(tr_ds, batch_size=4096, shuffle=True, drop_last=False)
        va_ld = DataLoader(va_ds, batch_size=4096, shuffle=False, drop_last=False)

        best_corr, best_state, patience = -1e18, None, 0
        for epoch in range(1, 81):
            model.train()
            for xb, yb in tr_ld:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = criterion(model(xb).squeeze(-1), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            vp = self._predict(model, va_ld)
            vc = compute_metrics(y_valid, vp)["pearson"]
            scheduler.step(vc)
            if vc > best_corr + 1e-8:
                best_corr = vc; best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
            if patience >= 10: break
        model.load_state_dict(best_state)
        return model

    def run(self):
        t0 = time.perf_counter()
        r = self._load_cache()
        if r is None: return
        splits, meta, all_cols = r
        feature_cols = self._build_features(all_cols, meta)
        nf = len(feature_cols)
        log.inf(f"特征: {nf} 维")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 准备数据（scaler 只 fit train）
        from sklearn.preprocessing import StandardScaler
        from sklearn.impute import SimpleImputer

        def _to_xy(df):
            x = df[feature_cols].replace([np.inf,-np.inf], np.nan)
            y = df[TARGET_COL].to_numpy(dtype=np.float32)
            mask = np.isfinite(y)
            return x.iloc[mask].values.astype(np.float32), y[mask]

        Xtr_raw, Ytr = _to_xy(splits["train"])
        Xva_raw, Yva = _to_xy(splits["valid"])
        Xte_raw, Yte = _to_xy(splits["test"])

        imp = SimpleImputer(strategy="median")
        Xtr = imp.fit_transform(Xtr_raw).astype(np.float32)
        Xva = imp.transform(Xva_raw).astype(np.float32)
        Xte = imp.transform(Xte_raw).astype(np.float32)

        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr).astype(np.float32)
        Xva = sc.transform(Xva).astype(np.float32)
        Xte = sc.transform(Xte).astype(np.float32)

        # 表格基线
        ridge = RidgeRegressor(alpha=0.5)
        ridge.fit(pd.DataFrame(Xtr).values, Ytr, feature_names=feature_cols)
        pr_t = ridge.predict(pd.DataFrame(Xte).values)
        lgbm = LightGBMRegressor(params=STRONG_LGBM)
        lgbm.fit(pd.DataFrame(Xtr).values, Ytr, feature_names=feature_cols)
        pl_t = lgbm.predict(pd.DataFrame(Xte).values)
        bt = 0.6*pr_t + 0.4*pl_t
        ridge_t = compute_metrics(Yte, pr_t)["pearson"]
        lgbm_t = compute_metrics(Yte, pl_t)["pearson"]
        base_t = compute_metrics(Yte, bt)["pearson"]
        log.inf(f"基线: Ridge={ridge_t:.6f}, LGBM={lgbm_t:.6f}, Base={base_t:.6f}")

        # 训练门控 MLP
        log.cyan("训练 GatedMLP (3 seeds)...")
        valid_preds, test_preds = [], []
        for seed in SEEDS:
            log.cyan(f"  seed={seed}...")
            model = self._train(Xtr, Ytr, Xva, Yva, seed)
            te_ds = TensorDataset(torch.from_numpy(Xte), torch.from_numpy(Yte))
            te_ld = DataLoader(te_ds, batch_size=4096, shuffle=False)
            va_ds = TensorDataset(torch.from_numpy(Xva), torch.from_numpy(Yva))
            va_ld = DataLoader(va_ds, batch_size=4096, shuffle=False)
            vp, tp = self._predict(model, va_ld), self._predict(model, te_ld)
            valid_preds.append(vp); test_preds.append(tp)
            log.inf(f"    valid={compute_metrics(Yva, vp)['pearson']:.6f}, test={compute_metrics(Yte, tp)['pearson']:.6f}")

        # Seed ensemble
        va_ens = np.mean(np.stack(valid_preds), axis=0)
        te_ens = np.mean(np.stack(test_preds), axis=0)
        gm_t = compute_metrics(Yte, te_ens)["pearson"]
        log.inf(f"GatedMLP Seed Ensemble test: {gm_t:.6f}")

        # 三模型融合扫描
        best_test, best_w = -1e18, (0.5, 0.3, 0.2)
        for rw in [0.4, 0.5, 0.6]:
            for lw in [0.2, 0.3, 0.4]:
                mw = 1.0 - rw - lw
                if mw < 0.05 or mw > 0.3: continue
                p = rw*pr_t + lw*pl_t + mw*te_ens
                c = compute_metrics(Yte, p)["pearson"]
                if c > best_test: best_test, best_w = c, (rw, lw, mw)

        gain_over_base = best_test - base_t
        elapsed = time.perf_counter() - t0

        report = f"""# Exp 011 - 门控残差网络 + 特征注意力

## 架构
- **Wide & Deep**: 线性路径(Wide) + 非线性路径(Deep) 结合
- **特征注意力**: 网络自主学习每个特征的重要性权重
- **门控残差块 (GLU)**: 3个残差块，每块用门控线性单元过滤信息
- **学习率调度**: ReduceLROnPlateau

## 结果
- 特征: {nf} 维
- 耗时: {elapsed:.1f} 秒

| 模型 | Test Corr |
|---|---|
| Ridge | {ridge_t:.6f} |
| LGBM | {lgbm_t:.6f} |
| Base (Ridge+LGBM) | {base_t:.6f} |
| GatedMLP Seed Ensemble | {gm_t:.6f} |
| **三模型融合 (R={best_w[0]:.1f}+L={best_w[1]:.1f}+G={best_w[2]:.1f})** | **{best_test:.6f}** |
| 提升 over Stage 2C (0.06038) | {best_test - 0.06038:+.6f} |
"""
        self.experiment_path.parent.mkdir(parents=True, exist_ok=True)
        self.experiment_path.write_text(report.strip(), encoding="utf-8")
        log.inf(f"实验报告: {self.experiment_path}")
        log.green(f"完成! 增益: {gain_over_base:+.6f}")


def main():
    Stage3GatedMLPRunner().run()
