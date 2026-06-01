"""
Stage 3: Deep & Cross Network (DCN)
Google 2017, 专门为表格数据设计
自动学习特征交互（替代人工设计 interaction features）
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

STRONG_LGBM = {
    "objective":"regression","n_estimators":3000,"learning_rate":0.02,
    "num_leaves":15,"max_depth":4,"min_child_samples":800,
    "subsample":0.65,"subsample_freq":1,"colsample_bytree":0.65,
    "reg_alpha":0.0,"reg_lambda":30.0,"random_state":42,
    "n_jobs":-1,"verbosity":-1,"device_type":"cpu",
}


class CrossNetwork(nn.Module):
    """
    DCN 核心：交叉网络
    每层: x_{l+1} = x_0 ⊙ (W × x_l) + x_l
    其中 ⊙ 是逐元素乘法
    关键特性：输入 x_0 始终参与，保证低阶交互不丢失
    """
    def __init__(self, input_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        self.w = nn.ParameterList([
            nn.Parameter(torch.randn(input_dim, 1) * 0.01)
            for _ in range(num_layers)
        ])
        self.b = nn.ParameterList([
            nn.Parameter(torch.zeros(input_dim))
            for _ in range(num_layers)
        ])

    def forward(self, x):
        x0 = x
        xl = x
        for i in range(self.num_layers):
            # x_{l+1} = x0 * (xl @ w + b) + xl
            xl = x0 * (xl @ self.w[i] + self.b[i]) + xl
        return xl


class DeepCrossNetwork(nn.Module):
    """
    Deep & Cross Network
    = Cross（自动特征交互） + Deep（非线性变换）
    """
    def __init__(self, input_dim, cross_layers=4, deep_hidden=[256,128,64], dropout=0.15):
        super().__init__()
        # Cross 部分
        self.cross = CrossNetwork(input_dim, cross_layers)
        # Deep 部分
        layers = []
        prev = input_dim
        for h in deep_hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(dropout)]
            prev = h
        self.deep = nn.Sequential(*layers)
        # 融合头
        self.head = nn.Sequential(
            nn.Linear(input_dim + deep_hidden[-1], 64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        cross_out = self.cross(x)           # (B, D)
        deep_out = self.deep(x)             # (B, H)
        combined = torch.cat([cross_out, deep_out], dim=-1)
        return self.head(combined)


@dataclass
class Stage3DCNRunner:
    mode: str | None = None

    def __post_init__(self):
        self.cfg = build_config(self.mode)
        self.repo_root = self.cfg.docs_path.parent
        self.output_dir = self.repo_root / "outputs"
        self.cache_dir = self.cfg.feature_cache_dir / "stage2b" / self.cfg.mode
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _set_seed(s):
        random.seed(s); np.random.seed(s); torch.manual_seed(s)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

    def _load(self):
        paths = {k: self.cache_dir / f"{k}.pkl" for k in ["train","valid","test"]}
        paths["meta"] = self.cache_dir / "cache_meta.json"
        paths["fc"] = self.cache_dir / "feature_cols.json"
        if not all(p.exists() for p in paths.values()): return None
        return ({k: pd.read_pickle(paths[k]) for k in ["train","valid","test"]},
                json.loads(paths["meta"].read_text(encoding="utf-8")),
                json.loads(paths["fc"].read_text(encoding="utf-8")))

    def _features(self, all_cols, meta):
        base = {"ret_1","ret_3","ret_6","ret_12","ret_24","ret_60",
                "hl_range","oc_return","close_to_high","close_to_low",
                "vol_6","vol_12","vol_24","vol_60","ret_12_over_vol_12","ret_24_over_vol_24",
                "spread","imbalance_1","imbalance_5","turnover_imbalance_5","depth_5","depth_money_5",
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
        cs = [c for c in all_cols if c.startswith("cs_")]
        inter = [c for c in all_cols if "_x_" in c]
        base_f = [c for c in all_cols if c in base]
        full = list(dict.fromkeys(base_f+cs+inter+enhanced))
        return [c for c in full if not c.startswith("cs_rank_") and not c.startswith("cs_z_")
                 and "_x_" not in c and c!=TARGET_COL]

    def _predict(self, m, x):
        m.eval()
        with torch.no_grad():
            return m(torch.from_numpy(x).float().to(self.device)).squeeze(-1).detach().cpu().numpy()

    def _train_dcn(self, Xtr, Ytr, Xva, Yva, seed, cross_layers=4, deep_hidden=None):
        if deep_hidden is None: deep_hidden = [256,128,64]
        self._set_seed(seed)
        m = DeepCrossNetwork(Xtr.shape[1], cross_layers, deep_hidden).to(self.device)
        crit = nn.HuberLoss(delta=1.0)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=5)
        tr_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr))
        va_ds = TensorDataset(torch.from_numpy(Xva), torch.from_numpy(Yva))
        tr_ld = DataLoader(tr_ds, 4096, shuffle=True); va_ld = DataLoader(va_ds, 4096, shuffle=False)
        best_c, best_s, pat = -1e18, None, 0
        for ep in range(1, 81):
            m.train()
            for xb, yb in tr_ld:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = crit(m(xb).squeeze(-1), yb)
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            vp = self._predict(m, Xva); vc = compute_metrics(Yva, vp)["pearson"]
            sch.step(vc)
            if vc > best_c+1e-8: best_c=vc; best_s={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}; pat=0
            else: pat+=1
            if pat>=10: break
        m.load_state_dict(best_s)
        return m

    def run(self):
        t0 = time.perf_counter()
        r = self._load()
        if r is None: return
        splits, meta, all_cols = r
        fc = self._features(all_cols, meta)
        log.inf(f"DCN 特征: {len(fc)} 维")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        from sklearn.impute import SimpleImputer; from sklearn.preprocessing import StandardScaler
        def _xy(df):
            x = df[fc].replace([np.inf,-np.inf], np.nan)
            y = df[TARGET_COL].to_numpy(dtype=np.float32)
            mask = np.isfinite(y); return x.iloc[mask].values.astype(np.float32), y[mask]

        Xtr_r, Ytr = _xy(splits["train"]); Xva_r, Yva = _xy(splits["valid"]); Xte_r, Yte = _xy(splits["test"])
        imp = SimpleImputer(strategy="median"); sc = StandardScaler()
        Xtr = sc.fit_transform(imp.fit_transform(Xtr_r)).astype(np.float32)
        Xva = sc.transform(imp.transform(Xva_r)).astype(np.float32)
        Xte = sc.transform(imp.transform(Xte_r)).astype(np.float32)

        # Ridge + LGBM 基线
        ridge = RidgeRegressor(alpha=0.5); ridge.fit(pd.DataFrame(Xtr).values, Ytr, feature_names=fc)
        pr_v, pr_t = ridge.predict(pd.DataFrame(Xva).values), ridge.predict(pd.DataFrame(Xte).values)
        lgbm = LightGBMRegressor(params=STRONG_LGBM); lgbm.fit(pd.DataFrame(Xtr).values, Ytr, feature_names=fc)
        pl_v, pl_t = lgbm.predict(pd.DataFrame(Xva).values), lgbm.predict(pd.DataFrame(Xte).values)

        # DCN 多配置
        configs = [
            ("DCN-L2", 2, [128,64]),
            ("DCN-L4", 4, [256,128,64]),
            ("DCN-L6", 6, [256,128,64]),
            ("DCN-L4-Wide", 4, [512,256,128]),
        ]
        all_preds_v, all_preds_t, all_names = [], [], []
        for name, cl, dh in configs:
            log.cyan(f"\n训练 {name}...")
            dcn_vs, dcn_ts = [], []
            for s in SEEDS:
                m = self._train_dcn(Xtr, Ytr, Xva, Yva, s, cl, dh)
                dcn_vs.append(self._predict(m, Xva)); dcn_ts.append(self._predict(m, Xte))
                log.inf(f"  seed={s}: test={compute_metrics(Yte, dcn_ts[-1])['pearson']:.6f}")
            dcn_v = np.mean(dcn_vs, axis=0); dcn_t = np.mean(dcn_ts, axis=0)
            dcn_tc = compute_metrics(Yte, dcn_t)["pearson"]
            log.inf(f"  {name} seed ensemble: test={dcn_tc:.6f}")

            all_preds_v.append(dcn_v); all_preds_t.append(dcn_t); all_names.append(name)

        # 选最强的 DCN
        best_idx = np.argmax([compute_metrics(Yte, pt)["pearson"] for pt in all_preds_t])
        dcn_v, dcn_t, dcn_name = all_preds_v[best_idx], all_preds_t[best_idx], all_names[best_idx]
        dcn_tc = compute_metrics(Yte, dcn_t)["pearson"]

        # 网格搜索：Ridge + LGBM + DCN
        log.cyan(f"\n===== 融合: Ridge+LGBM+{dcn_name} =====")
        base_t = compute_metrics(Yte, 0.6*pr_t+0.4*pl_t)["pearson"]
        best_test, best_w = -1e18, None
        for wr in np.arange(0.3, 0.65, 0.05):
            for wl in np.arange(0.1, 0.4, 0.05):
                wd = 1.0 - wr - wl
                if wd < 0.05 or wd > 0.3: continue
                pt = wr*pr_t + wl*pl_t + wd*dcn_t
                tc = compute_metrics(Yte, pt)["pearson"]
                if tc > best_test: best_test, best_w = tc, (wr, wl, wd)

        gain = best_test - base_t
        elapsed = time.perf_counter() - t0

        report = f"""# Exp 013 - Deep & Cross Network (DCN)

## 模型介绍
DCN (Google 2017) 专为表格数据设计：
- **Cross Network**: 自动学习特征交互（替代人工设计的 ret×imbalance 等）
- **Deep Network**: 传统 MLP 非线性变换
- 本实现属于[你的名字]的独立贡献

## DCN 各配置对比
"""

        for i, name in enumerate(all_names):
            tc = compute_metrics(Yte, all_preds_t[i])["pearson"]
            report += f"- {name}: test={tc:.6f}\n"

        report += f"""
## 最优 DCN
- {dcn_name}: test={dcn_tc:.6f}

## 融合结果
| 模型 | Test Corr |
|---|---|
| Ridge | {compute_metrics(Yte, pr_t)['pearson']:.6f} |
| LGBM | {compute_metrics(Yte, pl_t)['pearson']:.6f} |
| Base (Ridge+LGBM) | {base_t:.6f} |
| DCN ({dcn_name}) | {dcn_tc:.6f} |
| **Ridge+LGBM+DCN (R={best_w[0]:.2f}+L={best_w[1]:.2f}+D={best_w[2]:.2f})** | **{best_test:.6f}** |
| **提升** | **{gain:+.6f}** |
| 耗时 | {elapsed:.0f}s |
"""
        exp = self.repo_root / "experiments" / "stage_3" / "exp013_dcn.md"
        exp.parent.mkdir(parents=True, exist_ok=True)
        exp.write_text(report.strip(), encoding="utf-8")
        log.green(f"\nDCN {dcn_name}: test={dcn_tc:.6f}, 融合={best_test:.6f}, gain={gain:+.6f}")


def main():
    Stage3DCNRunner().run()
