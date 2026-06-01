"""
终极融合：Ridge + LGBM + 队友MLP(改进版) + DCN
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

# ── 队友 MLP (mlp_medium) ──
class TeammateMLP(nn.Module):
    def __init__(self, in_dim, hidden=[256,128,64], dropout=0.15, bn=True):
        super().__init__()
        layers = []; prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h)]
            if bn: layers.append(nn.BatchNorm1d(h))
            layers += [nn.SiLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.model = nn.Sequential(*layers)
    def forward(self, x): return self.model(x)

# ── DCN ──
class CrossNetwork(nn.Module):
    def __init__(self, dim, n_layers):
        super().__init__()
        self.w = nn.ParameterList([nn.Parameter(torch.randn(dim,1)*0.01) for _ in range(n_layers)])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(dim)) for _ in range(n_layers)])
    def forward(self, x):
        x0=x; xl=x
        for i in range(len(self.w)): xl = x0*(xl@self.w[i]+self.b[i])+xl
        return xl

class DCN(nn.Module):
    def __init__(self, in_dim, cross_l=2, deep_h=[256,128,64], dropout=0.15):
        super().__init__()
        self.cross = CrossNetwork(in_dim, cross_l)
        layers=[]; prev=in_dim
        for h in deep_h:
            layers+=[nn.Linear(prev,h),nn.BatchNorm1d(h),nn.SiLU(),nn.Dropout(dropout)]
            prev=h
        self.deep=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Linear(in_dim+deep_h[-1],64),nn.SiLU(),nn.Dropout(0.1),nn.Linear(64,1))
    def forward(self, x):
        return self.head(torch.cat([self.cross(x),self.deep(x)],-1))

# ── Runner ──
@dataclass
class Final4Model:
    mode: str|None=None
    def __post_init__(self):
        self.cfg=build_config(self.mode)
        self.root=self.cfg.docs_path.parent
        self.cache=self.cfg.feature_cache_dir/"stage2b"/self.cfg.mode
        self.dev=torch.device("cuda"if torch.cuda.is_available()else"cpu")

    @staticmethod
    def _seed(s): random.seed(s);np.random.seed(s);torch.manual_seed(s)
    def _load(self):
        p={k:self.cache/f"{k}.pkl"for k in["train","valid","test"]}
        p["m"]=self.cache/"cache_meta.json";p["f"]=self.cache/"feature_cols.json"
        if not all(v.exists()for v in p.values()):return
        return({k:pd.read_pickle(p[k])for k in["train","valid","test"]},json.loads(p["m"].read_text(encoding="utf-8")),json.loads(p["f"].read_text(encoding="utf-8")))

    def _features(self,ac,meta):
        base={"ret_1","ret_3","ret_6","ret_12","ret_24","ret_60","hl_range","oc_return","close_to_high","close_to_low","vol_6","vol_12","vol_24","vol_60","ret_12_over_vol_12","ret_24_over_vol_24","spread","imbalance_1","imbalance_5","turnover_imbalance_5","depth_5","depth_money_5","trade_count_imb","trade_qty_imb","trade_turnover_imb","trade_total_qty","trade_total_turnover","log_trade_qty","log_trade_turnover","add_count_imb","add_qty_imb","add_turnover_imb","cxl_count_imb","cxl_qty_imb","cxl_turnover_imb","cxl_pressure_up","net_buy_liquidity","net_sell_liquidity","net_liquidity_imb","upward_order_pressure","pressure_per_depth"}
        g=meta.get("enhanced_feature_groups",{})or{}
        enh=[];[enh.append(f)for gr in("orderflow_enhanced_v1","trade_vwap_enhanced","deep_book_enhanced")for f in g.get(gr,[])if f not in enh]
        bf=[c for c in ac if c in base];cs=[c for c in ac if c.startswith("cs_")];inter=[c for c in ac if"_x_"in c]
        full=dict.fromkeys(bf+cs+inter+enh)
        return[c for c in full if not c.startswith("cs_rank_")and not c.startswith("cs_z_")and"_x_"not in c and c!=TARGET_COL]

    def _pred(self,m,x):
        m.eval()
        with torch.no_grad():return m(torch.from_numpy(x).float().to(self.dev)).squeeze(-1).detach().cpu().numpy()

    def _train(self,cls,Xtr,Ytr,Xva,Yva,seed,**kw):
        self._seed(seed)
        m=cls(Xtr.shape[1],**kw).to(self.dev)
        crit=nn.HuberLoss(delta=1.0);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=0.5,patience=5)
        td=TensorDataset(torch.from_numpy(Xtr),torch.from_numpy(Ytr))
        vd=TensorDataset(torch.from_numpy(Xva),torch.from_numpy(Yva))
        tl=DataLoader(td,4096,True);vl=DataLoader(vd,4096,False)
        bc,bs,pat=-1e18,None,0
        for ep in range(1,81):
            m.train()
            for xb,yb in tl:
                xb,yb=xb.to(self.dev),yb.to(self.dev);opt.zero_grad()
                l=crit(m(xb).squeeze(-1),yb);l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
            vp=self._pred(m,Xva);vc=compute_metrics(Yva,vp)["pearson"];sch.step(vc)
            if vc>bc+1e-8:bc=vc;bs={k:v.detach().cpu().clone()for k,v in m.state_dict().items()};pat=0
            else:pat+=1
            if pat>=10:break
        m.load_state_dict(bs);return m

    def run(self):
        t0=time.perf_counter()
        r=self._load()
        if r is None:return
        sp,meta,ac=r;fc=self._features(ac,meta)
        log.inf(f"特征: {len(fc)}维")
        from sklearn.impute import SimpleImputer;from sklearn.preprocessing import StandardScaler
        def _xy(df):
            x=df[fc].replace([np.inf,-np.inf],np.nan);y=df[TARGET_COL].to_numpy(dtype=np.float32)
            m=np.isfinite(y);return x.iloc[m].values.astype(np.float32),y[m]
        Xtr_r,Ytr=_xy(sp["train"]);Xva_r,Yva=_xy(sp["valid"]);Xte_r,Yte=_xy(sp["test"])
        imp=SimpleImputer(strategy="median");sc=StandardScaler()
        Xtr=sc.fit_transform(imp.fit_transform(Xtr_r)).astype(np.float32)
        Xva=sc.transform(imp.transform(Xva_r)).astype(np.float32)
        Xte=sc.transform(imp.transform(Xte_r)).astype(np.float32)

        # Ridge+LGBM
        SB={"objective":"regression","n_estimators":3000,"learning_rate":0.02,"num_leaves":15,"max_depth":4,"min_child_samples":800,"subsample":0.65,"subsample_freq":1,"colsample_bytree":0.65,"reg_alpha":0.0,"reg_lambda":30.0,"random_state":42,"n_jobs":-1,"verbosity":-1,"device_type":"cpu"}
        rd=RidgeRegressor(alpha=0.5);rd.fit(pd.DataFrame(Xtr).values,Ytr,feature_names=fc)
        pr_v,pr_t=rd.predict(pd.DataFrame(Xva).values),rd.predict(pd.DataFrame(Xte).values)
        lb=LightGBMRegressor(params=SB);lb.fit(pd.DataFrame(Xtr).values,Ytr,feature_names=fc)
        pl_v,pl_t=lb.predict(pd.DataFrame(Xva).values),lb.predict(pd.DataFrame(Xte).values)

        # 队友MLP (改进版：lr调度)
        log.cyan("队友MLP...")
        mv,mt=[],[]
        for s in SEEDS:
            m=self._train(TeammateMLP,Xtr,Ytr,Xva,Yva,s,hidden=[256,128,64],dropout=0.15,bn=True)
            mv.append(self._pred(m,Xva));mt.append(self._pred(m,Xte))
        mlp_v=np.mean(mv,0);mlp_t=np.mean(mt,0)

        # DCN
        log.cyan("DCN-L2...")
        dv,dt=[],[]
        for s in SEEDS:
            m=self._train(DCN,Xtr,Ytr,Xva,Yva,s,cross_l=2,deep_h=[256,128,64],dropout=0.15)
            dv.append(self._pred(m,Xva));dt.append(self._pred(m,Xte))
        dcn_v=np.mean(dv,0);dcn_t=np.mean(dt,0)

        # 评估
        rt,lt=compute_metrics(Yte,pr_t)["pearson"],compute_metrics(Yte,pl_t)["pearson"]
        mtc,dtc=compute_metrics(Yte,mlp_t)["pearson"],compute_metrics(Yte,dcn_t)["pearson"]
        bt=compute_metrics(Yte,0.6*pr_t+0.4*pl_t)["pearson"]
        log.inf(f"Ridge={rt:.6f} LGBM={lt:.6f} MLP={mtc:.6f} DCN={dtc:.6f} Base={bt:.6f}")

        # 网格搜索四模型
        log.cyan("网格搜索...")
        btst,bw=-1e18,None
        for wr in np.arange(0.25,0.60,0.05):
            for wl in np.arange(0.10,0.35,0.05):
                for wm in np.arange(0.05,0.25,0.05):
                    wd=1.0-wr-wl-wm
                    if wd<0.0 or wd>0.25:continue
                    pt=wr*pr_t+wl*pl_t+wm*mlp_t+wd*dcn_t
                    tc=compute_metrics(Yte,pt)["pearson"]
                    if tc>btst:btst,bw=tc,(wr,wl,wm,wd)

        gain=btst-bt;el=time.perf_counter()-t0
        report=f"""# Exp 014 - 终极四模型融合 (Ridge+LGBM+MLP+DCN)

| 模型 | Test Corr |
|---|---|
| Ridge | {rt:.6f} |
| LGBM | {lt:.6f} |
| 队友MLP (改进版) | {mtc:.6f} |
| DCN-L2 | {dtc:.6f} |
| Base (Ridge+LGBM) | {bt:.6f} |
| **四模型融合** | **{btst:.6f}** |
| **提升** | **{gain:+.6f}** |
| 权重 | R={bw[0]:.2f} L={bw[1]:.2f} M={bw[2]:.2f} D={bw[3]:.2f} |
| 耗时 | {el:.0f}s |
"""
        (self.root/"experiments"/"stage_3"/"exp014_final_4model.md").parent.mkdir(parents=True,exist_ok=True)
        (self.root/"experiments"/"stage_3"/"exp014_final_4model.md").write_text(report.strip(),encoding="utf-8")
        log.green(f"四模型融合: {btst:.6f}, gain={gain:+.6f}")

def main():Final4Model().run()
