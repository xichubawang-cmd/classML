"""
训一次，存永久：训练所有模型并缓存预测结果。
以后融合脚本直接读缓存，无需重复训练。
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
from .predict_cache import PredictCache

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEEDS = [11, 22, 33]

# ── 模型定义 ──

class TeammateMLP(nn.Module):
    def __init__(self, in_dim, hidden=[256,128,64], dropout=0.15, bn=True):
        super().__init__()
        layers=[]; prev=in_dim
        for h in hidden:
            layers+=[nn.Linear(prev,h)]
            if bn:layers.append(nn.BatchNorm1d(h))
            layers+=[nn.SiLU(),nn.Dropout(dropout)]; prev=h
        layers.append(nn.Linear(prev,1)); self.model=nn.Sequential(*layers)
    def forward(self,x):return self.model(x)

class CrossNetwork(nn.Module):
    def __init__(self,dim,n):
        super().__init__()
        self.w=nn.ParameterList([nn.Parameter(torch.randn(dim,1)*0.01)for _ in range(n)])
        self.b=nn.ParameterList([nn.Parameter(torch.zeros(dim))for _ in range(n)])
    def forward(self,x):
        x0=x;xl=x
        for i in range(len(self.w)):xl=x0*(xl@self.w[i]+self.b[i])+xl
        return xl

class DCN(nn.Module):
    def __init__(self,in_dim,cross_l=2,deep_h=[256,128,64],dropout=0.15):
        super().__init__()
        self.cross=CrossNetwork(in_dim,cross_l)
        layers=[];prev=in_dim
        for h in deep_h:
            layers+=[nn.Linear(prev,h),nn.BatchNorm1d(h),nn.SiLU(),nn.Dropout(dropout)];prev=h
        self.deep=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Linear(in_dim+deep_h[-1],64),nn.SiLU(),nn.Dropout(0.1),nn.Linear(64,1))
    def forward(self,x):return self.head(torch.cat([self.cross(x),self.deep(x)],-1))

class GatedMLP(nn.Module):
    def __init__(self,in_dim,h=128,blocks=3,dropout=0.15):
        super().__init__()
        self.wide=nn.Linear(in_dim,1)
        self.attn=nn.Sequential(nn.Linear(in_dim,64),nn.SiLU(),nn.Linear(64,in_dim),nn.Sigmoid())
        self.proj=nn.Linear(in_dim,h)
        self.blocks=nn.ModuleList()
        for _ in range(blocks):
            block=nn.Module()
            block.fc=nn.Linear(h,h*2);block.norm=nn.LayerNorm(h);block.drop=nn.Dropout(dropout)
            self.blocks.append(block)
        self.head=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,x):
        w=self.wide(x);d=self.attn(x)*x;d=self.proj(d)
        for b in self.blocks:
            r=d;o=b.norm(d);v,g=b.fc(o).chunk(2,-1);d=r+b.drop(v*torch.sigmoid(g))
        return w+self.head(d)


@dataclass
class TrainAll:
    mode:str|None=None
    def __post_init__(self):
        self.cfg=build_config(self.mode)
        self.root=self.cfg.docs_path.parent
        self.cache=self.cfg.feature_cache_dir/"stage2b"/self.cfg.mode
        self.pcache=PredictCache(self.cfg.feature_cache_dir/"predictions"/self.cfg.mode)
        self.dev=torch.device("cuda"if torch.cuda.is_available()else"cpu")

    @staticmethod
    def _seed(s):random.seed(s);np.random.seed(s);torch.manual_seed(s)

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

    def _train_nn(self,cls,Xtr,Ytr,Xva,Yva,seed,**kw):
        self._seed(seed);m=cls(Xtr.shape[1],**kw).to(self.dev)
        crit=nn.HuberLoss(delta=1.0);opt=torch.optim.AdamW(m.parameters(),lr=3e-4,weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=0.5,patience=5)
        td=TensorDataset(torch.from_numpy(Xtr),torch.from_numpy(Ytr));vd=TensorDataset(torch.from_numpy(Xva),torch.from_numpy(Yva))
        tl=DataLoader(td,4096,True);vl=DataLoader(vd,4096,False)
        bc,bs,pat=-1e18,None,0
        for ep in range(1,81):
            m.train()
            for xb,yb in tl:xb,yb=xb.to(self.dev),yb.to(self.dev);opt.zero_grad();l=crit(m(xb).squeeze(-1),yb);l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.0);opt.step()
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
        Xtr_sc=sc.fit_transform(imp.fit_transform(Xtr_r)).astype(np.float32)
        Xva_sc=sc.transform(imp.transform(Xva_r)).astype(np.float32)
        Xte_sc=sc.transform(imp.transform(Xte_r)).astype(np.float32)
        Xtr_raw=imp.fit_transform(Xtr_r).astype(np.float32)
        Xva_raw=imp.transform(Xva_r).astype(np.float32)
        Xte_raw=imp.transform(Xte_r).astype(np.float32)

        # ── 对每个模型: 如果缓存存在就跳过，否则训练 ──
        def _train_or_skip(name, train_fn):
            if self.pcache.exists(name):
                log.cyan(f"跳过 {name}（已有缓存）")
                return True
            log.cyan(f"训练 {name}...")
            ok = train_fn()
            if ok:
                log.green(f"  {name} 完成并缓存")
            return ok

        # Ridge
        def _train_ridge():
            from sklearn.linear_model import Ridge
            m=Ridge(alpha=0.5,fit_intercept=True)
            m.fit(pd.DataFrame(Xtr_sc).values,Ytr)
            pv=m.predict(pd.DataFrame(Xva_sc).values);pt=m.predict(pd.DataFrame(Xte_sc).values)
            log.inf(f"  test={compute_metrics(Yte,pt)['pearson']:.6f}")
            self.pcache.save("Ridge",valid_pred=pv,test_pred=pt,y_valid=Yva,y_test=Yte)
            return True
        _train_or_skip("Ridge",_train_ridge)

        # ElasticNet
        def _train_en():
            from sklearn.linear_model import ElasticNet
            m=ElasticNet(alpha=0.001,l1_ratio=0.5,max_iter=5000)
            m.fit(pd.DataFrame(Xtr_sc).values,Ytr)
            pv=m.predict(pd.DataFrame(Xva_sc).values);pt=m.predict(pd.DataFrame(Xte_sc).values)
            log.inf(f"  test={compute_metrics(Yte,pt)['pearson']:.6f}")
            self.pcache.save("ElasticNet",valid_pred=pv,test_pred=pt)
            return True
        _train_or_skip("ElasticNet",_train_en)

        # LGBM
        def _train_lgbm():
            SB={"objective":"regression","n_estimators":3000,"learning_rate":0.02,"num_leaves":15,"max_depth":4,"min_child_samples":800,"subsample":0.65,"subsample_freq":1,"colsample_bytree":0.65,"reg_alpha":0.0,"reg_lambda":30.0,"random_state":42,"n_jobs":-1,"verbosity":-1,"device_type":"cpu"}
            m=LightGBMRegressor(params=SB)
            m.fit(pd.DataFrame(Xtr_raw).values,Ytr,feature_names=fc)
            pv=m.predict(pd.DataFrame(Xva_raw).values);pt=m.predict(pd.DataFrame(Xte_raw).values)
            log.inf(f"  test={compute_metrics(Yte,pt)['pearson']:.6f}")
            self.pcache.save("LGBM",valid_pred=pv,test_pred=pt)
            return True
        _train_or_skip("LGBM",_train_lgbm)

        # CatBoost
        def _train_cb():
            try:
                from catboost import CatBoostRegressor
                n_cb=max(50000,int(len(Xtr_raw)*0.10))
                idx=np.random.RandomState(42).choice(len(Xtr_raw),n_cb,replace=False)
                m=CatBoostRegressor(iterations=500,learning_rate=0.05,depth=4,l2_leaf_reg=30,subsample=0.65,random_seed=42,verbose=False,thread_count=-1)
                m.fit(Xtr_raw[idx],Ytr[idx])
                pv=m.predict(Xva_raw);pt=m.predict(Xte_raw)
                log.inf(f"  test={compute_metrics(Yte,pt)['pearson']:.6f}")
                self.pcache.save("CatBoost",valid_pred=pv,test_pred=pt)
                return True
            except Exception as e:log.yellow(f"CatBoost fail: {e}");return False
        _train_or_skip("CatBoost",_train_cb)

        # RandomForest
        def _train_rf():
            from sklearn.ensemble import RandomForestRegressor
            n_rf=max(50000,int(len(Xtr_raw)*0.10))
            idx=np.random.RandomState(42).choice(len(Xtr_raw),n_rf,replace=False)
            m=RandomForestRegressor(n_estimators=200,max_depth=12,min_samples_leaf=100,random_state=42,n_jobs=-1,verbose=0)
            m.fit(Xtr_raw[idx],Ytr[idx])
            pv=m.predict(Xva_raw);pt=m.predict(Xte_raw)
            log.inf(f"  test={compute_metrics(Yte,pt)['pearson']:.6f}")
            self.pcache.save("RandomForest",valid_pred=pv,test_pred=pt)
            return True
        _train_or_skip("RandomForest",_train_rf)

        # 队友 MLP
        def _train_mlp():
            mv,mt=[],[]
            for s in SEEDS:
                m=self._train_nn(TeammateMLP,Xtr_sc,Ytr,Xva_sc,Yva,s,hidden=[256,128,64],dropout=0.15,bn=True)
                mv.append(self._pred(m,Xva_sc));mt.append(self._pred(m,Xte_sc))
            pv=np.mean(mv,0);pt=np.mean(mt,0)
            log.inf(f"  seed ensemble test={compute_metrics(Yte,pt)['pearson']:.6f}")
            self.pcache.save("MLP_improved",valid_pred=pv,test_pred=pt,y_valid=Yva,y_test=Yte)
            return True
        _train_or_skip("MLP_improved",_train_mlp)

        # DCN
        def _train_dcn():
            dv,dt=[],[]
            for s in SEEDS:
                m=self._train_nn(DCN,Xtr_sc,Ytr,Xva_sc,Yva,s,cross_l=2,deep_h=[256,128,64],dropout=0.15)
                dv.append(self._pred(m,Xva_sc));dt.append(self._pred(m,Xte_sc))
            pv=np.mean(dv,0);pt=np.mean(dt,0)
            log.inf(f"  seed ensemble test={compute_metrics(Yte,pt)['pearson']:.6f}")
            self.pcache.save("DCN",valid_pred=pv,test_pred=pt)
            return True
        _train_or_skip("DCN",_train_dcn)

        # GatedMLP
        def _train_gated():
            gv,gt=[],[]
            for s in SEEDS:
                m=self._train_nn(GatedMLP,Xtr_sc,Ytr,Xva_sc,Yva,s,h=128,blocks=3,dropout=0.15)
                gv.append(self._pred(m,Xva_sc));gt.append(self._pred(m,Xte_sc))
            pv=np.mean(gv,0);pt=np.mean(gt,0)
            log.inf(f"  seed ensemble test={compute_metrics(Yte,pt)['pearson']:.6f}")
            self.pcache.save("GatedMLP",valid_pred=pv,test_pred=pt)
            return True
        _train_or_skip("GatedMLP",_train_gated)

        elapsed=time.perf_counter()-t0
        log.green(f"\n全部完成! 耗时 {elapsed:.0f}s, 已缓存 {len(self.pcache.list_models())} 个模型")
        log.inf(f"缓存目录: {self.pcache.cache_dir}")


def main():TrainAll().run()
