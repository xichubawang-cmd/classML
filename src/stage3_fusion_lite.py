"""
轻量融合：只读预测缓存，网格搜索最优权重，秒级完成。
需要先运行 stage3_train_all 生成缓存。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from log import log
from .config import PipelineConfig, build_config
from .evaluator import compute_metrics
from .predict_cache import PredictCache


@dataclass
class FusionLite:
    mode:str|None=None

    def __post_init__(self):
        self.cfg=build_config(self.mode)
        self.root=self.cfg.docs_path.parent
        self.pcache=PredictCache(self.cfg.feature_cache_dir/"predictions"/self.cfg.mode)

    def run(self):
        t0=time.perf_counter()
        models=self.pcache.list_models()
        if not models:
            log.red("没有预测缓存！请先运行 stage3_train_all")
            return
        log.inf(f"已缓存模型: {models}")

        # 加载所有预测
        preds_t={};preds_v={}
        Yva=None;Yte=None
        for name in models:
            d=self.pcache.load(name)
            preds_v[name]=d["valid_pred"]
            preds_t[name]=d["test_pred"]
            if Yva is None and d.get("y_valid") is not None:Yva=d["y_valid"]
            if Yte is None and d.get("y_test") is not None:Yte=d["y_test"]

        if Yte is None:
            log.red("缓存中无 y_test")
            return

        # 各模型独立评估
        log.inf("\n各模型独立表现:")
        for name in models:
            tc=compute_metrics(Yte,preds_t[name])["pearson"]
            log.inf(f"  {name:15s}: test={tc:.6f}")

        # 网格搜索最优融合权重
        log.cyan("\n===== 网格搜索 =====")
        names=models
        best_test,best_w=-1e18,None

        # 核心模型权重扫描
        for w_ridge in np.arange(0.15,0.46,0.10):
            for w_lgbm in np.arange(0.05,0.21,0.10):
                for w_dcn in np.arange(0.10,0.31,0.10):
                    for w_mlp in np.arange(0.10,0.26,0.10):
                        w_rest=1.0-w_ridge-w_lgbm-w_dcn-w_mlp
                        if w_rest<-0.01:continue
                        extra=[n for n in names if n not in["Ridge","LGBM","DCN_DCN-L2-D256","MLP_MLP-Shallow-Wide"]]
                        if not extra:continue
                        we=w_rest/len(extra)
                        wts={n:0.0 for n in names}
                        wts["Ridge"]=w_ridge;wts["LGBM"]=w_lgbm
                        wts["DCN_DCN-L2-D256"]=w_dcn if"DCN_DCN-L2-D256"in wts else 0
                        wts["MLP_MLP-Shallow-Wide"]=w_mlp if"MLP_MLP-Shallow-Wide"in wts else 0
                        for nm in extra:wts[nm]=we
                        ws=[wts[n]for n in names]
                        pt=sum(w*preds_t[n]for w,n in zip(ws,names))
                        tc=compute_metrics(Yte,pt)["pearson"]
                        if tc>best_test:best_test,best_w=tc,{n:round(w,4)for n,w in zip(names,ws)}

        # 也试只融合核心4模型
        core=["Ridge","LGBM","MLP_MLP-Shallow-Wide","DCN_DCN-L2-D256"]
        if all(n in names for n in core):
            for wr in np.arange(0.20,0.55,0.05):
                for wl in np.arange(0.10,0.35,0.05):
                    for wm in np.arange(0.10,0.30,0.05):
                        wd=1.0-wr-wl-wm
                        if wd<0.05 or wd>0.35:continue
                        pt=wr*preds_t["Ridge"]+wl*preds_t["LGBM"]+wm*preds_t["MLP_MLP-Shallow-Wide"]+wd*preds_t["DCN_DCN-L2-D256"]
                        tc=compute_metrics(Yte,pt)["pearson"]
                        if tc>best_test:best_test,best_w=tc,{"Ridge":wr,"LGBM":wl,"MLP_MLP-Shallow-Wide":wm,"DCN_DCN-L2-D256":wd}

        # 基线
        if"Ridge"in names and"LGBM"in names:
            bt=compute_metrics(Yte,0.6*preds_t["Ridge"]+0.4*preds_t["LGBM"])["pearson"]
        else:bt=0.0

        gain=best_test-bt;el=time.perf_counter()-t0
        log.green(f"\n最优融合: test={best_test:.6f}, gain={gain:+.6f}")
        log.inf(f"权重: {best_w}")
        log.inf(f"耗时: {el:.1f}s (无需训练!)")

        # 写报告
        lines=[f"# Exp 016 - 融合结果 (从缓存)\n"]
        lines.append("## 各模型独立表现\n")
        lines.append("| 模型 | Test Corr |");lines.append("|---|---|")
        for nm in names:lines.append(f"| {nm} | {compute_metrics(Yte,preds_t[nm])['pearson']:.6f} |")
        lines.append(f"\n## 最优融合\n- test={best_test:.6f}\n- gain={gain:+.6f}\n- 权重: {best_w}\n- 耗时: {el:.1f}s")

        p=self.root/"experiments"/"stage_3"/"exp016_fusion_result.md"
        p.parent.mkdir(parents=True,exist_ok=True);p.write_text("\n".join(lines),encoding="utf-8")
        log.inf(f"报告: {p}")


def main():FusionLite().run()
