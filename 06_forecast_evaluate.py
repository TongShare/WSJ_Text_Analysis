#!/usr/bin/env python3
"""汇率预测与评估：五年滚动窗口、宏观基准、
样本外 R²、相对 RMSE、DM-HAC 检验及主题贡献分析。"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from _common import (OOS_START,REPORT_START,END_DATE,read_csv,write_csv,write_json,
                     load_fx,forward_target,read_controls,metrics)

def dm_hac(y,pred,bench,horizon):
    """DM 损失差：基准平方误差 - 模型平方误差；Newey-West 长期方差，单侧 p 值。"""
    from math import erfc,sqrt
    d=(np.asarray(y)-np.asarray(bench))**2-(np.asarray(y)-np.asarray(pred))**2
    d=d[np.isfinite(d)]
    n=len(d);lag=min(max(0,horizon-1),max(0,n-1))
    if n<3:return {"DM":np.nan,"DM_p_one_sided":np.nan,"DM_lags":lag}
    centered=d-d.mean(); var=float(centered@centered/n)
    for j in range(1,lag+1):var+=2*(1-j/(lag+1))*float(centered[j:]@centered[:-j]/n)
    stat=float(d.mean()/sqrt(var/n)) if var>0 else np.nan
    # 计算渐近单侧 p 值。
    return {"DM":stat,"DM_p_one_sided":0.5*erfc(stat/sqrt(2)) if np.isfinite(stat) else np.nan,"DM_lags":lag}

def fit_predict(x_train,y_train,x_test):
    X=np.column_stack([np.ones(len(x_train)),x_train])
    test=np.column_stack([np.ones(len(x_test)),x_test])
    beta,_,rank,_=np.linalg.lstsq(X,y_train,rcond=None)
    if rank<X.shape[1]:return np.nan,None
    return float((test@beta)[0]),beta

def prepare_panel(daily,fx,controls,control_cols,horizon,start,end,reference_topic):
    fx=fx.copy()
    y=forward_target(fx,horizon,"sum",100)
    topic_cols=sorted([c for c in daily if c.startswith("topic_")],key=lambda c:int(c.split("_")[-1]))
    if len(topic_cols)<2 or reference_topic not in topic_cols:raise ValueError("主题列或基准主题无效")
    values=daily[topic_cols].to_numpy(dtype=float)
    if not np.all(np.isfinite(values)) or (values<0).any() or not np.allclose(values.sum(axis=1),1,atol=1e-5):
        raise ValueError("日度主题概率不合法")
    if daily.date.duplicated().any():raise ValueError("日度主题日期重复")
    panel=fx[["date"]].merge(y,on="date",validate="one_to_one")
    panel=panel.merge(daily[["date",*topic_cols]],on="date",how="left",validate="one_to_one")
    panel[topic_cols]=panel[topic_cols].diff()
    # 按发布日期匹配控制变量。
    ctl=controls[["date",*control_cols]].sort_values("date").copy()
    for col in control_cols: ctl[col]=pd.to_numeric(ctl[col],errors="raise")
    ctl[control_cols]=ctl[control_cols].ffill()
    panel=pd.merge_asof(panel.sort_values("date"),ctl,on="date",direction="backward")
    include=[c for c in topic_cols if c!=reference_topic]
    panel=panel[panel.date.between(start,end)].sort_values("date").reset_index(drop=True)
    return panel,control_cols,include

def forecast(panel,base_cols,topic_cols,oos_start,min_train=30,ablation=False):
    features=base_cols+topic_cols
    # 主模型、基准模型及消融分析采用共同样本。
    X=panel[features].to_numpy(dtype=float); y=panel.y.to_numpy(dtype=float)
    ok=np.isfinite(X).all(axis=1)&np.isfinite(y)&panel.available_date.notna().to_numpy()
    dates=pd.to_datetime(panel.date); observed=pd.to_datetime(panel.available_date)
    eval_start=pd.Timestamp(oos_start)
    eval_indices=np.flatnonzero(ok & dates.ge(eval_start).to_numpy())
    base_indices=list(range(len(base_cols))); full_indices=list(range(len(features)))
    versions={}
    if ablation:
        for j,c in enumerate(topic_cols):
            versions["drop_"+c]=[i for i in full_indices if i!=len(base_cols)+j]
    results=[]; coefs=[]
    for idx in eval_indices:
        t=dates.iloc[idx]
        origin=t
        train=ok & dates.lt(origin).to_numpy() & observed.le(origin).to_numpy()
        train &= dates.ge(origin-pd.DateOffset(years=5)).to_numpy()
        if train.sum()<max(min_train,len(features)+2):continue
        trainX=X[train]; testX=X[idx:idx+1]
        yhat,beta=fit_predict(trainX,y[train],testX)
        ybench,beta_bench=fit_predict(trainX[:,base_indices],y[train],testX[:,base_indices])
        if not np.isfinite(yhat) or not np.isfinite(ybench):continue
        row=dict(date=t,y_true=y[idx],y_pred=yhat,y_bench=ybench,n_train=int(train.sum()),
                 training_last_date=dates[train].max(),training_latest_available=observed[train].max())
        for name,indices in versions.items():
            pred,_=fit_predict(trainX[:,indices],y[train],testX[:,indices])
            row[name]=pred
        results.append(row)
        if beta is not None:
            coefs.append({"date":t,**dict(zip(["const",*features],beta))})
    return pd.DataFrame(results,columns=["date","y_true","y_pred","y_bench","n_train","training_last_date","training_latest_available",*versions]),pd.DataFrame(coefs)

def ablation_table(pred,reference_topic):
    variants=[c for c in pred if c.startswith("drop_topic_")]
    if not variants:return pd.DataFrame()
    rows=[]
    for c in variants:
        mask=pred[["y_true","y_pred","y_bench",c]].notna().all(axis=1)
        sub=pred[mask]
        base=metrics(sub.y_true,sub.y_pred,sub.y_bench);alt=metrics(sub.y_true,sub[c],sub.y_bench)
        rows.append(dict(variant=c,reference_topic=reference_topic,N_test=base["N_test"],
            base_R2=base["R2_model_vs_bench"],ablated_R2=alt["R2_model_vs_bench"],
            marginal_R2=base["R2_model_vs_bench"]-alt["R2_model_vs_bench"]))
    out=pd.DataFrame(rows)
    topic=out.variant.str.startswith("drop_topic_")
    # 贡献率使用同一套固定参考主题；仅在分母非零时归一化。
    total=out.loc[topic,"marginal_R2"].sum(min_count=1)
    out["relative_contribution_pct"]=np.nan
    if np.isfinite(total) and abs(total)>1e-12:out.loc[topic,"relative_contribution_pct"]=100*out.loc[topic,"marginal_R2"]/total
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--topics-dir",required=True)
    p.add_argument("--fx",default="data/USDCNY_daily.csv");p.add_argument("--quote",choices=["usdcny","cnyusd"],default="usdcny")
    p.add_argument("--controls",default="data/controls_daily.csv")
    p.add_argument("--individual-controls-dir",help="独立控制变量 CSV 目录")
    p.add_argument("--control-set",choices=["base4","extended10"],default="base4")
    p.add_argument("--horizon",type=int,choices=[1,2,5,10,20],default=1)
    p.add_argument("--start",default=REPORT_START);p.add_argument("--end",default=END_DATE)
    p.add_argument("--oos-start",default=OOS_START)
    p.add_argument("--reference-topic",required=True,help="根据主题关键词指定参考主题编号")
    p.add_argument("--ablation",action="store_true")
    p.add_argument("--allow-retrospective",action="store_true",help="启用全期主题的描述性预测分析")
    p.add_argument("--output-dir",default="outputs/forecasts")
    a=p.parse_args()
    if a.start>a.oos_start or a.oos_start>a.end:p.error("日期顺序无效")
    root=Path(a.topics_dir); manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    retrospective=manifest["fit_scope"]!="pre_oos" or pd.Timestamp(manifest["fit_cutoff"])>=pd.Timestamp(a.oos_start)
    if retrospective and not a.allow_retrospective:
        raise ValueError("样本外评估的主题训练截止日须早于预测起点。全期描述性分析可使用 --allow-retrospective。")
    if a.quote!=manifest.get("quote",a.quote):raise ValueError("汇率报价方向与主题训练不一致")
    daily=read_csv(root/"daily_topic_timeseries.csv",("date",))
    fx=load_fx(a.fx,a.quote)
    controls,control_cols=read_controls(a.controls,a.control_set,a.individual_controls_dir)
    panel,base_cols,topic_cols=prepare_panel(daily,fx,controls,control_cols,a.horizon,a.start,a.end,a.reference_topic)
    tag=f"{manifest['run_tag']}_{a.control_set}_fwd{a.horizon}_sum"
    if retrospective:tag+="_retrospective"
    out=Path(a.output_dir)/tag
    if (out/"manifest.json").exists():raise FileExistsError(f"已完成 {out}，请另设输出路径")
    out.mkdir(parents=True,exist_ok=True)
    write_csv(panel,out/"features.csv")
    summaries=[]
    for mode in ["rolling5y"]:
        pred,coef=forecast(panel,base_cols,topic_cols,a.oos_start,ablation=a.ablation)
        if pred.empty:print(f"[警告] {mode} 无有效预测；请检查数据/完全共线或日期。")
        pred["cumulative_sse_gain"]=((pred.y_true-pred.y_bench)**2-(pred.y_true-pred.y_pred)**2).cumsum()
        write_csv(pred,out/f"predictions_{mode}.csv")
        if not coef.empty:write_csv(coef,out/f"coefficients_{mode}.csv")
        summary={"run_tag":tag,"topic_run_tag":manifest["run_tag"],"method":manifest["method"],"corpus":manifest["corpus"],
                 "horizon":a.horizon,"control_set":a.control_set,"evaluation_type":mode,
                 "benchmark":"macro_controls",
                 "test_start":pred.date.min() if not pred.empty else None,"test_end":pred.date.max() if not pred.empty else None,
                 "retrospective":retrospective,**metrics(pred.y_true,pred.y_pred,pred.y_bench),**dm_hac(pred.y_true,pred.y_pred,pred.y_bench,a.horizon)}
        summaries.append(summary)
        if a.ablation:
            table=ablation_table(pred,a.reference_topic)
            if not table.empty:write_csv(table,out/f"ablation_{mode}.csv")
    write_csv(pd.DataFrame(summaries),out/"oos_summary.csv")
    write_json({**vars(a),"retrospective":retrospective,"run_tag":tag,"topic_features":topic_cols,"benchmark_features":base_cols},out/"manifest.json")

if __name__=="__main__":main()
