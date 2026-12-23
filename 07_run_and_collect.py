#!/usr/bin/env python3
"""批量训练主题模型、生成预测结果并汇总各组评价指标。
按实验目录管理模型及预测文件，并计算评价指标。
"""
import argparse, json, subprocess, sys
from pathlib import Path
import pandas as pd
from _common import DEFAULT_K, CORPORA, OOS_START,read_csv,write_csv,metrics

CODE=Path(__file__).resolve().parent

def run(script,params):
    cmd=[sys.executable,str(CODE/script),*map(str,params)]
    print("[运行]", " ".join(cmd),flush=True)
    subprocess.run(cmd,check=True)

def grid(a):
    out=Path(a.output_dir)
    for corpus in a.corpora:
        for method in a.methods:
            sup="cls" if method=="slda" else "none"
            ks=[4,6,8,10,12,14,16] if a.grid else [DEFAULT_K[corpus]]
            for k in ks:
                tag=f"{method}_{corpus}_{sup}_h3_K{k}"
                topic_dir=out/"topics"/tag
                train_end=str((pd.Timestamp(a.oos_start)-pd.Timedelta(days=1)).date())
                if not (topic_dir/"manifest.json").exists():
                    args=["--method",method,"--corpus",corpus,"--k",k,
                          "--data-dir",a.data_dir,"--fx",a.fx,"--quote",a.quote,
                          "--output-dir",out/"topics","--date-align",a.date_align,
                          "--train-end",train_end]
                    if a.row_ids:args+=["--row-ids"]
                    run("05_train_topics.py",args)
                else:
                    manifest=json.loads((topic_dir/"manifest.json").read_text(encoding="utf-8"))
                    if manifest.get("fit_cutoff")!=train_end or manifest.get("quote")!=a.quote or manifest.get("date_align")!=a.date_align:
                        raise ValueError(f"{topic_dir}: 配置不同，请选择新的输出目录")
                    print(f"[跳过已有] {tag}")
                if a.mode=="topics" or k!=DEFAULT_K[corpus]:continue
                for control in a.control_sets:
                    for h in a.horizons:
                        forecast_tag=f"{tag}_{control}_fwd{h}_sum"
                        if (out/"forecasts"/forecast_tag/"manifest.json").exists():
                            print(f"[跳过已有] {forecast_tag}");continue
                        params=["--topics-dir",topic_dir,"--fx",a.fx,"--quote",a.quote,
                                "--controls",a.controls,"--control-set",control,"--horizon",h,
                                "--oos-start",a.oos_start,"--output-dir",out/"forecasts"]
                        if a.individual_controls_dir:params+=["--individual-controls-dir",a.individual_controls_dir]
                        if a.reference_topics:
                            refs=json.loads(Path(a.reference_topics).read_text(encoding="utf-8"))
                            params+=["--reference-topic",refs[f"{method}_{corpus}"]]
                        if a.ablation and method=="slda" and control=="base4" and h==1:params+=["--ablation"]
                        run("06_forecast_evaluate.py",params)

def collect(a):
    root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True)
    quality=[]; detail=[]; keywords=[]; summaries=[]; ablations=[]
    for folder in sorted((root/"topics").glob("*")):
        if not (folder/"manifest.json").exists():continue
        q=pd.read_csv(folder/"quality_summary.csv");quality.append(q)
        for f,container in [("coherence_per_topic.csv",detail),*((p.name,keywords) for p in sorted(folder.glob("topic_keywords_top*.csv")))]:
            if (folder/f).exists():
                d=read_csv(folder/f);d.insert(0,"run_tag",folder.name);container.append(d)
    for folder in sorted((root/"forecasts").glob("*")):
        if not (folder/"manifest.json").exists():continue
        summ=pd.read_csv(folder/"oos_summary.csv")
        for _,r in summ.iterrows():
            f=folder/f"predictions_{r.evaluation_type}.csv"
            if not f.exists(): raise FileNotFoundError(f)
            df=read_csv(f,("y_true","y_pred","y_bench"))
            # 根据逐期预测计算各窗口的评价指标。
            rec=r.to_dict(); rec.update(metrics(df.y_true,df.y_pred,df.y_bench));summaries.append(rec)
            ab=folder/f"ablation_{r.evaluation_type}.csv"
            if ab.exists():
                d=read_csv(ab);d.insert(0,"run_tag",folder.name);d.insert(1,"evaluation_type",r.evaluation_type);ablations.append(d)
    stack=lambda seq:pd.concat(seq,ignore_index=True) if seq else pd.DataFrame()
    q=stack(quality);s=pd.DataFrame(summaries)
    if not s.empty and s.duplicated(["run_tag","evaluation_type"]).any():raise ValueError("重复 run/evaluation")
    tables={"topic_quality":q,"topic_coherence":stack(detail),"topic_keywords":stack(keywords),"oos_long":s,"ablation":stack(ablations)}
    if not s.empty:
        idx=["run_tag","topic_run_tag","method","corpus","horizon","control_set","benchmark","retrospective"]
        vals=["R2_model_vs_bench","relative_RMSE","N_test"]
        wide=s.pivot(index=idx,columns="evaluation_type",values=vals)
        wide.columns=["_".join(c) for c in wide.columns]
        tables["oos_wide"]=wide.reset_index()
    with pd.ExcelWriter(root/"research_results.xlsx",engine="openpyxl") as writer:
        for name,df in tables.items():
            if not df.empty:
                write_csv(df,root/f"{name}.csv")
                df.to_excel(writer,sheet_name=name,index=False)
        if all(df.empty for df in tables.values()):
            pd.DataFrame({"status":["尚无已完成实验"]}).to_excel(writer,sheet_name="status",index=False)
    print(f"[完成] {root/'research_results.xlsx'}")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["all","topics","collect"],default="all")
    p.add_argument("--data-dir",default="data");p.add_argument("--fx",default="data/USDCNY_daily.csv")
    p.add_argument("--quote",choices=["usdcny","cnyusd"],default="usdcny")
    p.add_argument("--controls",default="data/controls_daily.csv")
    p.add_argument("--individual-controls-dir")
    p.add_argument("--corpora",nargs="+",choices=CORPORA,default=list(CORPORA))
    p.add_argument("--methods",nargs="+",choices=["lda","slda"],default=["lda","slda"])
    p.add_argument("--grid",action="store_true",help="额外训练 K 候选，仅比较训练期主题质量")
    p.add_argument("--row-ids",action="store_true")
    p.add_argument("--control-sets",nargs="+",choices=["base4","extended10"],default=["base4"])
    p.add_argument("--horizons",nargs="+",type=int,choices=[1,2,5,10,20],default=[1])
    p.add_argument("--reference-topics",help="各模型参考主题 JSON 文件")
    p.add_argument("--date-align",choices=["exact","next"],default="exact")
    p.add_argument("--oos-start",default=OOS_START);p.add_argument("--ablation",action="store_true")
    p.add_argument("--output-dir",default="outputs")
    a=p.parse_args()
    if a.mode=="all" and not a.reference_topics:p.error("请通过 --reference-topics 指定各模型的参考主题")
    if a.mode!="collect":grid(a)
    collect(a)

if __name__=="__main__":main()
