#!/usr/bin/env python3
"""统计各类语料的样本规模、时间分布及词频，并输出 Excel。"""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from _common import START_DATE, END_DATE, read_csv, write_csv

def describe(df,start,end):
    df=df[df.date.between(start,end)].copy()
    if df.article_id.duplicated().any(): raise ValueError("语料中 article_id 重复")
    df["month"]=df.date.dt.to_period("M")
    df["year"]=df.date.dt.year
    months=pd.period_range(start,end,freq="M")
    bymonth={}
    all_words=Counter()
    for m,g in df.groupby("month"):
        words=Counter(w for row in g.tokens.fillna("").astype(str) for w in row.split())
        all_words.update(words)
        uni=sum(n for w,n in words.items() if "_" not in w)
        bi=sum(n for w,n in words.items() if w.count("_")==1)
        multi=sum(n for w,n in words.items() if w.count("_")>1)
        bymonth[m]={"articles":len(g),"terms":sum(words.values()),"unigrams":uni,
                    "bigrams":bi,"multigrams":multi,"unique_terms":len(words),
                    "unique_unigrams":sum("_" not in w for w in words),
                    "unique_bigrams":sum(w.count("_")==1 for w in words)}
    month=pd.DataFrame.from_dict(bymonth,orient="index").reindex(months).fillna(0)
    # 各语料采用相同统计区间，空月份计为 0。
    for name in ("articles","terms","unigrams","bigrams","multigrams","unique_terms","unique_unigrams","unique_bigrams"):
        if name not in month: month[name]=0
    yearly=df.groupby("year").size().reindex(range(pd.Timestamp(start).year,pd.Timestamp(end).year+1),fill_value=0)
    summary=[dict(variable=c,mean=month[c].mean(),std=month[c].std(),min=month[c].min(),max=month[c].max()) for c in month]
    summary.append(dict(variable="articles_per_year",mean=yearly.mean(),std=yearly.std(),min=yearly.min(),max=yearly.max()))
    monthly=month.rename_axis("month").reset_index()
    freq=pd.DataFrame(all_words.most_common(50),columns=["word","count"])
    freq["freq_ratio"]=freq["count"]/sum(all_words.values()) if all_words else np.nan
    return pd.DataFrame(summary),monthly,freq

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",default="data");p.add_argument("--output-dir",default="outputs/corpus_stats")
    p.add_argument("--start",default=START_DATE);p.add_argument("--end",default=END_DATE)
    p.add_argument("--row-ids",action="store_true")
    a=p.parse_args();root=Path(a.output_dir);root.mkdir(parents=True,exist_ok=True)
    names={"all":"news_tokens.csv","expect":"news_tokens_expect.csv","history":"news_tokens_non_expect.csv","wsj":"news_tokens_all_wsj.csv"}
    all_summary=[]
    with pd.ExcelWriter(root/"corpus_statistics.xlsx",engine="openpyxl") as w:
        for name,f in names.items():
            path=Path(a.data_dir)/f
            if not path.exists():
                if name=="wsj": continue
                raise FileNotFoundError(path)
            df=read_csv(path,("date","tokens"))
            if "article_id" not in df:
                if not a.row_ids: raise ValueError(f"{path}: 缺少 article_id；可用 --row-ids 为逐篇语料分配行号")
                df["article_id"]=[f"article_{i}" for i in range(len(df))]
            summary,monthly,freq=describe(df,a.start,a.end)
            summary.insert(0,"corpus",name);all_summary.append(summary)
            for table,suffix in ((summary,"summary"),(monthly,"monthly"),(freq,"wordfreq")):
                write_csv(table,root/f"{name}_{suffix}.csv")
                table.to_excel(w,sheet_name=f"{name}_{suffix}",index=False)
        summary=pd.concat(all_summary,ignore_index=True)
        summary.to_excel(w,sheet_name="summary_all",index=False)
    write_csv(summary,root/"summary_all.csv")
if __name__=="__main__": main()
