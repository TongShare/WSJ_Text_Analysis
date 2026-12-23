#!/usr/bin/env python3
"""训练文章级 LDA/sLDA，计算主题质量指标并聚合日度主题概率。
训练截止日期和监督标签可用日期用于划分样本。
"""
from __future__ import annotations
import argparse, math
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from _common import (START_DATE,END_DATE,OOS_START,DEFAULT_K,read_csv,write_csv,write_json,
                     load_fx,forward_target,align_news_dates)

CORPUS_FILE={"all":"news_tokens.csv","expect":"news_tokens_expect.csv","history":"news_tokens_non_expect.csv"}

def model_quality(model, docs, top_words, window=20):
    """计算 NPMI、UMass 和 C_v 主题一致性指标。"""
    targets=set(w for words in top_words for w in words)
    counts=Counter(); pairs=Counter(); doc_counts=Counter(); doc_pairs=Counter(); n_windows=0
    for words in docs:
        hit=sorted(set(words)&targets)
        doc_counts.update(hit); doc_pairs.update(combinations(hit,2))
        # 滑动窗口未命中仍计入分母，短文档至少一个窗口。
        for i in range(max(1,len(words)-window+1)):
            win=sorted(set(words[i:i+window])&targets)
            counts.update(win); pairs.update(combinations(win,2)); n_windows+=1
    rows=[]
    for k,words in enumerate(top_words):
        npmi=[]; umass=[]
        for i,j in combinations(range(len(words)),2):
            a,b=words[i],words[j]; key=tuple(sorted((a,b)))
            pa=counts[a]/n_windows if n_windows else 0
            pb=counts[b]/n_windows if n_windows else 0
            pab=pairs[key]/n_windows if n_windows else 0
            if pa>0 and pb>0:
                npmi.append(-1.0 if pab==0 else (math.log(pab/(pa*pb))/-math.log(pab) if pab<1 else 0.0))
            if doc_counts[a]>0:
                umass.append(math.log((doc_pairs[key]+1)/doc_counts[a]))
        rows.append({"topic":k,"coh_npmi":np.mean(npmi) if npmi else np.nan,
                     "coh_umass":np.mean(umass) if umass else np.nan,"top_words":" ".join(words)})
    # 使用 tomotopy 计算 C_v。
    try:
        from tomotopy.coherence import Coherence
        cv=Coherence(model,coherence="c_v",top_n=len(top_words[0]))
        for r in rows: r["coh_cv"]=float(cv.get_score(topic_id=r["topic"]))
    except (ImportError,TypeError,AttributeError,ValueError,RuntimeError):
        for r in rows: r["coh_cv"]=np.nan
    return pd.DataFrame(rows)

def infer_topics(model, words, vocab, iterations):
    known=[w for w in words if w in vocab]
    if not known: return None
    doc=model.make_doc(known)
    dist,_=model.infer(doc,iter=iterations)
    dist=np.asarray(dist,dtype=float)
    if dist.ndim!=1 or len(dist)!=model.k or not np.all(np.isfinite(dist)) or dist.sum()<=0:
        raise ValueError("主题推断结果无效")
    return dist/dist.sum()

def aggregate_daily(articles,cols):
    g=articles.dropna(subset=["trade_date"]).groupby("trade_date")
    daily=g[cols].mean().join(g.size().rename("n_articles")).reset_index().rename(columns={"trade_date":"date"})
    if not np.allclose(daily[cols].sum(axis=1),1,atol=1e-6):
        raise ValueError("主题概率和不为1")
    return daily

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",default="data");p.add_argument("--news-file")
    p.add_argument("--row-ids",action="store_true",help="为 date,tokens 格式的逐篇语料分配文章 ID")
    p.add_argument("--fx",default="data/USDCNY_daily.csv")
    p.add_argument("--quote",choices=["usdcny","cnyusd"],default="usdcny")
    p.add_argument("--corpus",choices=list(CORPUS_FILE),required=True)
    p.add_argument("--method",choices=["lda","slda"],required=True)
    p.add_argument("--k",type=int)
    p.add_argument("--start",default=START_DATE);p.add_argument("--end",default=END_DATE)
    p.add_argument("--train-end",default=str((pd.Timestamp(OOS_START)-pd.Timedelta(days=1)).date()))
    p.add_argument("--retrospective",action="store_true",help="使用全期语料进行描述性主题分析")
    p.add_argument("--date-align",choices=["exact","next"],default="exact")
    p.add_argument("--iters",type=int,default=200);p.add_argument("--infer-iters",type=int,default=100)
    p.add_argument("--alpha",type=float,default=.1);p.add_argument("--eta",type=float,default=.01)
    p.add_argument("--seed",type=int,default=42);p.add_argument("--min-cf",type=int,default=5)
    p.add_argument("--min-df",type=int,default=5);p.add_argument("--rm-top",type=int,default=10)
    p.add_argument("--quality-sample",type=int,default=2000)
    p.add_argument("--topn",type=int,default=15)
    p.add_argument("--min-docs",type=int,default=50);p.add_argument("--output-dir",default="outputs/topics")
    a=p.parse_args()
    import tomotopy as tp
    k=a.k or DEFAULT_K[a.corpus]
    if k<2 or a.iters<1 or a.topn<1 or a.min_docs<2 or a.infer_iters<1: p.error("模型参数无效")
    sup="cls" if a.method=="slda" else "none"
    # 按实验参数生成独立输出目录。
    tag=f"{a.method}_{a.corpus}_{sup}_h3_K{k}"+("_retro" if a.retrospective else "")
    root=Path(a.output_dir)/tag
    if (root/"manifest.json").exists(): raise FileExistsError(f"已存在实验结果：{root}，请指定输出目录")
    root.mkdir(parents=True,exist_ok=True)
    fx=load_fx(a.fx,a.quote)
    news=read_csv(a.news_file or Path(a.data_dir)/CORPUS_FILE[a.corpus],("date","tokens"))
    if "article_id" not in news:
        if not a.row_ids: raise ValueError("输入缺少 article_id；逐篇语料可使用 --row-ids")
        news["article_id"]=[f"article_{i}" for i in range(len(news))]
        print("使用语料行号作为文章 ID。")
    if news.article_id.duplicated().any(): raise ValueError("每类语料每篇文章须只占一行")
    news=news[news.date.between(a.start,a.end)&news.tokens.fillna("").astype(str).str.strip().ne("")].reset_index(drop=True)
    news["trade_date"]=align_news_dates(news.date,fx.date,a.date_align)
    target=forward_target(fx,3,"mean",1.0).rename(columns={"date":"trade_date","y":"y_super"})
    news=news.merge(target,on="trade_date",how="left",validate="many_to_one")
    cutoff=pd.Timestamp(a.end if a.retrospective else a.train_end)
    trainmask=news.date.le(cutoff)
    if a.method=="slda":
        trainmask &= news.y_super.notna() & news.available_date.le(cutoff)
        # 人民币升值为 1，非升值为 0。
        news["supervision"]=np.where(news.y_super.notna(),(news.y_super>0).astype(float),np.nan)
        train=news[trainmask].copy()
        mu=train.supervision.mean(); sigma=train.supervision.std(ddof=0)
        if not np.isfinite(sigma) or sigma<=0: raise ValueError("监督信号没有变化或无有效标签")
        train["z"]=(train.supervision-mu)/sigma
        # 将二元监督信号标准化后输入线性高斯监督模型。
        model=tp.SLDAModel(k=k,vars=["l"],alpha=a.alpha,eta=a.eta,seed=a.seed,min_cf=a.min_cf,min_df=a.min_df,rm_top=a.rm_top)
    else:
        train=news[trainmask].copy(); mu=sigma=None
        model=tp.LDAModel(k=k,alpha=a.alpha,eta=a.eta,seed=a.seed,min_cf=a.min_cf,min_df=a.min_df,rm_top=a.rm_top)
    if len(train)<a.min_docs: raise ValueError(f"有效训练文章不足：{len(train)}")
    for row in train.itertuples(index=False):
        words=str(row.tokens).split()
        if a.method=="slda": model.add_doc(words,vars=[float(row.z)])
        else: model.add_doc(words)
    for i in range(0,a.iters,50):
        model.train(min(50,a.iters-i),workers=1)
        print(f"[{tag}] iter={min(i+50,a.iters)} ll_per_word={model.ll_per_word:.6g}")
    model.save(str(root/"topic_model.bin"),full=True)
    vocab=set(model.used_vocabs)
    top_rows=[]; tops=[]
    for topic in range(k):
        words=model.get_topic_words(topic,top_n=a.topn);tops.append([w for w,_ in words])
        for rank,(word,prob) in enumerate(words,1): top_rows.append({"topic":topic,"rank":rank,"word":word,"prob":float(prob)})
    write_csv(pd.DataFrame(top_rows),root/f"topic_keywords_top{a.topn}.csv")
    # 推断文章主题概率，并按交易日等权平均。
    cols=[f"topic_{j}" for j in range(k)]
    rows=[]; skipped=0
    for i,row in enumerate(news.itertuples(index=False),1):
        dist=infer_topics(model,str(row.tokens).split(),vocab,a.infer_iters)
        if dist is None: skipped+=1;continue
        rows.append({"article_id":row.article_id,"date":row.date,"trade_date":row.trade_date,**dict(zip(cols,dist))})
        if i%5000==0: print(f"[infer] {i}/{len(news)}")
    articles=pd.DataFrame(rows,columns=["article_id","date","trade_date",*cols])
    if articles.empty:raise ValueError("所有文章均无模型词汇")
    write_csv(articles,root/"article_topic_probabilities.csv")
    daily=aggregate_daily(articles,cols)
    write_csv(daily,root/"daily_topic_timeseries.csv")
    # 在训练语料中抽样计算主题质量。
    sampled=train.sample(n=min(a.quality_sample,len(train)),random_state=a.seed) if a.quality_sample>0 else train
    docs=[str(t).split() for t in sampled.tokens]
    quality=model_quality(model,docs,tops)
    write_csv(quality,root/"coherence_per_topic.csv")
    q={"run_tag":tag,"method":a.method,"corpus":a.corpus,"K_topics":k,"supervision":sup,
       "n_training_articles":len(train),"n_model_docs":len(model.docs),"vocab_size":len(vocab),
       "n_inferred_articles":len(articles),"n_skipped_no_vocab":skipped,
       "log_likelihood_per_word":float(model.ll_per_word),
       "log_likelihood_sum_train":float(model.ll_per_word*model.num_words),
       "perplexity_train":float(model.perplexity),"avg_coh_npmi":quality.coh_npmi.mean(),
       "avg_coh_umass":quality.coh_umass.mean(),"avg_coh_cv":quality.coh_cv.mean()}
    write_csv(pd.DataFrame([q]),root/"quality_summary.csv")
    write_json({**vars(a),**q,"run_tag":tag,"supervision_mean":mu,"supervision_sd":sigma,
                "fit_scope":"retrospective" if a.retrospective else "pre_oos",
                "fit_cutoff":str(cutoff.date())},root/"manifest.json")

if __name__=="__main__":main()
