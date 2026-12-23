#!/usr/bin/env python3
"""发现候选短语、生成审核规则，并对新闻进行短语固化和文本清洗。
"""
import argparse, json, pickle, re
from pathlib import Path
import pandas as pd
from _common import read_csv,write_csv,write_json
from _phrase_rules import discover_phrases, build_reviewed_rules, save_reviewed_rules, build_automaton, solidify_text
from _text_rules import (CHINA_KEYWORDS, PROTECTED_PROPER_NOUNS, PLACEHOLDER_TOKENS,
                         ABBREV_WHITELIST, is_noise_abbrev, ultimate_lemmatizer,
                         normalize_text_for_spacy)

def load_phrases(path, trusted_pickle=False):
    # 默认固化专名和多词关键词；支持加载自定义短语词典。
    mapping={w.lower():re.sub(r"\s+","_",w.lower()) for words in CHINA_KEYWORDS.values()
             for w in words if " " in w}
    mapping.update({w.replace("_"," "):w for w in PROTECTED_PROPER_NOUNS if "_" in w})
    if path:
        p=Path(path)
        if p.suffix==".json": extra=json.loads(p.read_text(encoding="utf-8"))
        elif p.suffix==".csv":
            d=pd.read_csv(p,keep_default_na=False)
            cols=("phrase_to_merge","standard_form") if "phrase_to_merge" in d else ("phrase","token")
            extra=dict(zip(d[cols[0]],d[cols[1]]))
        elif p.suffix==".pkl" and trusted_pickle:
            with p.open("rb") as f: extra=pickle.load(f)
        else: raise ValueError("短语词典支持 JSON、CSV(phrase,token) 或经 --trusted-pickle 启用的 pickle")
        if not isinstance(extra,dict): raise ValueError("短语字典必须是映射")
        mapping={str(k).strip().lower():normalize_text_for_spacy(str(v).strip().lower())
                 for k,v in extra.items() if str(k).strip() and str(v).strip()}
    return mapping

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["discover","build-rules","clean"],default="clean")
    p.add_argument("--input",help="新闻 CSV")
    p.add_argument("--reviewed-candidates",help="人工审核后的候选短语 CSV")
    p.add_argument("--expert-rules",help="专家合并规则 CSV")
    p.add_argument("--min-count",type=int,default=20)
    p.add_argument("--phrase-threshold",type=float,default=10.0)
    p.add_argument("--min-frequency",type=int,default=10)
    p.add_argument("--max-candidates",type=int,default=5000)
    p.add_argument("--n-process",type=int,default=1)
    p.add_argument("--output-dir",default="data")
    p.add_argument("--phrase-dict",help="自定义短语词典")
    p.add_argument("--stopwords",help="项目额外停用词，每行一个词")
    p.add_argument("--reviewed-stopwords",help="自定义停用词 TXT 或 pickle")
    p.add_argument("--trusted-pickle",action="store_true")
    p.add_argument("--spacy-model",default="en_core_web_lg")
    p.add_argument("--batch-size",type=int,default=200)
    p.add_argument("--all-wsj",help="完整 WSJ 新闻 CSV（date、content）")
    a=p.parse_args()
    root=Path(a.output_dir)
    if a.mode=="build-rules":
        reviewed=a.reviewed_candidates or root/"candidate_phrases_for_review_reviewed.csv"
        expert=a.expert_rules or (root/"expert_rules.csv" if (root/"expert_rules.csv").exists() else None)
        mapping,stops=build_reviewed_rules(reviewed,expert)
        save_reviewed_rules(mapping,stops,root)
        print(f"合并规则: {len(mapping)}；新增停用词: {len(stops)}")
        return

    import spacy
    nlp=spacy.load(a.spacy_model)
    if a.mode=="discover":
        df=read_csv(a.input or "data/china_news.csv",("content",))
        texts=df.content.dropna().astype(str).tolist()
        if not texts: raise ValueError("语料为空")
        review=discover_phrases(texts,nlp,a.min_count,a.phrase_threshold,
                                a.min_frequency,a.max_candidates,a.n_process)
        write_csv(review,root/"candidate_phrases_for_review.csv")
        print(f"待审核候选: {len(review)}")
        return

    from nltk.corpus import wordnet
    df=read_csv(a.input or "data/news_information_split.csv",("article_id","date","all_text","expect_text","history_text"))
    if df.article_id.duplicated().any(): raise ValueError("文章 ID 重复")
    if not a.phrase_dict and (root/"merge_dict.json").exists():
        a.phrase_dict=str(root/"merge_dict.json")
    if not a.reviewed_stopwords and (root/"new_stopwords.txt").exists():
        a.reviewed_stopwords=str(root/"new_stopwords.txt")
    if not a.stopwords and (root/"project_specific_stopwords.txt").exists():
        a.stopwords=str(root/"project_specific_stopwords.txt")
    # 加载 WordNet 词形资源
    try: wordnet.ensure_loaded()
    except LookupError as e: raise RuntimeError("请安装 NLTK WordNet 语料。") from e
    phrases=load_phrases(a.phrase_dict,a.trusted_pickle)
    automaton=build_automaton(phrases)
    from spacy.attrs import ORTH
    for v in set(phrases.values()):
        if v and not any(x.isspace() for x in v): nlp.tokenizer.add_special_case(v,[{ORTH:v}])
    from spacy.lang.en.stop_words import STOP_WORDS
    stops=set(STOP_WORDS)
    for f in (a.stopwords,a.reviewed_stopwords):
        if f:
            q=Path(f)
            if q.suffix==".pkl":
                if not a.trusted_pickle: raise ValueError("pickle 需要 --trusted-pickle，只加载自己可信的文件")
                with q.open("rb") as file: stops.update(str(x).lower() for x in pickle.load(file))
            else: stops.update(x.strip().lower() for x in q.read_text(encoding="utf-8-sig").splitlines() if x.strip())
    write_csv(pd.DataFrame({"stopword":sorted(stops)}),root/"stopwords.csv")
    super_words=set(phrases.values())
    allowed={"NOUN","PROPN","ADJ","VERB","ADV"}
    disabled=[k for k in ("parser","ner") if k in nlp.pipe_names]

    def clean(frame,textcol,name):
        frame=frame.loc[frame[textcol].fillna("").astype(str).str.strip().ne("")].copy()
        texts=(normalize_text_for_spacy(solidify_text(str(t),automaton)) for t in frame[textcol])
        tokens=[]
        for i,doc in enumerate(nlp.pipe(texts,disable=disabled,batch_size=a.batch_size),1):
            words=[]
            for tok in doc:
                if tok.is_punct or tok.is_space or tok.is_digit or tok.text.lower() in PLACEHOLDER_TOKENS: continue
                if is_noise_abbrev(tok.text): continue
                protected=tok.text.lower() in super_words
                if not protected and tok.pos_ not in allowed: continue
                lemma=tok.text.lower() if protected else ultimate_lemmatizer(tok,nlp).lower()
                if lemma in stops or (len(lemma)<3 and lemma not in ABBREV_WHITELIST): continue
                if lemma and not any(x.isspace() for x in lemma): words.append(lemma)
            tokens.append(" ".join(words))
            if i%5000==0: print(f"[{name}] {i}/{len(frame)}")
        out=frame[["article_id","date"]].copy(); out["tokens"]=tokens
        out=out[out.tokens.str.len()>0]
        filename={"all":"news_tokens.csv","expect":"news_tokens_expect.csv","history":"news_tokens_non_expect.csv","wsj":"news_tokens_all_wsj.csv"}[name]
        write_csv(out,root/filename)
        return len(out)

    counts={c:clean(df,f"{c}_text",c) for c in ("all","expect","history")}
    if a.all_wsj:
        raw=read_csv(a.all_wsj,("date","content"))
        raw["article_id"]=["wsj_"+str(i) for i in range(len(raw))]
        counts["wsj"]=clean(raw,"content","wsj")
    write_json({"spacy_model":a.spacy_model,"phrase_count":len(phrases),"phrase_dict":a.phrase_dict,
                "stopword_count":len(stops),"stopword_files":[a.stopwords,a.reviewed_stopwords],
                "counts":counts,"custom_phrase_dictionary":bool(a.phrase_dict)},root/"preprocess_manifest.json")

if __name__=="__main__": main()
