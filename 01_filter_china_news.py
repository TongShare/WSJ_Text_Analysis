#!/usr/bin/env python3
"""筛选中国相关新闻：正文关键词初筛、五级积分精筛及标题筛选。"""
import argparse
import ast
import hashlib
import html
import json
import os
import re
import unicodedata
from pathlib import Path

import pandas as pd

from _common import START_DATE, END_DATE, read_csv, write_csv, write_json

ACCEPTANCE_THRESHOLD = 5.0
LEAD_BONUS = {5: 20.0, 4: 15.0, 3: 10.0, 2: 5.0, 1: 0.0}
TIER_SCORES = {5: 5.0, 4: 4.0, 3: 3.0, 2: 2.0, 1: 1.0}
NEGATION_PENALTY = -3.0
HYPOTHETICAL_PENALTY = -2.0


def title_keywords():
    tree = ast.parse(Path(__file__).with_name("_text_rules.py").read_text(encoding="utf-8"))
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "CHINA_KEYWORDS" for t in node.targets))


def load_keyword_collection(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError("关键词词典应为非空 JSON 列表。")
    aliases = set()
    lookup = {}
    for item in data:
        tier = int(item.get("relevance_tier", 1))
        if tier not in TIER_SCORES:
            raise ValueError("relevance_tier 须为 1 至 5。")
        for word in [item["keyword"], *item.get("aliases", [])]:
            if not isinstance(word, str) or not word.strip():
                raise ValueError("关键词和别名不能为空。")
            aliases.add(word)
            lookup[word.lower()] = {"tier": tier}
    return data, aliases, lookup


def lightweight_clean(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]*>", "", text)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def score_keyword_frequency(matches, doc, lookup):
    return sum(TIER_SCORES[lookup.get(doc[start:end].text.lower(), {}).get("tier", 1)]
               for _, start, end in matches)


def score_lead_paragraphs_presence(doc, matches, lookup):
    sents = list(doc.sents)
    if not sents:
        return 0.0, ""
    end_index = sents[min(len(sents), 10) - 1].end
    highest = 0
    found = ""
    for _, start, end in matches:
        if start < end_index:
            kw = doc[start:end].text.lower()
            tier = lookup.get(kw, {}).get("tier", 1)
            if tier > highest:
                highest, found = tier, kw
    bonus = LEAD_BONUS.get(highest, 0.0)
    return bonus, f"前导加分-T{highest}({found})" if bonus else ""


def penalize_hypothetical(doc, keywords_in_doc):
    penalty, reasons = 0.0, []
    for sent in doc.sents:
        if sent.text.strip().lower().startswith(("if ", "unless ", "what if")):
            if any(token.text.lower() in keywords_in_doc for token in sent):
                penalty += HYPOTHETICAL_PENALTY
                reasons.append(f"假设句扣分: {sent.text[:50].strip()}")
    return penalty, reasons


def penalize_negation(doc, keywords_in_doc):
    penalty, reasons = 0.0, []
    for token in doc:
        if token.dep_ == "neg" and token.head.text.lower() in keywords_in_doc:
            penalty += NEGATION_PENALTY
            reasons.append(f"否定扣分: {token.text} {token.head.text}")
    return penalty, reasons


def score_article(doc, matcher, lookup):
    matches = matcher(doc)
    if not matches:
        return {"score": 0.0, "reason": "未匹配到关键词"}
    found = {doc[start:end].text.lower() for _, start, end in matches}
    lead, reason = score_lead_paragraphs_presence(doc, matches, lookup)
    freq = score_keyword_frequency(matches, doc, lookup)
    hypo, hypo_reasons = penalize_hypothetical(doc, found)
    nega, nega_reasons = penalize_negation(doc, found)
    details = ([reason] if reason else []) + [f"关键词频率分: +{freq:.2f}"]
    return {"score": lead + freq + hypo + nega,
            "reason": " | ".join(details + hypo_reasons + nega_reasons)}


def normalize_news(df, a):
    df = df.rename(columns=lambda c: str(c).strip().lower())
    df = df.rename(columns={a.title_col.lower(): "title", a.text_col.lower(): "content"})
    required = ["date", "title", "content"]
    if not set(required).issubset(df.columns):
        raise ValueError("新闻文件须包含 date、title 和 content 字段。")
    df = df[required].copy()
    df["date"] = pd.to_datetime(df.date, errors="raise").dt.normalize()
    return df.loc[df.date.between(a.start, a.end)].copy()


def article_ids(df):
    df = df.copy()
    hashes = [hashlib.sha256(f"{d}|{t}|{c}".encode()).hexdigest()[:24]
              for d, t, c in zip(df.date, df.title, df.content)]
    occurrence = pd.Series(hashes, dtype=str).groupby(hashes).cumcount() if hashes else []
    df["article_id"] = [f"{h}-{n}" if n else h for h, n in zip(hashes, occurrence)]
    return df


def filter_titles(a):
    df = normalize_news(read_csv(a.input), a).dropna(subset=["title", "content"])
    df = article_ids(df.drop_duplicates(["date", "title", "content"]))
    pats = {cat: re.compile(r"(?<!\w)(?:" + "|".join(re.escape(w) for w in
             sorted(words, key=len, reverse=True)) + r")(?!\w)", re.I)
             for cat, words in title_keywords().items()}
    df["matched_categories"] = ["|".join(cat for cat, pat in pats.items()
                                 if pat.search(str(title))) for title in df.title]
    selected = df[df.matched_categories.ne("")].copy()
    write_csv(selected, a.output)
    return {"screened_articles": len(df), "selected_articles": len(selected)}


def filter_content(a):
    import spacy
    from flashtext import KeywordProcessor
    from spacy.matcher import PhraseMatcher
    from tqdm.auto import tqdm

    data, aliases, lookup = load_keyword_collection(a.keyword_json)
    processor = KeywordProcessor(case_sensitive=False)
    for word in sorted(aliases):
        processor.add_keyword(word)

    root = Path(a.output).parent
    root.mkdir(parents=True, exist_ok=True)
    candidate_file = root / "china_news_candidates.csv"
    rejected_file = root / "china_news_rejected_articles.csv"
    total, n_candidates = 0, 0
    # 分块扫描正文，保存命中关键词的候选新闻。
    for chunk in tqdm(pd.read_csv(a.input, chunksize=a.chunk_size,
                                  on_bad_lines="skip", low_memory=False), desc="正文初筛"):
        chunk = normalize_news(chunk, a)
        total += len(chunk)
        cleaned = chunk.content.astype(str).map(lightweight_clean)
        mask = cleaned.map(lambda value: bool(processor.extract_keywords(value)))
        candidates = chunk.loc[mask]
        if len(candidates):
            candidates.to_csv(candidate_file, index=False, mode="a" if n_candidates else "w",
                              header=not n_candidates, encoding="utf-8")
            n_candidates += len(candidates)

    if not n_candidates:
        empty = pd.DataFrame(columns=["date", "title", "content", "article_id"])
        write_csv(empty, candidate_file)
        write_csv(empty, a.output)
        write_csv(empty.assign(score=pd.Series(dtype=float), reason=pd.Series(dtype=str)), rejected_file)
        return {"screened_articles": total, "candidate_articles": 0, "selected_articles": 0,
                "rejected_articles": 0, "keyword_objects": len(data), "aliases": len(aliases)}

    # 使用 spaCy 的短语匹配和句法分析评价候选新闻。
    nlp = spacy.load(a.spacy_model, disable=["ner", "lemmatizer", "tagger", "attribute_ruler"])
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    matcher.add("ChinaKeywords", [nlp.make_doc(word) for word in lookup])
    candidates = normalize_news(read_csv(candidate_file), a).reset_index(drop=True)
    candidates = article_ids(candidates)
    texts = candidates.content.astype(str).tolist()
    docs = nlp.pipe(texts, batch_size=a.batch_size, n_process=a.processes)
    results = [score_article(doc, matcher, lookup) for doc in
               tqdm(docs, total=len(texts), desc="正文精筛")]
    scored = pd.concat([candidates, pd.DataFrame(results)], axis=1)
    keep = scored.score.ge(a.threshold)
    selected = scored.loc[keep].drop(columns=["score", "reason"])
    rejected = scored.loc[~keep]
    write_csv(selected, a.output)
    write_csv(rejected, rejected_file)
    return {"screened_articles": total, "candidate_articles": n_candidates,
            "selected_articles": len(selected), "rejected_articles": len(rejected),
            "keyword_objects": len(data), "aliases": len(aliases),
            "threshold": a.threshold, "keyword_file": str(a.keyword_json)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["content", "title"], default="content")
    p.add_argument("--input", default="data/final_merged_all_news.csv")
    p.add_argument("--output", default="data/china_news.csv")
    p.add_argument("--keyword-json", default="china_keywords_collection.json")
    p.add_argument("--start", default=START_DATE)
    p.add_argument("--end", default=END_DATE)
    p.add_argument("--title-col", default="title")
    p.add_argument("--text-col", default="content")
    p.add_argument("--threshold", type=float, default=ACCEPTANCE_THRESHOLD)
    p.add_argument("--chunk-size", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=500)
    p.add_argument("--processes", type=int, default=max(1, min((os.cpu_count() or 1) - 1, 8)))
    p.add_argument("--spacy-model", default="en_core_web_lg")
    a = p.parse_args()
    if min(a.chunk_size, a.batch_size, a.processes) < 1:
        p.error("处理批量和进程数必须为正整数。")
    summary = filter_content(a) if a.mode == "content" else filter_titles(a)
    write_json({"mode": a.mode, "start": a.start, "end": a.end, **summary},
               Path(a.output).with_suffix(".json"))


if __name__ == "__main__":
    main()
