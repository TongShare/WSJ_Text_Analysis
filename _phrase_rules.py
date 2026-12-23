"""候选短语发现、人工审核规则和短语固化。"""
from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
import json
import pickle
import re

import pandas as pd
from tqdm import tqdm

ENTITY_LABELS = {"ORG", "PERSON", "GPE", "NORP", "FAC", "LOC", "PRODUCT", "EVENT"}


def integrate_candidates(documents, gensim_candidates, ner_candidates,
                         min_frequency=10, max_candidates=5000):
    # 计算统计短语在原始 token 序列中的实际出现次数。
    by_length = defaultdict(set)
    for phrase in gensim_candidates:
        words = tuple(phrase.split())
        if len(words) > 1:
            by_length[len(words)].add(words)
    counts = Counter()
    for doc in tqdm(documents, desc="计算短语频率"):
        for n, phrases in by_length.items():
            for i in range(len(doc) - n + 1):
                window = tuple(doc[i:i+n])
                if window in phrases:
                    counts[" ".join(window)] += 1

    rows = [{"candidate_phrase": p, "frequency": counts[p],
             "source": "Gensim", "score": score}
            for p, score in gensim_candidates.items()]
    rows.extend({"candidate_phrase": p, "frequency": freq,
                 "source": "NER", "score": None}
                for p, freq in ner_candidates.items())
    df = pd.DataFrame(rows, columns=["candidate_phrase", "frequency", "source", "score"])
    df = df.loc[df.candidate_phrase.str.len().gt(3)
                & ~df.candidate_phrase.str.contains(r"\d", na=False)
                & df.frequency.ge(min_frequency)]
    # 同一短语同时出现时优先保留命名实体记录。
    df = (df.sort_values(["candidate_phrase", "source"])
          .drop_duplicates("candidate_phrase", keep="last")
          .sort_values(["frequency", "candidate_phrase"], ascending=[False, True]))
    if max_candidates:
        df = df.head(max_candidates)
    return df.assign(action_code="", standard_form="").reset_index(drop=True)


def discover_phrases(texts, nlp, min_count=20, threshold=10.0,
                     min_frequency=10, max_candidates=5000, n_process=1):
    from gensim.models.phrases import Phrases

    # 预分词保留单词序列，供统计短语模型使用。
    with nlp.select_pipes(disable=nlp.pipe_names):
        docs = nlp.pipe(texts, batch_size=1000, n_process=n_process)
        documents = [[t.text.lower() for t in doc if not t.is_punct and not t.is_space]
                     for doc in tqdm(docs, total=len(texts), desc="预分词")]
    model = Phrases(documents, min_count=min_count, threshold=threshold, delimiter="_")
    gensim_candidates = {p.replace("_", " "): float(score)
                         for p, score in model.export_phrases().items()}
    print(f"Gensim 候选: {len(gensim_candidates)}")

    # NER 提取多词机构、人名、地名及其他专有实体。
    ner_candidates = Counter()
    enabled = [p for p in ("tok2vec", "transformer", "tagger", "ner") if p in nlp.pipe_names]
    if "ner" not in enabled:
        raise ValueError("spaCy 模型需要包含 ner 组件")
    with nlp.select_pipes(enable=enabled):
        docs = nlp.pipe(texts, batch_size=500, n_process=n_process)
        for doc in tqdm(docs, total=len(texts), desc="命名实体识别"):
            for ent in doc.ents:
                phrase = ent.text.strip().lower()
                if ent.label_ in ENTITY_LABELS and len(phrase.split()) > 1:
                    ner_candidates[phrase] += 1
    print(f"NER 候选: {len(ner_candidates)}")
    return integrate_candidates(documents, gensim_candidates, ner_candidates,
                                min_frequency, max_candidates)


def build_reviewed_rules(reviewed_path, expert_path=None):
    # 专家规则优先，人工审核表中的 1 表示合并，2 表示停用词。
    mapping, stops = {}, set()
    if expert_path:
        expert = pd.read_csv(expert_path, dtype=str, keep_default_na=False)
        for phrase, standard in zip(expert["phrase_to_merge"], expert["standard_form"]):
            phrase, standard = phrase.strip().lower(), standard.strip()
            if phrase and standard:
                mapping[phrase] = standard

    reviewed = pd.read_csv(reviewed_path, dtype=str, keep_default_na=False)
    actions = pd.to_numeric(reviewed["action_code"], errors="coerce")
    for phrase, standard, action in zip(reviewed["candidate_phrase"],
                                        reviewed["standard_form"], actions):
        phrase, standard = phrase.strip().lower(), standard.strip()
        if not phrase:
            continue
        if action == 1 and standard:
            mapping.setdefault(phrase, standard)
        elif action == 2:
            stops.update(phrase.split())
    return mapping, stops


def save_reviewed_rules(mapping, stops, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "merge_dict.pkl").open("wb") as f:
        pickle.dump(mapping, f)
    with (root / "new_stopwords.pkl").open("wb") as f:
        pickle.dump(stops, f)
    (root / "merge_dict.json").write_text(
        json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")
    (root / "new_stopwords.txt").write_text(
        "\n".join(sorted(stops)) + ("\n" if stops else ""), encoding="utf-8")
    pd.DataFrame(mapping.items(), columns=["phrase_to_merge", "standard_form"]).to_csv(
        root / "merge_dict_for_review.csv", index=False, encoding="utf-8-sig")


def build_automaton(mapping):
    import ahocorasick

    if not mapping:
        return None
    automaton = ahocorasick.Automaton()
    for phrase, standard in mapping.items():
        phrase = phrase.lower()
        if phrase:
            automaton.add_word(phrase, (len(phrase), standard))
    automaton.make_automaton()
    return automaton


def nonoverlapping_matches(matches):
    # 重叠时优先保留更长的短语，同长度时优先保留靠前的短语。
    starts, selected = [], []
    for start, end, standard in sorted(matches, key=lambda m: (-(m[1]-m[0]), m[0])):
        i = bisect_left(starts, start)
        if i and selected[i-1][1] >= start:
            continue
        if i < len(starts) and starts[i] <= end:
            continue
        starts.insert(i, start)
        selected.insert(i, (start, end, standard))
    return selected


def solidify_text(text, automaton):
    if not isinstance(text, str):
        return ""
    if automaton is None:
        return text
    lower = text.lower()
    # 小写转换存在字符扩展时，将匹配位置映射回原文。
    offsets = None
    if len(lower) != len(text):
        offsets = [i for i, c in enumerate(text) for _ in c.lower()]
    matches = []
    for end, (length, standard) in automaton.iter(lower):
        start = end - length + 1
        if start and lower[start-1].isalnum():
            continue
        if end+1 < len(lower) and lower[end+1].isalnum():
            continue
        if offsets is not None:
            start, end = offsets[start], offsets[end]
        matches.append((start, end, standard))

    parts, last = [], 0
    for start, end, standard in nonoverlapping_matches(matches):
        parts.extend((text[last:start], standard))
        last = end + 1
    parts.append(text[last:])
    return "".join(parts)
