"""命令行 BM25 检索（基于 faq.jsonl）。"""
import json
import sys
from pathlib import Path
from collections import Counter
import math


DATA_PATH = Path(__file__).resolve().parent / "data" / "faq.jsonl"


def load_faq(jsonl_path: Path):
    items = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def tokenize(text: str):
    text = text.lower()
    tokens = []
    for ch in text:
        if ch.strip():
            tokens.append(ch)
    return tokens


def build_corpus(faq_items):
    corpus = []
    for x in faq_items:
        q = x.get("question", "")
        aliases = x.get("aliases", []) or []
        text = (q + " " + " ".join(aliases)).strip()
        corpus.append(tokenize(text))
    return corpus


def parse_query_and_topk(argv):
    args = argv[1:]
    if not args:
        print('Usage: python bm25_search.py "你的问题" [topk]')
        sys.exit(1)

    if args[-1].isdigit():
        topk = int(args[-1])
        query = " ".join(args[:-1]).strip()
    else:
        topk = 5
        query = " ".join(args).strip()

    if not query:
        print('Usage: python bm25_search.py "你的问题" [topk]')
        sys.exit(1)

    return query, topk


def bm25_score(query_tokens, doc_tokens, idf, avgdl, k1=1.5, b=0.75):
    score = 0.0
    doc_len = len(doc_tokens)
    tf = Counter(doc_tokens)

    for t in query_tokens:
        if t not in tf:
            continue
        freq = tf[t]
        score += idf.get(t, 0.0) * (freq * (k1 + 1)) / (
            freq + k1 * (1 - b + b * doc_len / avgdl)
        )
    return score


def main():
    if not DATA_PATH.exists():
        print("data/faq.jsonl not found")
        sys.exit(1)

    query, topk = parse_query_and_topk(sys.argv)

    faq = load_faq(DATA_PATH)
    corpus = build_corpus(faq)

    N = len(corpus)
    topk = max(1, min(int(topk), N))
    avgdl = sum(len(doc) for doc in corpus) / N

    df = Counter()
    for doc in corpus:
        for t in set(doc):
            df[t] += 1

    idf = {}
    for t, v in df.items():
        idf[t] = math.log((N - v + 0.5) / (v + 0.5) + 1)

    query_tokens = tokenize(query)

    scores = []
    for i, doc in enumerate(corpus):
        s = bm25_score(query_tokens, doc, idf, avgdl)
        scores.append((i, s))

    scores.sort(key=lambda x: x[1], reverse=True)
    top = scores[:topk]

    for rank, (i, s) in enumerate(top, start=1):
        item = faq[i]
        print(f"{rank}. score={s:.4f}  id={item.get('id')}")
        print(f"Q: {item.get('question')}")
        print(f"A: {item.get('answer')}")
        print("")


if __name__ == "__main__":
    main()
