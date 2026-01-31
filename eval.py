"""离线评估：在 eval.jsonl 上对 TFIDF 与 BM25 进行测评。"""
import json
import math
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


BASE_DIR = Path(__file__).resolve().parent
FAQ_PATH = BASE_DIR / "data" / "faq.jsonl"
EVAL_PATH = BASE_DIR / "data" / "eval.jsonl"


def load_jsonl(path: Path):
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def build_docs(faq_items):
    docs = []
    for x in faq_items:
        q = x.get("question", "")
        aliases = x.get("aliases", []) or []
        docs.append((q + " " + " ".join(aliases)).strip())
    return docs


def tokenize_char(text: str):
    return [ch for ch in text.lower() if ch.strip()]


class BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.docs = docs_tokens
        self.k1 = k1
        self.b = b
        self.N = len(docs_tokens)
        self.avgdl = sum(len(d) for d in docs_tokens) / max(1, self.N)

        df = Counter()
        for doc in docs_tokens:
            for t in set(doc):
                df[t] += 1
        self.idf = {t: math.log((self.N - v + 0.5) / (v + 0.5) + 1) for t, v in df.items()}
        self.tf = [Counter(doc) for doc in docs_tokens]
        self.dl = [len(doc) for doc in docs_tokens]

    def score(self, q_tokens, i):
        tf = self.tf[i]
        dl = self.dl[i]
        s = 0.0
        for t in q_tokens:
            if t not in tf:
                continue
            f = tf[t]
            s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def topk(self, query: str, k: int):
        q_tokens = tokenize_char(query)
        scores = [(i, self.score(q_tokens, i)) for i in range(self.N)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [i for i, _ in scores[:k]]


class TFIDF:
    def __init__(self, docs):
        self.v = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
        self.mat = self.v.fit_transform(docs)

    def topk(self, query: str, k: int):
        q = self.v.transform([query])
        scores = (self.mat @ q.T).toarray().ravel()
        idx = np.argsort(-scores)[:k]
        return [int(i) for i in idx]


def metrics(ranks, k):
    # Recall@K 统计命中率；MRR 为正确答案倒数名次的平均值。
    n = len(ranks)
    hit = sum(1 for r in ranks if r is not None and r <= k)
    recall_k = hit / n if n else 0.0
    mrr = sum((1.0 / r) for r in ranks if r is not None) / n if n else 0.0
    return recall_k, mrr


def main():
    faq = load_jsonl(FAQ_PATH)
    evalset = load_jsonl(EVAL_PATH)

    id_to_index = {x["id"]: i for i, x in enumerate(faq)}
    docs = build_docs(faq)

    tfidf = TFIDF(docs)
    bm25 = BM25([tokenize_char(d) for d in docs])

    for method_name, model in [("tfidf", tfidf), ("bm25", bm25)]:
        ranks_at = []
        for item in evalset:
            q = item["query"]
            gold_id = item["gold_id"]
            gold_i = id_to_index.get(gold_id, None)
            if gold_i is None:
                ranks_at.append(None)
                continue

            top = model.topk(q, k=10)
            if gold_i in top:
                rank = top.index(gold_i) + 1
                ranks_at.append(rank)
            else:
                ranks_at.append(None)

        r5, mrr = metrics(ranks_at, 5)
        r10, _ = metrics(ranks_at, 10)

        print(method_name)
        print(f"Recall@5  {r5:.3f}")
        print(f"Recall@10 {r10:.3f}")
        print(f"MRR      {mrr:.3f}")
        print("")

if __name__ == "__main__":
    main()
