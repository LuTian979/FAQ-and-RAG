"""命令行 TFIDF 检索（基于 faq.jsonl）。"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


DATA_PATH = Path(__file__).resolve().parent / "data" / "faq.jsonl"


def load_faq(jsonl_path: Path):
    items = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append(obj)
    return items


def build_docs(faq_items):
    docs = []
    for x in faq_items:
        q = x.get("question", "")
        aliases = x.get("aliases", []) or []
        text = (q + " " + " ".join(aliases)).strip()
        docs.append(text)
    return docs


def cosine_topk(matrix, q_vec, topk: int):
    scores = (matrix @ q_vec.T).toarray().ravel()
    n = len(scores)
    topk = max(1, min(int(topk), n))

    if topk >= n:
        idx = np.argsort(-scores)
    else:
        idx = np.argpartition(-scores, topk)[:topk]
        idx = idx[np.argsort(-scores[idx])]
    return idx, scores


def parse_query_and_topk(argv):
    args = argv[1:]
    if not args:
        print('Usage: python tfidf_search.py "你的问题" [topk]')
        sys.exit(1)

    if args[-1].isdigit():
        topk = int(args[-1])
        query = " ".join(args[:-1]).strip()
    else:
        topk = 5
        query = " ".join(args).strip()

    if not query:
        print('Usage: python tfidf_search.py "你的问题" [topk]')
        sys.exit(1)

    return query, topk


def main():
    if not DATA_PATH.exists():
        print("data/faq.jsonl not found")
        sys.exit(1)

    query, topk = parse_query_and_topk(sys.argv)

    faq = load_faq(DATA_PATH)
    docs = build_docs(faq)

    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    doc_mat = vectorizer.fit_transform(docs)
    q_vec = vectorizer.transform([query])

    idx, scores = cosine_topk(doc_mat, q_vec, topk)

    for rank, i in enumerate(idx, start=1):
        item = faq[int(i)]
        print(f"{rank}. score={scores[int(i)]:.4f}  id={item.get('id')}")
        print(f"Q: {item.get('question')}")
        print(f"A: {item.get('answer')}")
        print("")


if __name__ == "__main__":
    main()
