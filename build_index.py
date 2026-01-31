import json
import math
import pickle
from collections import Counter
from pathlib import Path

import jieba
from sklearn.feature_extraction.text import TfidfVectorizer

DATA_PATH = Path(__file__).resolve().parent / "data" / "faq.jsonl"
OUT_DIR = Path(__file__).resolve().parent / "index"
OUT_DIR.mkdir(exist_ok=True)

STOP_PATH = Path(__file__).resolve().parent / "data" / "stopwords_zh.txt"

# 仅在停用词文件缺失时使用的兜底列表。
FALLBACK_STOPWORDS = {
    "的","了","是","我","你","他","她","它","我们","你们","他们","以及","还有","然后","如果","但是","因为","所以",
    "一个","一些","这种","那个","怎么","如何","为什么","什么","请问","一下","一下子"
}

def load_stopwords():
    if STOP_PATH.exists():
        return set(w.strip() for w in STOP_PATH.open("r", encoding="utf-8") if w.strip())
    return set(FALLBACK_STOPWORDS)

STOPWORDS = load_stopwords()


def load_faq():
    items = []
    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def tokenize_char(text: str):
    # 字符级切分，用于 n-gram TFIDF。
    return [ch for ch in text.lower() if ch.strip()]


def tokenize_bm25(text: str):
    # jieba 分词 + 停用词过滤，用于 BM25。
    text = text.lower()
    tokens = [t.strip() for t in jieba.lcut(text) if t.strip()]
    tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def main():
    if not DATA_PATH.exists():
        print("data/faq.jsonl not found")
        return

    faq = load_faq()
    docs = []
    corpus_bm25 = []

    for x in faq:
        q = x.get("question", "")
        aliases = x.get("aliases", []) or []
        text = (q + " " + " ".join(aliases)).strip()
        docs.append(text)
        corpus_bm25.append(tokenize_bm25(text))

    # TFIDF 索引（字符 n-gram）。
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    doc_mat = vectorizer.fit_transform(docs)

    with open(OUT_DIR / "tfidf.pkl", "wb") as f:
        pickle.dump((vectorizer, doc_mat), f)

    # BM25 (分词级)
    # 基于 jieba 分词的 BM25 索引。
    N = len(corpus_bm25)
    avgdl = sum(len(d) for d in corpus_bm25) / max(1, N)

    df = Counter()
    for doc in corpus_bm25:
        for t in set(doc):
            df[t] += 1

    idf = {t: math.log((N - v + 0.5) / (v + 0.5) + 1) for t, v in df.items()}
    tf_list = [Counter(doc) for doc in corpus_bm25]
    len_list = [len(doc) for doc in corpus_bm25]

    with open(OUT_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(
            {
                "idf": idf,
                "tf": tf_list,
                "len": len_list,
                "avgdl": avgdl,
                "tokenizer": "jieba_with_stopwords",
                "stopwords_path": str(STOP_PATH),
            },
            f,
        )

    print("Index build complete")


if __name__ == "__main__":
    main()
