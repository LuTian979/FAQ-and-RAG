from pydantic import BaseModel
import json
import os
import pickle
from pathlib import Path
from typing import List, Optional

import jieba
import numpy as np
import requests
from fastapi import FastAPI, Query, Response
from numpy.linalg import norm
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "faq.jsonl"
INDEX_DIR = BASE_DIR / "index"
STOP_PATH = BASE_DIR / "data" / "stopwords_zh.txt"

FALLBACK_STOPWORDS = {
    "的", "了", "是", "我", "你", "他", "她", "它", "我们", "你们", "他们", "以及", "还有", "然后",
    "如果", "但是", "因为", "所以", "一个", "一些", "这种", "那个", "怎么", "如何", "为什么", "什么",
    "请问", "一下", "一下子"
}


def load_stopwords():
    if STOP_PATH.exists():
        return set(w.strip() for w in STOP_PATH.open("r", encoding="utf-8") if w.strip())
    return set(FALLBACK_STOPWORDS)


STOPWORDS = load_stopwords()

app = FastAPI(title="FAQ Retrieval and RAG API", version="3.1")


class AskRequest(BaseModel):
    query: str
    method: str = "tfidf"
    topk: int = 5
    rerank: int = 1
    recall_n: int = 20


@app.post("/ask")
def ask_api_post(req: AskRequest):
    results = retrieve(
        req.query,
        req.method,
        req.topk,
        req.rerank,
        req.recall_n
    )

    contexts = results[:req.topk]
    prompt = build_prompt(req.query, contexts)

    try:
        answer = call_local_llm(prompt)
    except Exception as e:
        answer = f"本地大模型调用失败：{type(e).__name__}"

    return {
        "query": req.query,
        "method": req.method,
        "topk": req.topk,
        "rerank": req.rerank,
        "recall_n": req.recall_n,
        "answer": answer,
        "sources": [
            {
                "id": r.get("id"),
                "category": r.get("category"),
                "question": r.get("question"),
                "score": r.get("score"),
                "rerank_score": r.get("rerank_score"),
            }
            for r in contexts
        ],
    }

@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/health")
def health():
    return {"status": "ok"}


def load_faq():
    items = []
    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                items.append(json.loads(s))
    return items


FAQ = load_faq()
N_DOCS = len(FAQ)

with open(INDEX_DIR / "tfidf.pkl", "rb") as f:
    TFIDF_VECTORIZER, TFIDF_DOC_MAT = pickle.load(f)

with open(INDEX_DIR / "bm25.pkl", "rb") as f:
    bm25_data = pickle.load(f)

BM25_IDF = bm25_data["idf"]
BM25_TF = bm25_data["tf"]
BM25_LEN = bm25_data["len"]
BM25_AVGDL = bm25_data["avgdl"]
BM25_K1 = 1.5
BM25_B = 0.75


def tokenize_bm25(text: str):
    text = text.lower()
    tokens = [t.strip() for t in jieba.lcut(text) if t.strip()]
    tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def bm25_score(query_tokens: List[str], doc_i: int) -> float:
    tf = BM25_TF[doc_i]
    dl = BM25_LEN[doc_i]
    score = 0.0
    for t in query_tokens:
        if t not in tf:
            continue
        freq = tf[t]
        score += BM25_IDF.get(t, 0.0) * (freq * (BM25_K1 + 1.0)) / (
            freq + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / BM25_AVGDL)
        )
    return float(score)


def tfidf_scores(query: str) -> np.ndarray:
    q_vec = TFIDF_VECTORIZER.transform([query])
    return (TFIDF_DOC_MAT @ q_vec.T).toarray().ravel()


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (norm(a) * norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


# rerank 模型改为懒加载，避免服务启动时就加载大依赖
RERANK_MODEL_NAME = os.getenv("RERANK_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
_RERANK_MODEL = None
_DOC_EMB: Optional[np.ndarray] = None


def get_rerank_model():
    global _RERANK_MODEL
    if _RERANK_MODEL is None:
        from sentence_transformers import SentenceTransformer
        _RERANK_MODEL = SentenceTransformer(RERANK_MODEL_NAME)
    return _RERANK_MODEL


def build_doc_text(item: dict) -> str:
    q = item.get("question", "")
    a = item.get("answer", "")
    aliases = item.get("aliases", []) or []
    alias_text = " ".join(aliases)
    return f"Q: {q}\nA: {a}\nAliases: {alias_text}".strip()


def ensure_embeddings():
    global _DOC_EMB
    if _DOC_EMB is not None:
        return
    model = get_rerank_model()
    texts = [build_doc_text(x) for x in FAQ]
    emb = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    _DOC_EMB = np.asarray(emb, dtype=np.float32)


def retrieve(query: str, method: str, topk: int, rerank: int, recall_n: int) -> List[dict]:
    topk = min(max(1, topk), N_DOCS)
    recall_n = min(max(recall_n, topk), N_DOCS)

    if method == "tfidf":
        scores = tfidf_scores(query)
        cand_idx = np.argsort(-scores)[:recall_n]
        cand = [(int(i), float(scores[int(i)])) for i in cand_idx]
    else:
        q_tokens = tokenize_bm25(query)
        tmp = [(i, bm25_score(q_tokens, i)) for i in range(N_DOCS)]
        tmp.sort(key=lambda x: x[1], reverse=True)
        cand = tmp[:recall_n]

    if rerank == 1:
        ensure_embeddings()
        model = get_rerank_model()
        q_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        q_emb = np.asarray(q_emb[0], dtype=np.float32)

        scored = []
        for doc_i, base_score in cand:
            rs = cosine_sim(q_emb, _DOC_EMB[doc_i])
            scored.append((doc_i, base_score, rs))

        scored.sort(key=lambda x: (x[2], x[1]), reverse=True)
        picked = scored[:topk]

        out = []
        for doc_i, base_score, rs in picked:
            item = FAQ[doc_i]
            out.append({
                "id": item.get("id", ""),
                "category": item.get("category", ""),
                "question": item.get("question", ""),
                "answer": item.get("answer", ""),
                "score": float(base_score),
                "rerank_score": float(rs),
            })
        return out

    out = []
    for doc_i, base_score in cand[:topk]:
        item = FAQ[int(doc_i)]
        out.append({
            "id": item.get("id", ""),
            "category": item.get("category", ""),
            "question": item.get("question", ""),
            "answer": item.get("answer", ""),
            "score": float(base_score),
            "rerank_score": None,
        })
    return out


def build_prompt(query: str, contexts: List[dict]) -> str:
    lines = []
    for i, r in enumerate(contexts, 1):
        q = (r.get("question") or "").strip()
        a = (r.get("answer") or "").strip()
        lines.append(f"[{i}] Q: {q}\nA: {a}")
    ctx = "\n\n".join(lines)

    return (
        "你是一个技术问答助手。只能依据给定的FAQ内容回答。"
        "如果FAQ中没有足够信息，请直接回答“我不知道”。\n\n"
        f"用户问题：{query}\n\n"
        f"FAQ内容：\n{ctx}\n\n"
        "请给出简洁且可执行的答案："
    )


def call_local_llm(prompt: str) -> str:
    url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/chat")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "回答要准确，尽量简洁。"},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "options": {"temperature": 0.2},
    }

    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return (data.get("message") or {}).get("content", "").strip()


class SearchResult(BaseModel):
    id: str
    category: Optional[str] = None
    question: str
    answer: str
    score: float
    rerank_score: Optional[float] = None


class SearchResponse(BaseModel):
    method: str
    query: str
    topk: int
    rerank: int
    recall_n: int
    results: List[SearchResult]


class AskRequest(BaseModel):
    query: str
    method: str = "tfidf"
    topk: int = 5
    rerank: int = 1
    recall_n: int = 20


@app.get("/search", response_model=SearchResponse)
def search_api(
    q: str = Query(..., min_length=1),
    method: str = Query("tfidf", pattern="^(tfidf|bm25)$"),
    topk: int = Query(5, ge=1, le=50),
    rerank: int = Query(0, ge=0, le=1),
    recall_n: int = Query(20, ge=5, le=200),
):
    results = retrieve(q, method, topk, rerank, recall_n)
    return SearchResponse(
        method=method,
        query=q,
        topk=min(topk, N_DOCS),
        rerank=rerank,
        recall_n=min(max(recall_n, topk), N_DOCS),
        results=[SearchResult(**r) for r in results],
    )


@app.get("/ask")
def ask_api(
    q: str = Query(..., min_length=1),
    method: str = Query("tfidf", pattern="^(tfidf|bm25)$"),
    topk: int = Query(5, ge=1, le=20),
    rerank: int = Query(1, ge=0, le=1),
    recall_n: int = Query(20, ge=5, le=200),
):
    results = retrieve(q, method, topk, rerank, recall_n)
    contexts = results[:topk]
    prompt = build_prompt(q, contexts)

    try:
        answer = call_local_llm(prompt)
    except Exception as e:
        answer = f"本地大模型调用失败：{type(e).__name__}"

    return {
        "query": q,
        "method": method,
        "topk": topk,
        "rerank": rerank,
        "recall_n": recall_n,
        "answer": answer,
        "sources": [
            {
                "id": r.get("id"),
                "category": r.get("category"),
                "question": r.get("question"),
                "score": r.get("score"),
                "rerank_score": r.get("rerank_score"),
            }
            for r in contexts
        ],
    }


@app.post("/ask")
def ask_api_post(req: AskRequest):
    q = req.query
    method = req.method
    topk = req.topk
    rerank = req.rerank
    recall_n = req.recall_n

    if method not in ("tfidf", "bm25"):
        return {"detail": "method must be tfidf or bm25"}

    results = retrieve(q, method, topk, rerank, recall_n)
    contexts = results[:topk]
    prompt = build_prompt(q, contexts)

    try:
        answer = call_local_llm(prompt)
    except Exception as e:
        answer = f"本地大模型调用失败：{type(e).__name__}"

    return {
        "query": q,
        "method": method,
        "topk": topk,
        "rerank": rerank,
        "recall_n": recall_n,
        "answer": answer,
        "sources": [
            {
                "id": r.get("id"),
                "category": r.get("category"),
                "question": r.get("question"),
                "score": r.get("score"),
                "rerank_score": r.get("rerank_score"),
            }
            for r in contexts
        ],
    }
