# rag_llm.py
import os
import requests


def build_prompt(query: str, contexts: list[dict]) -> str:
    lines = []
    for i, r in enumerate(contexts, 1):
        q = (r.get("question") or "").strip()
        a = (r.get("answer") or "").strip()
        lines.append(f"[{i}] Q: {q}\nA: {a}")
    ctx = "\n\n".join(lines)

    return (
        "你是一个技术问答助手。你只能依据给定的FAQ内容回答。"
        "如果FAQ中没有足够信息，请直接回答“我不知道”。\n\n"
        f"用户问题：{query}\n\n"
        f"FAQ内容：\n{ctx}\n\n"
        "请给出简洁且可执行的答案："
    )


def call_local_llm(prompt: str) -> str:
    base_url = os.getenv("LLM_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "qwen2.5-3b-instruct")

    url = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "回答要准确，尽量简洁。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }

    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()
