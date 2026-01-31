import os
import requests

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://127.0.0.1:11434/api/chat"
)
OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:3b"
)

def call_llm(query: str, contexts: list[str]) -> str:
    context_text = "\n\n".join(contexts)

    prompt = f"""
你是一个技术问答助手，请基于给定资料回答问题。

【资料】
{context_text}

【问题】
{query}

请给出简洁、准确的回答。
"""

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "stream": False
    }

    r = requests.post(OLLAMA_URL, json=payload, timeout=60)
    r.raise_for_status()
    return r.json()["message"]["content"]
