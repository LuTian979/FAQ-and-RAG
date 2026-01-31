import json
import sys
import urllib.parse
import urllib.request


def http_get_json(url: str, timeout: int = 15):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout: int = 60):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_context(results: list, k: int):
    blocks = []
    for i, r in enumerate(results[:k], start=1):
        q = r.get("question", "")
        a = r.get("answer", "")
        blocks.append(f"[{i}] Q: {q}\nA: {a}")
    return "\n\n".join(blocks)


def main():
    if len(sys.argv) < 4:
        print('Usage: python rag_local.py METHOD TOPK "QUERY"')
        sys.exit(1)

    method = sys.argv[1].strip()
    topk = int(sys.argv[2].strip())
    query = sys.argv[3].strip()

    # 1. 调 FAQ 检索服务
    faq_api = "http://127.0.0.1:8000"
    params = {
        "q": query,
        "method": method,
        "topk": str(topk),
        "explain": "0",
    }
    search_url = faq_api + "/search?" + urllib.parse.urlencode(params, safe="")
    search_res = http_get_json(search_url)
    results = search_res.get("results", [])

    # 2. 打印 TopK 命中结果（演示用重点）
    print("=== TopK Retrieved ===")
    for i, r in enumerate(results[:topk], start=1):
        print(f"[{i}] {r.get('question', '')}")
    print("")

    # 3. 构造上下文
    context = build_context(results, topk)

    prompt = (
        "你是FAQ问答助手，只允许使用给定FAQ上下文回答。\n"
        "规则：\n"
        "1) 答案只能基于上下文内容，不允许编造。\n"
        "2) 如果上下文不足以回答，直接说明无法从FAQ确认。\n\n"
        f"FAQ上下文:\n{context}\n\n"
        f"用户问题:\n{query}\n\n"
        "请给出最终回答，尽量简洁、可操作。\n"
    )

    # 4. 调本地 Ollama（Qwen）
    ollama_url = "http://127.0.0.1:11434/api/generate"
    payload = {
        "model": "qwen2.5:3b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.2,
            "num_predict": 200
        }
    }

    llm_res = http_post_json(ollama_url, payload, timeout=120)
    answer = llm_res.get("response", "").strip()

    # 5. 打印生成答案
    print("=== Generated Answer ===")
    print(answer)


if __name__ == "__main__":
    main()
