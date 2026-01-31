import argparse
import json
import urllib.parse
import urllib.request


def call_api(base_url: str, query: str, method: str, topk: int, explain: int, explain_k: int):
    params = {
        "q": query,
        "method": method,
        "topk": str(topk),
        "explain": str(explain),
        "explain_k": str(explain_k),
    }
    url = base_url.rstrip("/") + "/search?" + urllib.parse.urlencode(params, safe="")
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = resp.read().decode("utf-8")
    return url, json.loads(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str, help="query text")
    parser.add_argument("--method", type=str, default="tfidf", choices=["tfidf", "bm25"])
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--explain", type=int, default=0, choices=[0, 1])
    parser.add_argument("--explain_k", type=int, default=6)
    parser.add_argument("--url", type=str, default="http://127.0.0.1:8000")
    args = parser.parse_args()

    full_url, res = call_api(args.url, args.query, args.method, args.topk, args.explain, args.explain_k)

    print("Request:", full_url)
    print("Method :", res.get("method"))
    print("Query  :", res.get("query"))
    print("TopK   :", res.get("topk"))
    print("")

    results = res.get("results", [])
    for i, r in enumerate(results, start=1):
        print(f"[{i}] id={r.get('id')}  score={r.get('score'):.4f}")
        print("Q:", r.get("question", ""))
        ans = r.get("answer", "")
        print("A:", ans if len(ans) <= 160 else ans[:160] + "...")
        if args.explain == 1:
            ex = r.get("explain") or []
            if ex:
                show = ", ".join([f"{e['token']}:{e['contribution']:.4f}" for e in ex[:args.explain_k]])
                print("Explain:", show)
        print("")


if __name__ == "__main__":
    main()
