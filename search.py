"""CLI 入口：转发到 TFIDF 或 BM25 的检索脚本。"""
import sys
import subprocess

def main():
    if len(sys.argv) < 3:
        print('Usage: python search.py [tfidf|bm25] "你的问题" [topk]')
        sys.exit(1)

    method = sys.argv[1].lower()
    query_and_k = sys.argv[2:]  # 这里包含：问题文本 + 可选的topk

    if method not in ("tfidf", "bm25"):
        print("method must be tfidf or bm25")
        sys.exit(1)

    if not query_and_k:
        print("query is empty")
        sys.exit(1)

    # 关键改动在这里：不再自己拼 query，而是把后面的参数全部透传给子脚本
    if method == "tfidf":
        cmd = ["python", "tfidf_search.py"] + query_and_k
    else:
        cmd = ["python", "bm25_search.py"] + query_and_k

    subprocess.run(cmd)

if __name__ == "__main__":
    main()
