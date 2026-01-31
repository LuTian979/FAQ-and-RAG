# FAQ 检索与生成式问答（RAG Demo） / FAQ Retrieval & RAG Demo

一个轻量级端到端 FAQ 检索系统，包含检索与本地生成两条链路：  
- 检索链路：TFIDF（字符 n-gram）与 BM25（jieba 分词）  
- 生成链路：检索 TopK 结果作为上下文，调用本地 Ollama 模型生成答案  

A lightweight end-to-end FAQ system with both retrieval and local generation:  
- Retrieval: TFIDF (char n-grams) and BM25 (jieba tokenization)  
- Generation: TopK retrieved FAQs as context, answered by local Ollama model

---

# 功能特性 / Features
- 支持 TFIDF 与 BM25 两种检索方式  
  TFIDF + BM25 retrieval backends
- 支持 TopK 参数化检索  
  Configurable TopK retrieval
- 支持 explain 可解释性输出  
  Explainable output (`explain=1`)
- 支持离线评估（Recall@K、MRR）  
  Offline evaluation (Recall@K, MRR)
- 支持本地大模型（Ollama + Qwen）生成式问答  
  Local LLM answering with Ollama + Qwen

---

# 目录结构 / Structure
```
.
├─ api_server.py        # FastAPI 服务 / FastAPI service
├─ build_index.py       # 构建 TFIDF/BM25 索引 / Build indexes
├─ demo_cli.py          # 调用 API 的 CLI / API demo CLI
├─ eval.py              # 离线评估 / Offline evaluation
├─ rag_local.py         # 本地 RAG 演示 / Local RAG demo
├─ search.py            # CLI 统一入口 / CLI entry
├─ tfidf_search.py      # TFIDF CLI
├─ bm25_search.py       # BM25 CLI
├─ data/
│  ├─ faq.jsonl          # FAQ 数据 / FAQ data
│  ├─ eval.jsonl         # 评估集合 / Eval set
│  └─ stopwords_zh.txt   # 中文停用词 / Chinese stopwords
└─ index/
   ├─ tfidf.pkl          # TFIDF 索引 / TFIDF index
   └─ bm25.pkl           # BM25 索引 / BM25 index
```

---

# 数据格式 / Data Format

## data/faq.jsonl
每行一个 JSON 对象：  
Each line is a JSON object:
- `id` (string) : FAQ 唯一标识 / Unique id
- `category` (string) : FAQ 分类 / Category
- `question` (string) : 标准问题 / Canonical question
- `aliases` (list[string]) : 别名/改写（可选）/ Aliases (optional)
- `answer` (string) : 标准答案 / Answer
- `keywords` (list[string]) : 关键词（可选）/ Keywords (optional)
- `difficulty` (int) : 难度等级（可选）/ Difficulty (optional)
- `source` (string) : 来源（可选）/ Source (optional)
- `updated_at` (string) : 更新时间（例如 `2026-01-27`）/ Updated date (e.g. `2026-01-27`)

## data/eval.jsonl
每行一个 JSON 对象：  
Each line is a JSON object:
- `query` (string) : 测试查询 / Query
- `gold_id` (string) : 正确答案对应 FAQ `id` / Gold FAQ `id`

---

# 快速开始 / Quick Start

## 安装依赖 / Install Dependencies
```bash
pip install fastapi uvicorn numpy scikit-learn jieba pydantic
```

## 构建索引 / Build Indexes
```bash
python build_index.py
```
会生成 `index/tfidf.pkl` 与 `index/bm25.pkl`。  
This generates `index/tfidf.pkl` and `index/bm25.pkl`.

## 启动服务 / Start API Service
```bash
uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload
```

---

# 使用方式 / Usage

## API 调用示例 / API Examples
- 浏览器 URL / Browser URL:
```
http://127.0.0.1:8000/search?q=loss&method=tfidf&topk=5
```
- PowerShell iwr:
```powershell
iwr "http://127.0.0.1:8000/search?q=loss&method=bm25&topk=5"
```

## CLI 调用 / CLI Usage
```
python search.py tfidf "loss 不下降怎么办" 5
python search.py bm25 "loss 不下降怎么办" 5
```

## API Demo CLI / API Demo CLI
```
python demo_cli.py "loss 不下降怎么办" --method tfidf --topk 5 --explain 1 --explain_k 6
```

## 本地 RAG 演示 / Local RAG Demo
```bash
ollama pull qwen2.5:3b
python rag_local.py tfidf 5 "loss 不下降怎么办"
```
说明：`rag_local.py` 会先请求本地 FAQ API，再调用 Ollama 生成答案。  
Note: `rag_local.py` calls the local FAQ API first, then generates with Ollama.

---

# 评估 / Evaluation

## 运行评估 / Run Evaluation
```bash
python eval.py
```

## 指标定义 / Metrics
- `Recall@K`：前 K 个结果命中正确答案的比例  
  Hit rate of the correct answer within top-K
- `MRR`：Mean Reciprocal Rank，正确答案名次倒数的平均值  
  Mean Reciprocal Rank over all queries

## 实验结果 / Results
（2026-01-27，基于 `data/eval.jsonl`）  
(2026-01-27, based on `data/eval.jsonl`)

| 方法 Method | Recall@5 | Recall@10 | MRR |
| --- | --- | --- | --- |
| TFIDF | 0.949 | 0.962 | 0.846 |
| BM25 | 0.833 | 0.872 | 0.715 |

结论：TFIDF（字符 n-gram）更稳健，适应中英混写、错别字与噪声；BM25 更依赖分词质量。  
Conclusion: TFIDF (char n-grams) is more robust to mixed-language text and noisy inputs; BM25 depends more on tokenization quality.

---

# 可解释性 / Explainability
设置 `explain=1` 会返回贡献度最高的 n-gram（TFIDF）或 token（BM25）。  
`explain=1` returns top contributing n-grams (TFIDF) or tokens (BM25).

示例 / Example:
```
http://127.0.0.1:8000/search?q=loss&method=bm25&topk=5&explain=1&explain_k=6
```

---

# 常见问题 / Troubleshooting
- 提示找不到 `rag_local.py`：确认在项目根目录下执行，或使用绝对路径调用。  
  If `rag_local.py` is not found, run from project root or use an absolute path.

---

# 可扩展方向 / Extensions
- 引入 rerank（如交叉编码器）提升排序精度  
  Add rerankers (e.g., cross-encoders) for higher precision
- Query expansion（同义词/术语扩展）增强召回  
  Query expansion for better recall
- 学习型排序（LTR）融合多特征  
  Learning-to-rank with multiple features
