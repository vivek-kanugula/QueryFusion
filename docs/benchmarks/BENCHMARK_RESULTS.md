# QueryFusion (`Hybrid-RAG`) — Empirical IR, Concurrency & FastAPI Load Benchmarks

> **Every number below is directly measured on an isolated `pgvector/pgvector:pg16` + FastAPI instance over real repository documents (224 chunks, 30 ground-truth questions) and `grafana/k6` HTTP stress tests — separate from the optional UI `POST /api/v1/evaluation/seed` showcase.**

![QueryFusion Empirical IR and FastAPI k6 Benchmarks](../images/verified-benchmark-charts.png)

---

## 1. Test Environment & Isolation

| Component | Configuration |
| :--- | :--- |
| **Host Hardware** | Windows x64 · 11th Gen Intel Core i5-11320H (4 cores / 8 logical threads) · 15.75 GB RAM |
| **Backend & Vector Store** | Python 3.12.16 · FastAPI · isolated `pgvector/pgvector:pg16` (`vector`, HNSW cosine index) |
| **Models (Local ONNX CPU)** | Embeddings: `BAAI/bge-small-en-v1.5` (384-d) · Reranker: `BAAI/bge-reranker-base` |
| **Corpus & Ground Truth** | 13 engineering Markdown files (`263,609` bytes) &rarr; **`224` chunks** · **30** curated ground-truth queries across `exact-identifier`, `factual-lookup`, and `multi-concept` |
| **LLM Quota Isolation** | Retrieval & FastAPI endpoints benchmarked directly without calling live external Gemini/Groq APIs |

---

## 2. Corpus Ingestion & Indexing Throughput

| Run | ONNX Thread Config | Embedder Warmup | Total Time (`224` chunks) | Chunk Throughput | Avg per Chunk | Raw Evidence |
|---|---|---:|---:|---:|---:|---|
| **Baseline** | `OMP_NUM_THREADS=1` | 623.92 ms | 163.548 s | 1.37 chunks/s | 730.13 ms | — |
| **Post-Fix** | CPU-aware `onnx_threads=4` | **552.63 ms** | **75.455 s** (**2.17x faster**) | **2.97 chunks/s** | **336.85 ms** | [ingestion JSON](qf_ingestion_benchmark_postfix.json) |

---

## 3. Empirical Retrieval Quality & Per-Strategy Latency

Evaluated on a cold query-embedding cache (`_embed_query_cached.cache_clear()` before each pass). Full-rerank and adaptive-rerank runs cover a 12-query balanced subset (4 queries per category).

| Strategy | Queries | MRR | NDCG@5 | Precision@5 | Recall@5 | Exact-ID MRR | Multi-Concept MRR | Wall p50 | Wall p95 | Bypassed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bm25_only`** | 30 | **0.7105** | **0.5744** | **0.3867** | **0.5529** | **0.7754** | 0.7367 | **18.18 ms** | **23.79 ms** | 0 / 30 |
| **`dense_only`** | 30 | 0.5476 | 0.4018 | 0.2733 | 0.4009 | 0.5658 | 0.6417 | 36.38 ms | 72.68 ms | 0 / 30 |
| **`hybrid_rrf` (`α=0.5`)** | 30 | **0.6691** | 0.4919 | 0.3333 | 0.4634 | 0.6562 | **0.8000** | 59.07 ms | 118.13 ms | 0 / 30 |
| **`hybrid_rerank`** *(post-fix)* | 12 | 0.6417 | 0.4091 | 0.2667 | 0.3502 | 0.6250 | **1.0000** | **9,196.77 ms** | **10,295.92 ms** | 0 / 12 |
| **`hybrid_rerank_adaptive`** *(post-fix)* | 12 | 0.6111 | 0.3263 | 0.2167 | 0.2530 | 0.6250 | **1.0000** | **123.46 ms** | 11,239.48 ms | **6 / 12 (50%)** |

### What Empirical Testing Proved & Fixed
1. **Hybrid RRF solves conceptual & identifier fusion:** `hybrid_rrf` improved **overall MRR by +22.2%** (`0.5476 -> 0.6691`) and lifted **multi-concept MRR to `0.8000`** (`1.0000` with cross-encoder reranking) over `dense_only` (`0.5658` exact-identifier MRR showed dense search alone struggles on symbols/IDs).
2. **Adaptive Bypass Needed Consensus Logic:** Baseline RRF `s1/s2 >= 1.35` bypassed **`0 / 12`** queries because dense + sparse top candidates converge cleanly near `~1–2%` delta. Adding an RRF top-rank consensus check (`both arms agree on #1` or top-1/top-2 ratio >= `1.35`) safely bypassed **`6 / 12` (50%)** of obvious queries, cutting **median `hybrid_rerank_adaptive` latency by `162.6x`** (`20,076.24 ms -> 123.46 ms`, average `20,621.96 ms -> 5,201.19 ms`).
3. **Full Passages Matter for Cross-Encoder Accuracy:** Testing 1200-char passage truncation during debugging dropped `hybrid_rerank` MRR from `0.6417 -> 0.4750`; therefore `reranker_max_chars` remains `0` (full passage) by default.

Raw dataset & per-stage breakdowns: [qf_retrieval_and_concurrency_postfix.json](qf_retrieval_and_concurrency_postfix.json).

---

## 4. Concurrency Retrieval Stress Tests (`ThreadPoolExecutor`)

| Mode | Workers | Queries | Errors | Baseline QPS (p50) | Post-Fix QPS (p50) | Post-Fix p95 |
|---|---:|---:|---:|---|---|---|
| `bm25_only` | 20 | 100 | 0 | 66.45 QPS (`294.18 ms`) | **76.09 QPS** (`242.59 ms`) | 306.40 ms |
| `dense_only` *(uncached)* | 8 | 40 | 0 | 57.55 QPS (`125.38 ms`) | **62.76 QPS** (`115.75 ms`) | 152.17 ms |
| `dense_only` *(warm cache)* | 40 | 100 | 0 | 40.19 QPS (`102.65 ms`) | **65.66 QPS** (`303.96 ms`) | **988.29 ms** *(down from 2,277.96 ms)* |
| `hybrid_rrf` *(uncached)* | 8 | 40 | 0 | 26.79 QPS (`293.84 ms`) | **35.95 QPS** (`205.60 ms`) | 278.41 ms |
| `hybrid_rerank_adaptive` | 8 | 12 | 0 | 0.05 QPS (`118,511.78 ms`) | **0.20 QPS** (`373.74 ms`) | 60,097.77 ms |

---

## 5. Live FastAPI + `pgvector` HTTP `k6` Load Tests

Traffic mix across `GET /api/v1/documents`, `POST /api/query/classify`, and `GET /health/db`. Fixed N+1 document chunk queries with SQL `GROUP BY` and expanded default SQLAlchemy pool (`db_pool_size=10`, `db_max_overflow=10`).

| Load Profile | Baseline `req/s` (Count) | Post-Fix `req/s` (Count) | Throughput Gain | Error Rate | Post-Fix Overall `p50` / `p95` | `GET /documents` p95 (`Before -> After`) | Raw Evidence |
|---|---:|---:|---:|---:|---|---|---|
| **30 VUs · 30s** | 30.42 (`948`) | **171.19** (`5,162`) | **5.63x** | **0.00%** | **168.89 / 281.35 ms** | `2,156.46 -> 312.80 ms` | [30vu JSON](qf_k6_30vu_30s_postfix.json) |
| **120 VUs · 30s** | 28.44 (`1,003`) | **179.77** (`5,498`) | **6.32x** | **0.00%** | **669.63 / 1,153.59 ms** | `10,517.20 -> 1,326.48 ms` | [120vu JSON](qf_k6_120vu_30s_postfix.json) |
| **200 VUs · 30s** | 21.64 (`866`, 101 interrupted) | **170.32** (`5,287`, **0** interrupted) | **7.87x** | **0.00%** | **1,156.81 / 2,310.46 ms** | `17,859.94 -> 2,629.40 ms` | [200vu JSON](qf_k6_200vu_30s_postfix.json) |

---

## 6. Automated Test & Static Analysis Verification

- **Backend Lint:** `uv run ruff check src/ tests/` &rarr; `All checks passed!`
- **Backend Unit & Integration Suite:** `uv run pytest tests/ -q` &rarr; **`1,100 passed`** (`0` failed, `0` skipped)
- **Frontend Lint & Build:** `oxlint` (`0` warnings, `0` errors) · `tsc -b && vite build` clean
