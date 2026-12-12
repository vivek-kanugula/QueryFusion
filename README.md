<div align="center">

# QueryFusion (`Hybrid-RAG`)

### Hybrid Information Retrieval, Cross-Encoder Reranking & Self-Correcting RAG Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](#tech-stack)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat-square&logo=fastapi&logoColor=white)](#api-reference)
[![React 19](https://img.shields.io/badge/React-19-20232A?style=flat-square&logo=react&logoColor=61DAFB)](#tech-stack)
[![PostgreSQL pgvector](https://img.shields.io/badge/pgvector-HNSW_Cosine-4169E1?style=flat-square&logo=postgresql&logoColor=white)](#database-schema-er-diagram)
[![BM25s](https://img.shields.io/badge/Sparse-BM25s_Lexical-8B5CF6?style=flat-square)](#system-architecture--uml-diagrams)
[![Tests Passing](https://img.shields.io/badge/Pytest-1%2C100_Passed-10B981?style=flat-square)](#verified-benchmarks--test-results)

*Full-stack Retrieval-Augmented Generation platform fusing dense semantic vectors (`BAAI/bge-small-en-v1.5` in PostgreSQL `pgvector` HNSW) with exact-identifier lexical search (`BM25s`), weighted Reciprocal Rank Fusion ($\alpha$-RRF), Adaptive Cross-Encoder Consensus Bypass (`BAAI/bge-reranker-base`), Corrective RAG (CRAG) fallbacks, NLI claim verification, and live SSE stage tracing.*

</div>

---

## Table of Contents

- [What Is QueryFusion?](#what-is-queryfusion)
- [Why QueryFusion?](#why-queryfusion)
- [End-to-End Application Flow](#end-to-end-application-flow)
- [Verified Benchmarks & Empirical IR Proof](#verified-benchmarks--empirical-ir-proof)
- [System Architecture & UML Diagrams](#system-architecture--uml-diagrams)
  - [Hybrid Retrieval & Generation Pipeline Architecture](#1-hybrid-retrieval--generation-pipeline-architecture)
  - [Streaming RAG & Adaptive Reranking Sequence Diagram](#2-streaming-rag--adaptive-reranking-sequence-diagram)
  - [Document Ingestion State & Dual-Index Compensation Flow](#3-document-ingestion-state--dual-index-compensation-flow)
  - [Core Pipeline & Generation Domain Class Diagram](#4-core-pipeline--generation-domain-class-diagram)
  - [PostgreSQL & pgvector Schema ER Diagram](#5-postgresql--pgvector-schema-er-diagram)
- [Core Engineering Features](#core-engineering-features)
- [Interactive Workspace Screenshots](#interactive-workspace-screenshots)
- [Tech Stack](#tech-stack)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)

---

## What Is QueryFusion?

<div align="justify">

**QueryFusion (`Hybrid-RAG`)** is a full-stack Retrieval-Augmented Generation and information-retrieval benchmarking platform built with **Python 3.12**, **FastAPI**, **PostgreSQL (`pgvector` HNSW)**, **BM25s**, **FastEmbed ONNX**, and **React 19 / TypeScript**.

Instead of hiding retrieval behind an opaque wrapper, QueryFusion provides an inspectable four-module workspace (**Documents**, **Q&A**, **Diagnostics**, and **Evaluation**) where users upload source documents, stream grounded answers with citations, compare chunking splits side by side, and inspect candidate scores across Dense, Sparse, RRF Fusion, and Cross-Encoder stages.

</div>

---

## Why QueryFusion?

<div align="justify">

Standard dense-vector RAG struggles with real engineering corpora for three practical reasons:

1. **Exact Identifiers Get Missed:** Dense embeddings capture paraphrased concepts well, but frequently lose precision on exact API endpoints, SQL column names, configuration flags, or error codes (where lexical BM25 excels).
2. **Naive Cross-Encoder Reranking Is Slow on CPU:** Running a cross-encoder over every candidate adds seconds of ONNX CPU latency per query, even on straightforward queries where dense and sparse retrievers already agree on the top document.
3. **Silent Hallucinations Lack Traceability:** Without per-claim verification, corrective fallbacks, or stage-by-stage trace inspection, users cannot tell whether a bad answer came from chunking, retrieval, or generation.

QueryFusion solves these together by fusing dual-arm hybrid search ($\alpha$-RRF), bypassing redundant cross-encoder scoring via RRF consensus detection, verifying generated claims with Corrective RAG (CRAG) fallbacks, and exposing every stage live over SSE.

</div>

---

## End-to-End Application Flow

<div align="justify">

From document upload to cited answer streaming and evaluation, execution follows six stages:

1. **Document Upload & Adaptive Chunking:** Users upload PDF, Markdown, HTML, TXT, or DOCX files (or load sample engineering docs) through the UI or `POST /api/v1/documents` (`?background=true`). Each file creates a `processing` record, gets parsed into structured sections (`ParsedDocument`), and splits using `fixed`, `structure`, `semantic`, or `auto` chunking.
2. **Dual-Index Ingestion (`pgvector` + `BM25s`):** Chunks are embedded locally via `BAAI/bge-small-en-v1.5` (384-d ONNX) and written transactionally into PostgreSQL `documents` + `document_chunks` (HNSW cosine index) while `Bm25Store` updates the stemmed lexical index. Progress streams via `GET /api/jobs/{job_id}/events` (or `GET /api/v1/documents/{id}/status`), with compensating rollback if either index write fails before marking the document `ready`.
3. **Query Classification & Parallel Hybrid Retrieval:** When a question arrives at `POST /api/query/stream`, optional `adaptive_alpha` classifies intent (`exact-identifier`, `factual-lookup`, `multi-concept`) to tune $\alpha$. Dense vector search (`pgvector` HNSW, LRU-cached query embedding) and sparse `BM25s` retrieval then execute concurrently on top-30 candidates and merge via weighted Reciprocal Rank Fusion ($\alpha$-RRF, $k=60$).
4. **Adaptive Cross-Encoder Consensus Gate:** With `adaptive_rerank=true`, `_has_rrf_consensus_skip` / `should_skip_reranker` checks whether dense and sparse arms agree unanimously on rank `#1` or a top hit holds a dominant lead (`ratio >= 1.35`). Clear winners skip cross-encoder inference (`~0 ms` rerank); ambiguous top candidates are scored cleanly by `BAAI/bge-reranker-base`.
5. **Grounded Generation, NLI Verification & CRAG:** Surviving chunks are assembled with lost-in-the-middle ordering and passed to **Google Gemini**, **Groq**, or **Ollama** (fronted by PostgreSQL `LLMCache`), yielding inline `[1]`, `[2]` citations. NLI claim verification computes `CompositeConfidence`; if confidence drops below `0.5` (`enable_crag=true`), `execute_corrective_fallback` performs recovery re-retrieval.
6. **Live SSE Streaming & 4-Stage Diagnostics:** Every milestone (`started`, `dense`, `sparse`, `rrf`, `rerank`, `retrieval_complete`, `generation`, `verification`, `corrective_fallback`, `answer`, `completed`) streams to the Q&A view in real time, and `GET /api/traces/{trace_id}` opens the 4-stage candidate diff inside the Diagnostics inspector.

</div>

---

## Verified Benchmarks & Empirical IR Proof

> **All metrics below are directly measured on an isolated `pgvector/pgvector:pg16` + FastAPI deployment over a real 224-chunk corpus and 30 curated ground-truth queries — completely independent of the UI showcase seed endpoint.** Full raw JSON files and methodology are committed in [`docs/benchmarks/`](docs/benchmarks/BENCHMARK_RESULTS.md).

![QueryFusion Empirical IR and FastAPI k6 Benchmarks](docs/images/verified-benchmark-charts.png)

### 1. Empirical Retrieval Quality (Ground-Truth IR Benchmark)

| Strategy | Queries | MRR | NDCG@5 | Precision@5 | Recall@5 | Exact-ID MRR | Multi-Concept MRR | Wall p50 | Wall p95 | Bypassed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`bm25_only`** | 30 | **0.7105** | **0.5744** | **0.3867** | **0.5529** | **0.7754** | 0.7367 | **18.18 ms** | **23.79 ms** | 0 / 30 |
| **`dense_only`** | 30 | 0.5476 | 0.4018 | 0.2733 | 0.4009 | 0.5658 | 0.6417 | 36.38 ms | 72.68 ms | 0 / 30 |
| **`hybrid_rrf` (`α=0.5`)** | 30 | **0.6691** | 0.4919 | 0.3333 | 0.4634 | 0.6562 | **0.8000** | 59.07 ms | 118.13 ms | 0 / 30 |
| **`hybrid_rerank`** *(post-fix)* | 12 | 0.6417 | 0.4091 | 0.2667 | 0.3502 | 0.6250 | **1.0000** | **9,196.77 ms** | **10,295.92 ms** | 0 / 12 |
| **`hybrid_rerank_adaptive`** *(post-fix)* | 12 | 0.6111 | 0.3263 | 0.2167 | 0.2530 | 0.6250 | **1.0000** | **123.46 ms** | 11,239.48 ms | **6 / 12 (50%)** |

<div align="justify">

- **+22.2% Overall MRR Lift:** `hybrid_rrf` improved Mean Reciprocal Rank from `0.5476` (`dense_only`) to **`0.6691`** and reached **`0.8000`** multi-concept MRR (`1.0000` with cross-encoder reranking).
- **162.6x Median Speedup (`hybrid_rerank_adaptive`):** Adding RRF consensus detection safely bypassed cross-encoder scoring on **6 / 12 (50%)** queries, dropping median wall latency from `20,076.24 ms` &rarr; **`123.46 ms`** (and CPU-aware ONNX threading sped up full reranking **`2.22x`** at p50: `20,414.98 ms` &rarr; **`9,196.77 ms`**).
- **Corpus Ingestion Speedup:** Scaling ONNX CPU threads (`min(4, cpu_count)`) reduced full 13-file / 224-chunk ingestion from `163.548 s` (`1.37 chunks/s`) &rarr; **`75.455 s` (`2.97 chunks/s`, `2.17x` faster)**.

</div>

### 2. High-Concurrency & Live FastAPI `k6` Load Benchmarks

*(Benchmarking retrieval & API metadata paths directly without calling live external Gemini/Groq APIs. Concurrency pool raised to `db_pool_size=10, db_max_overflow=10` and `GET /api/v1/documents` N+1 chunk count queries replaced with SQL `GROUP BY`.)*

| Workload / `k6` Profile | Baseline (`req/s` or `QPS`) | Post-Fix (`req/s` or `QPS`) | Improvement | Error Rate | Post-Fix Latency (`p50 / p95`) | Raw JSON |
|---|---:|---:|---:|---:|---|---|
| **FastAPI `k6` · 30 VUs · 30s** | 30.42 req/s (`948`) | **171.19 req/s** (`5,162`) | **5.63x** | **0.00%** | **168.89 / 281.35 ms** (`/documents` p95 `312.80 ms`) | [30vu JSON](docs/benchmarks/qf_k6_30vu_30s_postfix.json) |
| **FastAPI `k6` · 120 VUs · 30s** | 28.44 req/s (`1,003`) | **179.77 req/s** (`5,498`) | **6.32x** | **0.00%** | **669.63 / 1,153.59 ms** (`/documents` p95 `1,326.48 ms`) | [120vu JSON](docs/benchmarks/qf_k6_120vu_30s_postfix.json) |
| **FastAPI `k6` · 200 VUs · 30s** | 21.64 req/s (`866`, 101 interrupted) | **170.32 req/s** (`5,287`, **0** interrupted) | **7.87x** | **0.00%** | **1,156.81 / 2,310.46 ms** (`/documents` p95 `2,629.40 ms`) | [200vu JSON](docs/benchmarks/qf_k6_200vu_30s_postfix.json) |
| **`dense_warm_cache` (40 workers)** | 40.19 QPS | **65.66 QPS** | **+63.4%** | **0.00%** | **303.96 / 988.29 ms** *(down from 2,277.96 ms)* | [eval JSON](docs/benchmarks/qf_retrieval_and_concurrency_postfix.json) |
| **`hybrid_rrf_uncached` (8 workers)** | 26.79 QPS | **35.95 QPS** | **+34.2%** | **0.00%** | **205.60 / 278.41 ms** | [eval JSON](docs/benchmarks/qf_retrieval_and_concurrency_postfix.json) |

### 3. Automated Test & Static Analysis Verification

- **Backend Lint (`uv run ruff check src/ tests/`):** `All checks passed!` (`0` errors)
- **Backend Test Suite (`uv run pytest tests/ -q`):** **`1,100 passed`** (`0` failed, `0` skipped)
- **Frontend Build & Lint (`oxlint` & `tsc -b && vite build`):** `0` warnings, `0` errors

---

## System Architecture & UML Diagrams

### 1. Hybrid Retrieval & Generation Pipeline Architecture

```mermaid
flowchart TD
    UI["React 19 + TypeScript SPA"] -->|POST /api/query/stream SSE| API["FastAPI App (Rate Limit + CORS + RequestID)"]
    UI -->|POST /api/v1/documents| IngestAPI["Documents API & JobRegistry"]

    IngestAPI -->|Parse + Chunk| Chunkers["Chunkers (fixed / structure / semantic / auto)"]
    Chunkers -->|BAAI bge-small-en-v1.5| Embedder["FastEmbed ONNX Embedder"]
    Embedder -->|Upsert HNSW Cosine| PG[("PostgreSQL 16 + pgvector")]
    Chunkers -->|Incremental Tokens| BM25["Bm25Store (Stemmer Lexical Index)"]
    IngestAPI -.->|Optional Binary| S3["S3-Compatible Object Storage"]

    API --> Classifier["Query Classifier (adaptive_alpha)"]
    Classifier --> Pool["Parallel Retrieval Pool"]
    Pool -->|Dense Top-30| PG
    Pool -->|Sparse Top-30| BM25
    PG & BM25 --> RRF["Weighted alpha-RRF Fusion (k=60)"]

    RRF -->|Unanimous #1 or Dominant Margin| Bypass["Skip Cross-Encoder (adaptive_rerank=true)"]
    RRF -->|Ambiguous Top Candidates| Reranker["Cross-Encoder Reranker (bge-reranker-base)"]

    Bypass & Reranker --> Gen["Grounded Generator (Gemini / Groq / Ollama + LLMCache)"]
    Gen --> Verifier["Claim Verifier + Composite Confidence"]
    Verifier -->|Confidence below 0.5 and enable_crag| CRAG["Corrective RAG Fallback (Query Re-retrieval)"]
    Verifier & CRAG -->|SSE stage / answer / confidence| UI
```

---

### 2. Streaming RAG & Adaptive Reranking Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    participant U as Client UI
    participant Q as QueryStreamEndpoint
    participant C as QueryClassifier
    participant D as DenseArm_pgvector
    participant S as SparseArm_Bm25Store
    participant R as AdaptiveReranker
    participant L as LLM_And_Cache
    participant V as ClaimVerifier_CRAG

    U->>Q: POST /api/query/stream (QueryRequest)
    opt adaptive_alpha = true
        Q->>C: Classify query category & compute alpha
    end
    Q-->>U: SSE stage started with trace_id

    par Concurrent Hybrid Retrieval
        Q->>D: Embed query via LRU cache + HNSW cosine search top 30
    and
        Q->>S: Stemmed BM25 lexical search top 30
    end
    Q-->>U: SSE stage rrf

    alt Consensus #1 or Score Margin at least 1.35
        R-->>Q: Bypass cross-encoder (rerank 0ms)
    else Ambiguous ranking
        Q->>R: Score top fusion_top_k via bge-reranker-base semaphore
        R-->>Q: Re-sorted top rerank_top_k candidates
    end
    Q-->>U: SSE stage retrieval_complete

    Q->>L: Check PG/memory LLMCache or generate grounded answer
    Q->>V: Verify per-claim NLI support + compute CompositeConfidence
    opt Low confidence and enable_crag = true
        Q->>V: execute_corrective_fallback()
        Q-->>U: SSE stage corrective_fallback
    end

    Q-->>U: SSE answer + verification + confidence + completed
```

---

### 3. Document Ingestion State & Dual-Index Compensation Flow

Implemented in [`index_manager.py`](src/hybrid_rag/ingest/index_manager.py) and [`documents.py`](src/hybrid_rag/api/documents.py) with live polling via `GET /api/v1/documents/{id}/status` and `GET /api/jobs/{job_id}/events`:

```mermaid
stateDiagram-v2
    [*] --> processing : Upload accepted (background=true or sync)
    processing --> embedding : Parse PDF/MD/HTML/TXT & select chunker
    embedding --> pg_flush : Insert Document + DocumentChunk (Vector 384)
    pg_flush --> bm25_sync : Bm25Store.add_chunks() or rebuild_from_db()
    bm25_sync --> ready : Transaction committed & Job COMPLETED
    pg_flush --> failed : DB / OOM / Timeout -> Rollback + status='failed'
    bm25_sync --> failed : Compensate PG state + mark Job FAILED
    ready --> [*]
```

---

### 4. Core Pipeline & Generation Domain Class Diagram

```mermaid
classDiagram
    class PipelineConfig {
        +str retrieval_strategy
        +str chunking_strategy
        +float alpha
        +int rrf_k
        +bool rerank_enabled
        +bool adaptive_rerank
        +float adaptive_ratio_threshold
    }
    class QueryTrace {
        +str trace_id
        +str query
        +PipelineConfig config
        +list~StageTrace~ stages
        +float total_duration_ms
        +add_stage(stage)
    }
    class StageTrace {
        +str stage
        +list~CandidateResult~ candidates
        +float duration_ms
        +dict metadata
    }
    class CandidateResult {
        +str chunk_id
        +float score
        +int rank
        +str content
        +dict metadata
    }
    class Bm25Store {
        +add_chunks(texts, ids, strategy, doc_ids)
        +query(text, top_k, doc_ids)
        +rebuild_from_db(db, strategy)
    }
    class GenerationResponse {
        +GroundedAnswer answer
        +VerificationResult verification
        +CompositeConfidence confidence
        +str model
        +bool cached
    }

    QueryTrace *-- PipelineConfig
    QueryTrace "1" *-- "*" StageTrace
    StageTrace "1" *-- "*" CandidateResult
```

---

### 5. PostgreSQL & `pgvector` Schema ER Diagram

Defined across SQLAlchemy models ([`document.py`](src/hybrid_rag/models/document.py), [`evaluation.py`](src/hybrid_rag/models/evaluation.py), [`cache.py`](src/hybrid_rag/models/cache.py)) and Alembic migrations:

```mermaid
erDiagram
    documents ||--o{ document_chunks : "contains HNSW 384d chunks"
    evaluation_runs ||--o{ evaluation_metrics : "records IR & faithfulness metrics"
    golden_questions }o..o{ evaluation_runs : "evaluated across"
    llm_cache {
        string key PK
        text response
        string model
        float created_at
    }
    documents {
        uuid id PK
        string filename
        string file_hash UK
        string chunking_strategy
        string status
        text error_message
    }
    document_chunks {
        uuid id PK
        uuid document_id FK
        int chunk_index
        text content
        vector_384 embedding
    }
```

---

## Core Engineering Features

<div align="justify">

- **Query Intent Classification & Dynamic $\alpha$ Tuning:** Distinguishes exact-identifier queries, factual lookups, and multi-concept reasoning to bias fusion weight $\alpha$ toward lexical or dense matches.
- **Pluggable Multi-Provider LLM Router & Cache:** Supports **Google Gemini** (`gemini-3.5-flash-lite` / `gemini-3.5-flash`), **Groq** (`openai/gpt-oss-20b`), and local **Ollama** models behind a PostgreSQL-backed `LLMCache` and per-IP burst/daily quota enforcement.
- **Chunking Strategy Comparator:** Side-by-side chunk boundary & overlap analyzer across `fixed`, `structure` (heading/page aware), `semantic` (cosine similarity shift detection), and `auto` strategies (`GET /api/v1/documents/{id}/chunk-comparison`).
- **Per-Claim NLI Verification & Corrective RAG:** Scores claim faithfulness against source passages; triggers `execute_corrective_fallback` when composite confidence falls below `0.5`.

</div>

---

## Interactive Workspace Screenshots

| Real-Time Streaming Q&A + 4-Stage Pipeline Tracer | Corpus & Chunk Strategy Management |
| :---: | :---: |
| ![Q&A Workspace](docs/images/qa_interface.png) | ![Documents Management](docs/images/documents_management.png) |

| Full Evaluation & Benchmark Dashboard UI |
| :---: |
| ![Evaluation Dashboard](docs/images/evaluation_full_dashboard.png) |

*(Note: The interactive Evaluation tab can be populated either by live evaluation runs or via demo fixture seeding at `POST /api/v1/evaluation/seed`.)*

---

## Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend API** | Python 3.12 · FastAPI · Pydantic v2 · SQLAlchemy 2.0 · Alembic · Uvicorn |
| **Vector & Sparse Search** | PostgreSQL 16 + `pgvector` (HNSW Cosine, `Vector(384)`) · `BM25s` + `PyStemmer` |
| **Local ONNX Models** | `fastembed` (`BAAI/bge-small-en-v1.5` 384-d embeddings, `BAAI/bge-reranker-base` cross-encoder) |
| **LLM Providers & Eval** | Google GenAI (`google-genai`) · Groq API · Ollama · `ragas` / `scipy` |
| **Frontend SPA** | React 19 · TypeScript 7 · Vite 8 · Tailwind CSS 4 · TanStack Query 5 · Recharts |
| **Verification** | `pytest` (1,100 tests) · `ruff` · `oxlint` · `grafana/k6` |

---

## Quick Start

### Option A: Docker Compose (`pgvector` + App)

```bash
cp .env.example .env
# Add GEMINI_API_KEY (or GROQ_API_KEY / OLLAMA_HOST) to .env
docker compose up --build -d
```

Open **`http://localhost:8080`** for the React UI and Swagger API docs at `http://localhost:8080/docs`.

### Option B: Local Development (`uv` + `pgvector` + React Dev Server)

```bash
# 1. Start PostgreSQL + pgvector container
docker compose up db -d

# 2. Configure environment & install Python dependencies
cp .env.example .env
uv sync --dev

# 3. Apply Alembic migrations & launch FastAPI backend
uv run alembic upgrade head
uv run uvicorn hybrid_rag.api.app:app --reload --port 8080

# 4. In a new terminal, launch the frontend
cd frontend && npm install && npm run dev
```

---

## API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/v1/documents` | Upload PDF/MD/HTML/TXT/DOCX & trigger pgvector + BM25 indexing (`?background=true`) |
| `POST` | `/api/v1/documents/demo` | Load bundled engineering demo corpus into PostgreSQL + BM25 |
| `GET` | `/api/v1/documents` · `/{id}/status` | List indexed documents with chunk counts or poll background ingestion status |
| `GET` | `/api/v1/documents/{id}/chunks` · `/chunk-comparison` | Inspect chunks or compare `fixed` vs `structure` vs `semantic` splits |
| `DELETE` | `/api/v1/documents/{id}` · `/batch-delete` | Remove document(s) cleanly from both pgvector and BM25 |
| `POST` | `/api/query/classify` | Predict query intent (`exact-identifier`, `factual-lookup`, `multi-concept`) & optimal $\alpha$ |
| `POST` | `/api/query/stream` | Execute Hybrid RAG + adaptive rerank + CRAG over real-time SSE events |
| `GET` | `/api/traces/{trace_id}` | Fetch per-stage Dense, Sparse, RRF, and Rerank candidate score breakdowns |
| `GET` | `/api/jobs/{job_id}/events` | Stream background upload/indexing progress via SSE |
| `GET` | `/api/v1/evaluation/results` | Query persisted retrieval & RAGAS evaluation run metrics |
| `GET` | `/health` · `/health/db` · `/health/storage` · `/ready` | Liveness, PostgreSQL pool, S3 storage, and readiness probes |

### Example Request (`POST /api/query/stream`)

```bash
curl -N -X POST http://localhost:8080/api/query/stream \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How does transactional outbox guarantee delivery without blocking ingestion?",
    "retrieval_strategy": "hybrid_rerank",
    "adaptive_rerank": true,
    "adaptive_alpha": true,
    "enable_crag": true,
    "verify": true
  }'
```

Streamed Server-Sent Events (`text/event-stream`):
```text
event: stage
data: {"name": "started", "trace_id": "4c8e2a91-...", "classification": {"category": "multi-concept", "alpha": 0.65}}

event: stage
data: {"name": "retrieval_complete", "duration_ms": 59.1, "candidates": 6}

event: answer
data: {"answer": "Notify persists the notification and outbox event in one PostgreSQL transaction...", "citations": [...], "has_sufficient_context": true}

event: completed
data: {"trace_id": "4c8e2a91-...", "model": "gemini-3.5-flash-lite", "cached": false, "retrieval_ms": 59.1}
```

---

## Author

Built by **Vivek Kanugula** — [GitHub](https://github.com/vivek-kanugula) · [LinkedIn](https://linkedin.com/in/vivek-kanugula) · [Portfolio](https://portfolio.vivekstack.dev)

Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
