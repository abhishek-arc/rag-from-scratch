# RAG From Scratch

A Retrieval-Augmented Generation (RAG) pipeline built **from scratch** in Python using **NumPy** and the **Google GenAI SDK** (`google-genai`) - with no high-level orchestration frameworks (no LangChain, LlamaIndex, or managed vector DB wrappers).

Designed to understand and implement every stage of RAG from first principles: PDF-to-Markdown parsing, heading-aware & sliding-window chunking, vector embeddings, cosine similarity search, persistent indexing, and grounded LLM generation.

---

## Architecture

The pipeline separates **offline indexing** from **query-time retrieval & generation**:

```text
PDF (Docling) ──▶ Markdown ──▶ Clean & Heading-Aware Chunking ──▶ Batch Embeddings (gemini-embedding-001)
                                                                            │
                                                                            ▼
                                                           data/index/ (records.json + embeddings.npy)
                                                                            │
User Query ──▶ Query Rewrite (Chat History) ──▶ Dense (Cosine) + Sparse (BM25) ──▶ RRF ──▶ Cross-Encoder Rerank ──▶ Grounded Answer
```

---

## Project Structure

```text
rag-from-scratch/
├── pyproject.toml          # Project dependencies (managed with uv)
├── .gitignore
├── evals/
│   └── rbi_eval.json       # 20-question benchmark across the full 38-page RBI RAAI Guidance PDF
└── src/
    ├── test_embedding.py   # Sanity check for gemini-embedding-001 vectors (3072-dim)
    ├── minimal_rag.py      # Minimal RAG + batched embed_texts with 429/503 retry & backoff
    ├── pdf_parser.py       # Full PDF-to-Markdown extraction using Docling
    ├── chunker.py          # Markdown cleanup, stacked heading splitting, and contextual overlap chunking
    ├── indexer.py          # Builds and persists metadata records (records.json) & embeddings (embeddings.npy)
    ├── qdrant_store.py     # Qdrant local disk collection ingestion, query_points, and metadata Filter search
    ├── bm25.py             # BM25 keyword tokenization, corpus stats, and scoring from scratch
    ├── hybrid.py           # Reciprocal Rank Fusion (RRF) merging dense & sparse rankings
    ├── reranker.py         # Cross-Encoder reranking over top candidates (MiniLM & BGE-reranker)
    ├── query_rewrite.py    # Multi-turn follow-up query rewriting using conversation history
    ├── eval.py             # Retrieval benchmark computing Hit@3 and MRR across 5 retrieval modes
    └── rag_app.py          # Interactive multi-turn RAG CLI (query rewrite + hybrid + rerank + citations)
```

---

## Key Engineering Details

- **Asymmetric Retrieval & Batched Indexing:** Embeds document chunks (`RETRIEVAL_DOCUMENT`) in batches of 50 with automatic `429`/`503` backoff retries and embeds search queries with `RETRIEVAL_QUERY` using `gemini-embedding-001`.
- **Cosine Similarity & BM25 from Scratch:** Computes normalized dot products across the `(N, 3072)` NumPy matrix (`np.dot`, `np.linalg.norm`) alongside custom BM25 (`TF-IDF` + length normalization) keyword scoring.
- **Hybrid Search & Cross-Encoder Reranking:** Merges dense semantic rankings and sparse BM25 rankings via Reciprocal Rank Fusion (`1 / (k + rank)`, `k=60`) and optionally reranks top candidates using `sentence-transformers` `CrossEncoder` models.
- **Contextual Heading-Aware Chunking:** Preserves stacked Markdown heading hierarchies (e.g., `C. Objectives > 11. The Guidance:`) and prepends `Source` + `Section` context headers before indexing.
- **Persistent Index & Qdrant Filtering:** Stores `records.json` + `embeddings.npy` on disk and supports Qdrant collection ingestion (`upsert`) with payload metadata filtering (`FieldCondition`, `Range`, `MatchValue`).
- **Multi-Turn Query Rewriting & Resilient Generation:** Rewrites conversational follow-up queries into standalone search queries before retrieval, and falls back across backup Gemini models on transient `503 ServerError` responses.

---

## Retrieval Benchmark (38-Page PDF, 145 Chunks, 20 Queries)

Evaluated with `uv run src/eval.py` against paraphrased Q&A pairs in [evals/rbi_eval.json](evals/rbi_eval.json) (`top_k=3`):

| Retrieval Mode | Hit@3 | MRR |
| :--- | :---: | :---: |
| `dense_retrieval` (`gemini-embedding-001`) | **1.000** | **0.942** |
| `bm25_retrieval` (custom BM25) | 0.800 | 0.700 |
| `hybrid_retrieval` (50/50 RRF) | 0.900 | 0.850 |
| `rerankmodel1` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) | 0.950 | 0.850 |
| `rerankmodel2` (`BAAI/bge-reranker-base`) | 0.900 | 0.825 |

> **Key takeaway:** Because `evals/rbi_eval.json` uses natural paraphrased queries (e.g., `"chatbot"` vs. `"AI System"`, `"retired"` vs. `"decommissioned"`), 3072-dim `gemini-embedding-001` outperforms exact-keyword BM25 and smaller open-source cross-encoders on this single-document corpus.

---

## Setup & Usage

### 1. Install dependencies
Requires Python `>= 3.11` and [uv](https://docs.astral.sh/uv/):

```powershell
uv sync
```

### 2. Configure API key
Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 3. Run the scripts
- **Test embeddings:**
  ```powershell
  uv run src/test_embedding.py
  ```
- **Run the minimal end-to-end RAG script** (expects `data/is456_sample.txt`):
  ```powershell
  uv run src/minimal_rag.py
  ```
- **Parse a PDF to Markdown** (expects a PDF in `data/raw/`):
  ```powershell
  uv run src/pdf_parser.py
  ```
- **Build the persistent index** (`data/index/records.json` & `data/index/embeddings.npy`):
  ```powershell
  uv run src/indexer.py
  ```
- **Query the persisted index interactively:**
  ```powershell
  uv run src/rag_app.py
  ```
- **Ingest & test Qdrant metadata filtering:**
  ```powershell
  uv run src/qdrant_store.py
  ```
- **Run the 20-question retrieval benchmark:**
  ```powershell
  uv run src/eval.py
  ```

---

## Roadmap

- [x] Minimal end-to-end RAG pipeline with NumPy cosine similarity
- [x] PDF parsing to Markdown with Docling
- [x] Heading-aware & sliding-window chunking with metadata
- [x] Persistent disk index (`records.json` + `embeddings.npy`) & Qdrant vector store (`src/qdrant_store.py`)
- [x] Interactive multi-turn RAG CLI (`src/rag_app.py`) with conversational query rewriting (`src/query_rewrite.py`)
- [x] Hybrid search (BM25 + dense vectors via RRF) & Cross-Encoder reranking (`src/reranker.py`)
- [x] Contextual chunking with stacked heading hierarchy & 20-question retrieval benchmark (`src/eval.py`)
- [ ] Strict inline citations (`[1]`, `[2]`) & abstention
- [ ] Answer faithfulness & context-recall evaluation
- [ ] FastAPI serving endpoint
