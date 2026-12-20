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
User Query ──▶ Dense (Cosine) + Sparse (BM25) ──▶ Reciprocal Rank Fusion (RRF) ──▶ Grounded LLM Answer
```

---

## Project Structure

```text
rag-from-scratch/
├── pyproject.toml          # Project dependencies (managed with uv)
├── .gitignore
└── src/
    ├── test_embedding.py   # Sanity check for gemini-embedding-001 vectors (3072-dim)
    ├── minimal_rag.py      # End-to-end minimal RAG over plain text (cosine similarity + threshold + generation)
    ├── pdf_parser.py       # PDF-to-Markdown extraction using Docling (with page_range support)
    ├── chunker.py          # Markdown cleanup, heading-based section splitting, and sliding-window overlap chunking
    ├── indexer.py          # Builds and persists metadata records (records.json) & vector matrix (embeddings.npy)
    ├── bm25.py             # BM25 keyword tokenization, corpus stats, and scoring from scratch
    ├── hybrid.py           # Reciprocal Rank Fusion (RRF) merging dense & sparse rankings
    └── rag_app.py          # Interactive hybrid RAG query CLI over the persisted index with citations
```

---

## Key Engineering Details

- **Asymmetric Retrieval Embeddings:** Embeds document chunks with `task_type="RETRIEVAL_DOCUMENT"` and search queries with `task_type="RETRIEVAL_QUERY"` using `gemini-embedding-001`.
- **Cosine Similarity & BM25 from Scratch:** Computes normalized dot products across the `(N, 3072)` NumPy matrix (`np.dot`, `np.linalg.norm`) alongside custom BM25 (`TF-IDF` + length normalization) keyword scoring.
- **Hybrid Search via Reciprocal Rank Fusion (RRF):** Merges dense semantic rankings and sparse BM25 rankings using `1 / (k + rank)` (`k=60`) so exact identifiers and semantic phrasing both surface.
- **Heading-Aware + Sliding-Window Chunking:** Splits Markdown by `#` headings first so unrelated sections never bleed together, then chunks each section with configurable `chunk_size` and `overlap` while attaching metadata (`chunk_id`, `source`, `section`, `text`).
- **Two-Layer Grounding:** Filters weak matches with a `min_score` cosine threshold and constrains generation (`gemini-3.5-flash-lite`) to answer strictly from retrieved context.
- **Persistent Disk Index:** Saves chunk metadata (`records.json`) and binary float32 embeddings (`embeddings.npy`) separately so documents are indexed once and queried quickly.
- **Resilient Generation:** Handles transient API `503 ServerError` responses with automatic model fallback.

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

---

## Roadmap

- [x] Minimal end-to-end RAG pipeline with NumPy cosine similarity
- [x] PDF parsing to Markdown with Docling
- [x] Heading-aware & sliding-window chunking with metadata
- [x] Persistent disk index (`records.json` + `embeddings.npy`)
- [x] Interactive query CLI with section citations (`src/rag_app.py`)
- [x] Hybrid search (BM25 + dense vectors via Reciprocal Rank Fusion)
- [ ] Automated retrieval & faithfulness evaluation
