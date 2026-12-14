# Advanced Production Hybrid RAG Engine

[![CI](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/ci.yml)
[![CodeQL Analysis](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/codeql.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/codeql.yml)
[![Lint & Quality](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/lint.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/lint.yml)
[![Docker Build](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/docker.yml/badge.svg)](https://github.com/ShashankS1011/advanced-hybrid-rag/actions/workflows/docker.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Good First Issues](https://img.shields.io/github/issues/ShashankS1011/advanced-hybrid-rag/good%20first%20issue?label=good%20first%20issues&color=7057ff)](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22)

An open-source, production-grade retrieval-augmented generation (RAG) engine built for explainable, page-cited question answering over complex documents (`.pdf`, `.txt`, `.md`, `.csv`, `.tsv`).

It combines **table-aware PyMuPDF ingestion**, **SHA-256 isolated hybrid retrieval (BM25 + ChromaDB)**, **query-adaptive dynamic weighting**, **FlashRank cross-encoder reranking**, **multi-layered security guardrails**, and **Groq Llama 3 streaming** via both a **Streamlit Web UI** and a **FastAPI REST / SSE API**.

---

## Self-Hosted & One-Click Cloud Deploy

Run the engine locally via Streamlit, FastAPI, or Docker Compose, or deploy your own private copy on Streamlit Community Cloud using your own `GROQ_API_KEY`:

[![Deploy to Streamlit Cloud](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=ShashankS1011/advanced-hybrid-rag&branch=main&mainModule=app.py)

It preloads `data/financial_report.pdf` (`Acme Corporation Q4 2025`) or lets you upload custom PDFs, Markdown/text notes, and CSV/TSV datasets directly in the sidebar. For Streamlit Cloud deployments, set `GROQ_API_KEY` in **App Settings > Secrets**.

---

## Architecture

```mermaid
flowchart TD
    User([User Question + History]) --> Security[API & Prompt Security Guardrails]
    Security --> Cache{Semantic Query Cache}
    Cache --> |Hit| Response[Cited Response + Telemetry]
    Cache --> |Miss| Condenser[Conversational Query Condenser]
    Condenser --> Decompose[Compound Query Decomposition]
    Decompose --> Retrieval[Adaptive Hybrid Retrieval Engine]

    subgraph Ingestion [Multi-Format Ingestion & Indexing]
        Docs[PDF / TXT / MD / CSV / TSV] --> Parser[PyMuPDF + Table Formatter]
        Parser --> Splitter[Recursive Token-Aware Splitter]
        Splitter --> Chunks[Chunks + SHA-256 Metadata]
        Chunks --> BM25Index[Score-Filtered BM25 Index]
        Chunks --> ChromaDB[Isolated ChromaDB Collection]
    end

    Retrieval --> |Sparse Search| BM25Index
    Retrieval --> |Dense Search| ChromaDB
    BM25Index --> Ensemble[Adaptive Ensemble]
    ChromaDB --> Ensemble
    Ensemble --> Reranker[FlashRank Cross-Encoder]
    Reranker --> Prompt[Grounded Citation Prompt]
    Prompt --> LLM[Groq Llama 3 Streaming LLM]
    LLM --> Response
```

---

## Core Capabilities

- **Multi-Format Ingestion & Table Extraction:** Parses layout-rich PDFs (`PyMuPDF` with Markdown table reconstruction) alongside `.txt`, `.md`, `.csv`, and `.tsv` files.
- **Document-Isolated Vector Stores:** Namespaces ChromaDB collections with SHA-256 content hashes so uploaded files never contaminate each other.
- **Query-Adaptive Hybrid Weighting:** Automatically shifts Ensemble weights toward BM25 (`0.3 dense / 0.7 sparse`) for numeric, currency, and quarter/date queries, and toward dense embeddings (`0.7 dense / 0.3 sparse`) for conceptual questions.
- **Compound Query Decomposition & Semantic Cache:** Splits multi-clause queries into focused sub-queries, deduplicates candidates, and caches standalone answers keyed by document hash and live tuning parameters.
- **Cross-Encoder Reranking & Live Telemetry:** Reranks retrieved chunks with `FlashRank` (`ms-marco-TinyBERT-L-2-v2`) and displays latency, cache status, active hybrid weights, and inspectable relevance scores.
- **API & Prompt Security Guardrails:** Enforces prompt-injection regex inspection, payload size limits (500-char queries, 50 MB uploads), CWE-22 path sanitization, duplicate-request debouncing, per-session/daily quotas, and credential redaction (`gsk_...`, bearer tokens, local paths).
- **Dual Interfaces & Evaluation:** Includes the Streamlit UI (`app.py`), FastAPI REST + SSE streaming service (`src/api.py`), and automated benchmarking (`src/evaluate.py`).

---

## Quick Start

### Prerequisites
- Python 3.11+
- A free [Groq API Key](https://console.groq.com/keys)

### Local Installation

```bash
git clone https://github.com/ShashankS1011/advanced-hybrid-rag.git
cd advanced-hybrid-rag

python -m venv venv
# Linux / macOS:
source venv/bin/activate
# Windows PowerShell:
.\venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` in `.env` (see [`.env.example`](.env.example) for all retrieval, chunking, and security tuning variables).

### Launch Options

**1. Streamlit Web UI**
```bash
streamlit run app.py
```
Open `http://localhost:8501`.

**2. FastAPI REST & SSE Server**
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```
Open `http://localhost:8000/docs` for interactive Swagger documentation.

```bash
# Health check
curl http://localhost:8000/health

# Upload a document (.pdf, .txt, .md, .csv, .tsv)
curl -X POST "http://localhost:8000/upload" -F "file=@data/financial_report.pdf"

# Synchronous Q&A
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What was the total revenue in Q4 2025?", "document_path": "data/financial_report.pdf", "chat_history": []}'

# Streaming SSE
curl -N -X POST "http://localhost:8000/stream" \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize operational risks for FY2026.", "document_path": "data/financial_report.pdf", "chat_history": []}'
```

**3. Docker Compose (UI + API)**
```bash
docker compose up --build
```
Exposes the Streamlit UI on port `8501` and FastAPI on port `8000`.

---

## Evaluation & Retrieval Benchmarks

### Public Multi-Corpus Benchmark (`arXiv:2005.11401` + `IETF RFC 9110`)

Instead of evaluating only on toy 1-page samples, `src/evaluate.py --suite public` downloads and indexes two standard, publicly verifiable documents (**759 chunks total**, `top_k=4`, warm CPU execution, zero LLM keys required):

1. **Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*** (`arXiv:2005.11401` — 19 pages, **94 chunks**, 10 queries covering DPR/BERT equations, FAISS indexing, decoding, and Table 1/2/4 metrics)
2. **IETF RFC 9110, *HTTP Semantics*** (`rfc9110.txt` — **665 chunks**, 10 queries covering status codes `308`/`413`/`422`/`426`, section rules `9.2.1`/`13.2.2`, `Retry-After`, and `Vary`)

| Retrieval Strategy | Evidence Recall@4 | Rank-1 Hit@4 | MRR@4 | Missed Queries | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25-Only (Lexical) | 85.00% | 60.00% | 0.6875 | 3 / 20 | 1.32 ms |
| Dense-Only (`all-MiniLM-L6-v2` + Chroma) | 55.00% | 45.00% | 0.4667 | 9 / 20 | 16.68 ms |
| Static Hybrid (BM25 + Dense, 0.5 / 0.5) | 60.00% | 40.00% | 0.4833 | 8 / 20 | 21.60 ms |
| **Adaptive Hybrid + FlashRank Rerank** | **80.00%** | **45.00%** | **0.5542** | **4 / 20** | 117.94 ms |

**Key Takeaways & Honest Error Analysis:**
- **Dense-Only** (`all-MiniLM-L6-v2`) struggles on exact HTTP section IDs (`15.4.9`, `13.2.2`), status codes (`308`), and paper table figures (`44.5`, `400M`), missing **9/20** queries.
- **BM25-Only** achieves strong recall (`85.00%`) on exact RFC/technical identifiers, but misses semantic questions where query phrasing differs from text (e.g., `"How does DPR compute document retrieval probabilities using BERT encoders?"`).
- **Adaptive Hybrid + FlashRank** cuts misses by more than half vs. Dense-Only (`9/20 -> 4/20`, raising Evidence Recall@4 from **55.00% to 80.00%** and MRR@4 from **0.4667 to 0.5542**), while remaining failures show where compact cross-encoders (`ms-marco-TinyBERT-L-2-v2`) occasionally down-rank raw numeric tables or section headers.

Reproduce this benchmark locally (downloads and caches public files into `.cache/benchmarks/`):
```bash
python -m src.evaluate --suite public --top-k 4 --output evaluation_report.json
```

Compare retrieval strategies on any custom PDF:
```bash
python -m src.evaluate --compare --pdf path/to/your_document.pdf --top-k 4 --output evaluation_report.json
```

### Automated Tests, Lint & End-to-End Pipeline Check

Run the automated test suite:
```bash
python -m pytest -v
```

Run Ruff linting and format verification:
```bash
ruff check .
ruff format --check .
```

Run the end-to-end grounded answer check (requires `GROQ_API_KEY` for live generation; `--output` writes JSON metrics):
```bash
python -m src.evaluate --pdf data/financial_report.pdf --output evaluation_report.json
```

---

## Project Layout

```text
.
├── .github/                  # Workflows (CI, CodeQL, Lint, Docker, Security Audit), Dependabot, Templates
├── .streamlit/               # Theme and server configuration
├── data/                     # Sample financial report and document storage
├── src/
│   ├── api.py                # FastAPI REST and SSE streaming server
│   ├── config.py             # Environment settings and runtime validation
│   ├── evaluate.py           # Citation accuracy, hit-rate, and overlap benchmarks
│   ├── ingest.py             # Multi-format loaders, PDF table parser, and chunker
│   ├── pipeline.py           # RAG orchestration, decomposition, caching, and streaming
│   ├── retriever.py          # Adaptive BM25 + Chroma ensemble and FlashRank reranker
│   └── security.py           # Prompt injection guardrails and error/key sanitization
├── tests/                    # Automated unit, security, API, and integration tests
├── app.py                    # Streamlit web application
├── CODE_OF_CONDUCT.md        # Contributor Covenant Code of Conduct
├── CONTRIBUTING.md           # Contribution guide and local verification workflow
├── Dockerfile                # Production multi-port container image
├── docker-compose.yml        # UI + API service composition
├── LICENSE                   # MIT License
├── pyproject.toml            # Project metadata, pytest, and Ruff configuration
├── requirements.txt          # Runtime dependencies
└── SECURITY.md               # Vulnerability disclosure policy
```

---

## Contributing, Security & License

- **Good First Issues:** Start quickly with newcomer-friendly tasks under [`good first issue`](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22).
- **Contributing:** Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) and abide by our [Code of Conduct](CODE_OF_CONDUCT.md).
- **Security:** Report vulnerabilities privately following [SECURITY.md](SECURITY.md).
- **License:** Released under the [MIT License](LICENSE).
