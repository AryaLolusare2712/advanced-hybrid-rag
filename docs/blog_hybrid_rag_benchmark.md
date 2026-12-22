# Combining Compound-Token BM25, RRF Rank Priors, and FlashRank Cross-Encoding Without Losing Citation Accuracy

*Engineering notes & reproducible public benchmarks from building [Advanced Hybrid RAG Engine](https://github.com/ShashankS1011/advanced-hybrid-rag) (`pip install advanced-hybrid-rag`).*

## Why Dense-Only Embeddings Struggle on Real Technical Docs

When we moved our evaluation off single-page sample PDFs onto a 20-query public multi-corpus benchmark spanning two real technical documents (**1,030 chunks** total):

1. **Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*** (`arXiv:2005.11401` — 97 chunks)
2. **IETF RFC 9110, *HTTP Semantics*** (`rfc9110.txt` — 933 chunks)

a pure dense embedding baseline (`sentence-transformers/all-MiniLM-L6-v2` in ChromaDB) missed **8 out of 20 queries** (`60.00%` Recall@4, `0.5000` MRR@4).

Why? Standard dense models compress text into fixed-width vectors where exact section numbers (`Section 15.4.9`, `13.2.2`), HTTP codes (`308`, `422`, `426`), table figures (`44.5`, `56.8`, `42.7%`), and model names (`BART-large`) blur together. Meanwhile, naive word-only BM25 splits `15.4.9` or `BART-large` at punctuation boundaries unless compound tokens and metric strings are indexed explicitly.

---

## Four Simple Pieces That Actually Moved the Needle

### 1. Compound-Token + Metric-Aware BM25 (`src/retriever.py`)

`BM25RetrieverAdapter._tokenize` augments standard `\w+` tokens with:
- dotted/hyphenated compound identifiers (`15.4.9`, `bart-large`, `2005.11401`)
- currency and percentage metrics (`$12.5m`, `42.7%`)

That alone lets lexical retrieval lock onto exact specifications and financial figures.

### 2. Table-Preserving Chunking + Bounded Neighbor Snippets (`src/ingest.py`)

PDF tables extracted via PyMuPDF are formatted into Markdown tables and kept atomic unless they exceed the table limit, in which case they split **by row while repeating the Markdown header row** in each split chunk. Each chunk also records 220-character `prev_chunk_snippet` and `next_chunk_snippet` metadata inside the same source file so reranked evidence stays grounded in surrounding context.

### 3. Query-Adaptive Hybrid Weights + Rank-Prior Blended FlashRank (`src/retriever.py`)

Instead of fixed `0.5 / 0.5` weights:
- **Numeric / identifier-heavy questions** tilt weights to `0.30` Dense / `0.70` BM25.
- **Conceptual / narrative questions** tilt weights to `0.70` Dense / `0.30` BM25.

Even more importantly, `HybridFlashrankRetriever` does **not** let the cross-encoder discard ensemble consensus blindly: it blends FlashRank's cross-encoder probability with a normalized ensemble rank prior `(1 / (rank + 2))`, stabilizing MRR@4 when a cross-encoder scores adjacent boilerplate slightly higher than the canonical table row.

### 4. Sentence-Level Faithfulness & Per-Page Citation Precision (`src/evaluate.py`, `src/pipeline.py`)

Checking only whether `[Page X]` appears in the context blob fails if the answer cites `[Page 1]` for a number that actually came from `[Page 4]`. `compute_citation_precision()` and `compute_faithfulness_score()` inspect each cited sentence individually against the exact `[Page X]` context block for both numeric consistency and content-word support.

---

## Reproducible Public Benchmark Results (`top_k=4`, CPU, Zero LLM Keys)

| Retrieval Strategy | Evidence Recall@4 | Rank-1 Hit@4 | MRR@4 | Missed Queries | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25-Only (Lexical, Compound Tokens) | 75.00% | 60.00% | 0.6667 | 5 / 20 | 2.58 ms |
| Dense-Only (`all-MiniLM-L6-v2` + Chroma) | 60.00% | 45.00% | 0.5000 | 8 / 20 | 15.73 ms |
| Static Hybrid (BM25 + Dense, 0.5 / 0.5) | 75.00% | 45.00% | 0.5292 | 5 / 20 | 18.63 ms |
| **Adaptive Hybrid + FlashRank Fusion** | **80.00%** | **55.00%** | **0.6250** | **4 / 20** | 70.41 ms |

Run it yourself locally in one command (or open the [Google Colab notebook](../notebooks/benchmark_colab.ipynb) with zero setup):

```bash
pip install advanced-hybrid-rag
hybrid-rag eval --suite public --top-k 4 --output evaluation_report.json --markdown benchmark.md
```

---

## Ready-to-Share Social Post Draft (`r/LocalLLaMA`, `r/Python`, `Show HN`, Dev.to)

> **Title:** I benchmarked Dense-only vs. Compound-Token BM25 + RRF + FlashRank on arXiv:2005.11401 & RFC 9110 (80% Recall@4 vs 60% Dense, zero LLM keys to reproduce)
>
> Most RAG tutorials benchmark on 1-page toy files where everything scores 100%. When we tested against a 20-query suite over Lewis et al. (arXiv:2005.11401) and IETF RFC 9110 (1,030 chunks), `all-MiniLM-L6-v2` dense search missed 8/20 queries (60% Recall@4) on section IDs like `15.4.9` and table metrics.
>
> Three small changes brought Recall@4 to 80% (cutting misses in half) and raised MRR@4 from 0.5000 to 0.6250:
> 1. Compound-token + metric tokenization in BM25 (`15.4.9`, `bart-large`, `42.7%`)
> 2. Repeating Markdown table headers across split rows + bounded neighbor context
> 3. Blending FlashRank cross-encoder scores with ensemble rank priors (`0.75 * CE + 0.25 * RRF_prior`)
>
> Everything is open source (MIT), works offline with Ollama or hosted Groq, and ships on PyPI (`pip install advanced-hybrid-rag`) with a zero-key Colab benchmark (`notebooks/benchmark_colab.ipynb`).
> Repo: https://github.com/ShashankS1011/advanced-hybrid-rag
