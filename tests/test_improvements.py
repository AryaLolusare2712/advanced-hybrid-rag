from unittest.mock import MagicMock

from src.ingest import DocumentIngestor
from src.pipeline import QueryCache, RAGPipeline, decompose_query
from src.retriever import apply_query_retrieval_settings, compute_adaptive_weights


def test_load_text_document(tmp_path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Acme Corporation strategic goals for FY2026.", encoding="utf-8")

    ingestor = DocumentIngestor()
    docs = ingestor.load_document(str(txt_file))
    assert len(docs) == 1
    assert "strategic goals" in docs[0].page_content
    assert docs[0].metadata["source_file"] == "notes.txt"
    assert docs[0].metadata["format"] == "txt"


def test_load_csv_document(tmp_path):
    csv_file = tmp_path / "financials.csv"
    csv_file.write_text("Quarter,Revenue,EBITDA\nQ3 2025,$28.4M,$6.2M\nQ4 2025,$31.2M,$7.1M\n", encoding="utf-8")

    ingestor = DocumentIngestor()
    docs = ingestor.load_document(str(csv_file))
    assert len(docs) == 1
    assert "| Quarter | Revenue | EBITDA |" in docs[0].page_content
    assert "$31.2M" in docs[0].page_content
    assert docs[0].metadata["format"] == "csv"


def test_load_documents_multiple_files(tmp_path):
    f1 = tmp_path / "file1.txt"
    f1.write_text("Content 1", encoding="utf-8")
    f2 = tmp_path / "file2.txt"
    f2.write_text("Content 2", encoding="utf-8")

    ingestor = DocumentIngestor()
    docs = ingestor.load_documents([str(f1), str(f2)])
    assert len(docs) == 2


def test_compute_adaptive_weights_numeric():
    # Numeric / exact metrics query should tilt toward sparse (BM25)
    dense_w, sparse_w = compute_adaptive_weights("What was net revenue in Q4 2025 and total EBITDA of $3.1M?")
    assert sparse_w > dense_w
    assert sparse_w == 0.7
    assert dense_w == 0.3


def test_compute_adaptive_weights_conceptual():
    # Conceptual / explanatory query should tilt toward dense (vector)
    dense_w, sparse_w = compute_adaptive_weights(
        "Explain the high-level strategy, industry headwinds, and operational risks."
    )
    assert dense_w > sparse_w
    assert dense_w == 0.7
    assert sparse_w == 0.3


def test_compute_adaptive_weights_default():
    dense_w, sparse_w = compute_adaptive_weights("General document inquiry.")
    assert dense_w == 0.5
    assert sparse_w == 0.5


def test_query_cache():
    cache = QueryCache(max_size=2)
    doc_id = "doc123"

    sample_res = {"answer": "Net income is $5M", "sources": []}
    cache.set(doc_id, "What is net income?", sample_res)

    # Normalized lookup should match
    hit = cache.get(doc_id, "  what IS NET income?  ")
    assert hit is not None
    assert hit["answer"] == "Net income is $5M"

    # Non-existent query should miss
    assert cache.get(doc_id, "Different question") is None


def test_decompose_query():
    compound_query = "What was Q4 revenue? What were operating risks?"
    parts = decompose_query(compound_query)
    assert len(parts) == 2
    assert "What was Q4 revenue?" in parts[0]
    assert "What were operating risks?" in parts[1]

    single_query = "What was the total revenue?"
    assert decompose_query(single_query) == [single_query]


def test_apply_query_retrieval_settings_updates_ensemble_and_compressor():
    from langchain_core.documents import Document

    from src.retriever import BM25RetrieverAdapter, EnsembleRetriever

    docs = [Document(page_content="Acme Q4 revenue was $12.5M.")]
    bm25_a = BM25RetrieverAdapter(docs, k=2)
    bm25_b = BM25RetrieverAdapter(docs, k=2)
    ensemble = EnsembleRetriever(retrievers=[bm25_a, bm25_b], weights=[0.5, 0.5])

    mock_compressor = MagicMock()
    mock_compressor.top_n = 4
    wrapper = MagicMock()
    wrapper.base_retriever = ensemble
    wrapper.base_compressor = mock_compressor

    d_w, s_w = apply_query_retrieval_settings(wrapper, "What was Q4 2025 total revenue of $12.5M?")
    assert (d_w, s_w) == (0.3, 0.7)
    assert ensemble.weights == [0.3, 0.7]


def test_pipeline_scoped_cache_helper():
    pipeline = object.__new__(RAGPipeline)
    pipeline.doc_id = "doc_cache_test"
    pipeline.cache = QueryCache()

    payload = {"answer": "Cached $12.5M [Page 1].", "sources": [], "retrieved_chunks": [], "query": "Revenue?"}
    pipeline.store_cached_answer("Revenue?", payload)
    hit = pipeline.get_cached_answer("revenue?")
    assert hit is not None
    assert hit["cached"] is True
    assert hit["answer"] == "Cached $12.5M [Page 1]."


def test_score_retrieved_docs_metrics():
    from langchain_core.documents import Document

    from src.evaluate import _score_retrieved_docs

    docs = [
        Document(page_content="Unrelated intro chunk", metadata={"page_number": 1}),
        Document(page_content="Carbon emissions dropped to 420 vs 610.5", metadata={"page_number": 5}),
    ]
    ev_hit, pg_hit, rr = _score_retrieved_docs(docs, ["610.5", "420"], expected_page=5)
    assert ev_hit is True
    assert pg_hit is True
    assert rr == 0.5


def test_public_benchmark_corpora_definitions():
    from src.evaluate import PUBLIC_BENCHMARK_CORPORA

    assert "arxiv_2005_11401" in PUBLIC_BENCHMARK_CORPORA
    assert "rfc9110" in PUBLIC_BENCHMARK_CORPORA
    total_q = sum(len(spec["queries"]) for spec in PUBLIC_BENCHMARK_CORPORA.values())
    assert total_q == 20


def test_query_cache_lru_and_ttl():
    import time

    cache = QueryCache(max_size=2, ttl_seconds=0.05)
    cache.set("d1", "q1", {"answer": "a1"})
    cache.set("d1", "q2", {"answer": "a2"})
    assert cache.get("d1", "q1") == {"answer": "a1"}  # promotes q1 over q2
    cache.set("d1", "q3", {"answer": "a3"})  # should evict q2 (LRU)
    assert cache.get("d1", "q2") is None
    assert cache.get("d1", "q1") == {"answer": "a1"}

    stats = cache.stats()
    assert stats["hits"] == 2
    assert stats["misses"] == 1

    time.sleep(0.08)
    assert cache.get("d1", "q1") is None  # expired via TTL


def test_bm25_preserves_compound_identifiers():
    from langchain_core.documents import Document

    from src.retriever import BM25RetrieverAdapter

    docs = [
        Document(page_content="Section 15.4.9 defines 308 Permanent Redirect semantics."),
        Document(page_content="Section 15 describes general rules for status 4 and 9."),
    ]
    bm25 = BM25RetrieverAdapter(docs, k=1)
    hits = bm25.invoke("Section 15.4.9")
    assert len(hits) == 1
    assert "15.4.9" in hits[0].page_content


def test_score_threshold_filters_low_confidence_chunks(monkeypatch):
    from langchain_core.documents import Document

    from src.config import settings

    high_doc = Document(page_content="High confidence evidence", metadata={"relevance_score": 0.85})
    low_doc = Document(page_content="Weak noisy chunk", metadata={"relevance_score": 0.15})

    pipe = object.__new__(RAGPipeline)
    mock_ret = MagicMock()
    mock_ret.invoke.return_value = [high_doc, low_doc]
    pipe.retriever = mock_ret

    monkeypatch.setattr(settings, "SCORE_THRESHOLD", 0.5)
    filtered = pipe.retrieve_chunks("revenue")
    assert len(filtered) == 1
    assert filtered[0].page_content == "High confidence evidence"


def test_hybrid_flashrank_retriever_blends_rrf_prior_and_ce_score():
    from langchain_core.documents import Document

    from src.retriever import HybridFlashrankRetriever

    d0 = Document(page_content="First ensemble candidate [15.4.9]", metadata={"page_number": 1})
    d1 = Document(page_content="Second candidate", metadata={"page_number": 2})

    mock_ensemble = MagicMock()
    mock_ensemble.invoke.return_value = [d0, d1]

    mock_ce = MagicMock()
    # Suppose cross-encoder gives d1 slightly higher score, while d0 was Rank #1 in RRF
    d0_ce = Document(page_content=d0.page_content, metadata={"page_number": 1, "relevance_score": 0.65})
    d1_ce = Document(page_content=d1.page_content, metadata={"page_number": 2, "relevance_score": 0.72})
    mock_ce.compress_documents.return_value = [d1_ce, d0_ce]

    ret = HybridFlashrankRetriever(base_retriever=mock_ensemble, base_compressor=mock_ce, top_n=2)
    out = ret.invoke("Section 15.4.9")
    assert len(out) == 2
    assert out[0].page_content == d0.page_content  # RRF prior boosts Rank #1 exact candidate above d1
    assert out[0].metadata["relevance_score"] > out[1].metadata["relevance_score"]
