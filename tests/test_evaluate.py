import json
from unittest.mock import MagicMock

from langchain_core.documents import Document

from src.evaluate import (
    EvaluationReport,
    compute_citation_score,
    compute_token_overlap,
    evaluate_rag_pipeline,
)
from src.evaluate import (
    main as eval_main,
)
from src.pipeline import RAGPipeline


def test_evaluate_empty_test_cases():
    pipe = object.__new__(RAGPipeline)
    report = evaluate_rag_pipeline(pipe, [], use_ragas=False)
    assert isinstance(report, EvaluationReport)
    assert report.total_samples == 0
    assert report.citation_accuracy == 0.0
    assert report.context_coverage == 0.0


def test_evaluate_handles_missing_ragas_gracefully(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _mock_import(name, *args, **kwargs):
        if name in ("ragas", "datasets"):
            raise ImportError(f"No module named '{name}'")
        return real_import(name, *args, **kwargs)

    pipe = object.__new__(RAGPipeline)
    pipe.retrieve_chunks = MagicMock(
        return_value=[Document(page_content="Revenue was $12.5M.", metadata={"page_number": 1, "source_file": "f.pdf"})]
    )
    pipe.stream_answer = MagicMock(return_value=iter(["Revenue was $12.5M [Page 1]."]))

    monkeypatch.setattr(builtins, "__import__", _mock_import)
    report = evaluate_rag_pipeline(
        pipe,
        [{"question": "What was revenue?", "ground_truth": "Revenue was $12.5M."}],
        use_ragas=True,
    )
    assert report.metrics.get("ragas_status") == "skipped_missing_dependencies"
    assert report.citation_accuracy == 1.0


def test_evaluate_cli_compare_writes_json(tmp_path, monkeypatch):
    out_file = tmp_path / "bench.json"
    fake_result = {
        "document": "data/financial_report.pdf",
        "pages": 1,
        "chunks": 2,
        "top_k": 4,
        "queries": 1,
        "results": [
            {
                "strategy": "Dense-Only (Chroma)",
                "evidence_recall": 1.0,
                "page_hit_rate": 1.0,
                "mrr": 1.0,
                "avg_latency_ms": 5.0,
            }
        ],
    }
    monkeypatch.setattr("src.evaluate.compare_retrieval_strategies", lambda pdf, top_k=4: fake_result)
    monkeypatch.setattr(
        "sys.argv", ["src.evaluate", "--compare", "--pdf", "data/financial_report.pdf", "--output", str(out_file)]
    )

    eval_main()
    assert out_file.is_file()
    parsed = json.loads(out_file.read_text(encoding="utf-8"))
    assert parsed["document"] == "data/financial_report.pdf"
    assert len(parsed["results"]) == 1


def test_compute_citation_and_overlap_edge_cases():
    assert compute_citation_score("No page reference here", ["[Page 1 - doc.pdf]"]) == 0.0
    assert compute_token_overlap("", "") == 1.0
    assert compute_token_overlap("", "non empty") == 0.0


def test_cli_writes_nonfinite_metrics_as_null(tmp_path, monkeypatch):
    output = tmp_path / "evaluation_report.json"
    report = EvaluationReport(
        total_samples=1,
        citation_accuracy=0.5,
        context_coverage=1.0,
        lexical_similarity=0.0,
        metrics={"missing": float("nan"), "valid": 0.75},
        details=[{"scores": [float("inf"), float("-inf"), 0.0], "answer": "NaN"}],
    )
    monkeypatch.setattr("src.pipeline.RAGPipeline", lambda pdf: object())
    monkeypatch.setattr("src.evaluate.evaluate_rag_pipeline", lambda *args, **kwargs: report)
    monkeypatch.setattr("sys.argv", ["src.evaluate", "--output", str(output)])

    eval_main()

    parsed = json.loads(output.read_text(encoding="utf-8"))
    assert parsed["metrics"] == {"missing": None, "valid": 0.75}
    assert parsed["details"] == [{"scores": [None, None, 0.0], "answer": "NaN"}]
