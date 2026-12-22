from pathlib import Path
from unittest.mock import MagicMock

from hybrid_rag.ui_components import build_chunk_card_html, build_telemetry_html

_APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def test_ui_components_escape_html_and_render_quote_spans():
    card_html = build_chunk_card_html(
        1,
        {
            "file": "bad<script>.pdf",
            "page": 2,
            "score": "0.9500",
            "text": "Revenue rose to $12.5M <expected>.",
        },
        matched_quotes=["Revenue rose to $12.5M <expected>."],
    )
    assert "<script>" not in card_html
    assert "&lt;script&gt;.pdf" in card_html
    assert "Matched Span:" in card_html
    assert "Revenue rose to $12.5M" in card_html

    tel_html = build_telemetry_html(
        {
            "latency_s": 0.42,
            "cache": "Hit (Instant)",
            "chunks": 3,
            "dense_weight": 0.3,
            "sparse_weight": 0.7,
            "mode": "Adaptive",
            "sub_queries": 1,
            "citation_status": "verified",
            "cited_pages": [1, 2],
        }
    )
    assert "Hit (Instant)" in tel_html
    assert "Citations: Verified (P1, P2)" in tel_html


def test_streamlit_apptest_warning_when_unconfigured_and_kpi_when_ready(monkeypatch):
    from streamlit.testing.v1 import AppTest

    from src.config import settings

    # 1. Missing provider key shows configuration warning & hero title
    monkeypatch.setattr(settings, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("hybrid_rag.streamlit_app.resolve_api_key", lambda: "")

    at = AppTest.from_file(_APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    assert any("Advanced Hybrid RAG Engine" in md.value for md in at.markdown)
    assert any("LLM Provider Configuration Required" in w.value for w in at.warning)

    # 2. Mocked pipeline renders KPI cards & Clear Chat resets messages state
    fake_pipe = MagicMock()
    fake_pipe.metrics = {"document_pages": 3, "chunks_created": 7}
    fake_pipe.doc_id = "ui_test_doc"
    monkeypatch.setattr(settings, "GROQ_API_KEY", "gsk_test_ui_key_12345")
    monkeypatch.setattr("hybrid_rag.streamlit_app.resolve_api_key", lambda: "gsk_test_ui_key_12345")
    monkeypatch.setattr("hybrid_rag.streamlit_app.get_pipeline", lambda paths, h: fake_pipe)

    at_ready = AppTest.from_file(_APP_PATH, default_timeout=20)
    at_ready.session_state["messages"] = [{"role": "user", "content": "Hello"}]
    at_ready.run()
    assert not at_ready.exception
    assert any("Indexed Corpus" in md.value for md in at_ready.markdown)
    assert any("3 Pages / 7 Chunks" in md.value for md in at_ready.markdown)

    clear_buttons = [btn for btn in at_ready.sidebar.button if btn.label == "Clear Chat"]
    assert clear_buttons
    clear_buttons[0].click().run()
    assert at_ready.session_state["messages"] == []
