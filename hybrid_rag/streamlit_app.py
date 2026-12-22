import datetime
import hashlib
import html
import json
import logging
import os
import sys
import time
from pathlib import Path

# Workaround for ChromaDB requiring SQLite >= 3.35.0 on Linux (Streamlit Community Cloud)
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

# CPU Thread Optimization
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from dotenv import find_dotenv, load_dotenv


def _resolve_workspace_root() -> Path:
    cwd = Path.cwd()
    pkg_parent = Path(__file__).resolve().parent.parent
    if (cwd / "data").is_dir() or (cwd / ".env").is_file() or not (pkg_parent / "data").is_dir():
        return cwd
    return pkg_parent


BASE_DIR = _resolve_workspace_root()
_env_file = BASE_DIR / ".env"
if _env_file.exists():
    load_dotenv(dotenv_path=_env_file, override=True)
else:
    load_dotenv(find_dotenv(), override=True)

import streamlit as st

from src.config import settings
from src.ingest import compute_file_hash
from src.pipeline import verify_answer_citations
from src.security import (
    SUPPORTED_UPLOAD_EXTENSIONS,
    check_prompt_security,
    sanitize_error_message,
    sanitize_upload_filename,
)


def resolve_api_key() -> str:
    """Resolves Groq API key strictly from the host environment / .env file or Streamlit secrets."""
    if settings.GROQ_API_KEY and settings.GROQ_API_KEY.strip():
        return settings.GROQ_API_KEY.strip()
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        if hasattr(st, "secrets"):
            possible_keys = [
                "GROQ_API_KEY",
                "groq_api_key",
                "Groq_Api_Key",
                "GROQ_KEY",
                "groq_key",
                "API_KEY",
                "api_key",
            ]
            for k in possible_keys:
                try:
                    if k in st.secrets and str(st.secrets[k]).strip():
                        return str(st.secrets[k]).strip()
                except Exception:
                    pass

            for sec_name in st.secrets:
                try:
                    sec = st.secrets[sec_name]
                    if hasattr(sec, "get") or isinstance(sec, dict):
                        for k in possible_keys:
                            if k in sec and str(sec[k]).strip():
                                return str(sec[k]).strip()
                except Exception:
                    pass
    except Exception:
        pass

    return ""


def _render_telemetry_chips(telemetry: dict) -> None:
    latency = telemetry.get("latency_s", 0.0)
    cache_label = telemetry.get("cache", "Miss")
    chunks_count = telemetry.get("chunks", 0)
    dense_w = telemetry.get("dense_weight", settings.DENSE_WEIGHT)
    sparse_w = telemetry.get("sparse_weight", settings.SPARSE_WEIGHT)
    mode = telemetry.get("mode", "Adaptive")
    sub_q = telemetry.get("sub_queries", 1)
    cit_status = telemetry.get("citation_status", "")
    cited_pages = telemetry.get("cited_pages", [])

    if cit_status == "verified" and cited_pages:
        pages_tag = ", ".join(f"P{p}" for p in cited_pages)
        cit_html = f'<span class="tel-chip tel-chip-accent">Citations: Verified ({html.escape(pages_tag)})</span>'
    elif cit_status == "unverified":
        cit_html = '<span class="tel-chip">Citations: Unverified</span>'
    elif cit_status == "uncited":
        cit_html = '<span class="tel-chip">Citations: None</span>'
    else:
        cit_html = ""

    cache_cls = "tel-chip tel-chip-accent" if "Hit" in cache_label else "tel-chip"
    st.markdown(
        f"""
        <div class="telemetry-bar">
            <span class="tel-chip">Latency {latency:.2f}s</span>
            <span class="{cache_cls}">Cache: {html.escape(str(cache_label))}</span>
            <span class="tel-chip">Evidence Chunks: {chunks_count}</span>
            <span class="tel-chip">{html.escape(mode)} ({dense_w:.1f} Dense / {sparse_w:.1f} Sparse)</span>
            <span class="tel-chip">Sub-queries: {sub_q}</span>
            {cit_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_chunk_cards(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Source Evidence & FlashRank Scores ({len(sources)} chunks)"):
        for idx, src in enumerate(sources, 1):
            fname = html.escape(str(src.get("file", "Document")))
            page = html.escape(str(src.get("page", "N/A")))
            score = html.escape(str(src.get("score", "N/A")))
            raw_text = str(src.get("text", ""))
            excerpt = raw_text[:480] + "..." if len(raw_text) > 480 else raw_text
            safe_excerpt = html.escape(excerpt)
            st.markdown(
                f"""
                <div class="chunk-card">
                    <div class="chunk-header">
                        <span>Chunk #{idx} | {fname} | Page {page}</span>
                        <span class="chunk-score">Score: {score}</span>
                    </div>
                    <div class="chunk-body">{safe_excerpt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


@st.cache_resource
def get_daily_usage_tracker():
    return {"date": str(datetime.date.today()), "count": 0}


@st.cache_resource(show_spinner="Indexing workspace and loading FlashRank cross-encoder...")
def get_pipeline(paths: tuple[str, ...], content_hash: str):
    from src.pipeline import RAGPipeline

    return RAGPipeline(list(paths))


def main() -> None:
    st.set_page_config(
        page_title="Hybrid RAG Engine",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # --- Custom SaaS UI Styling (Zero Emojis, Clean Slate/Indigo Palette) ---
    st.markdown(
        """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1120px;
    }

    /* Sidebar Polish */
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem;
    }

    /* Brand Header */
    .brand-box {
        padding: 0.25rem 0 0.75rem 0;
        border-bottom: 1px solid rgba(148, 163, 184, 0.14);
        margin-bottom: 1rem;
    }
    .brand-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .brand-subtitle {
        font-size: 0.78rem;
        color: #94A3B8;
        margin: 0.2rem 0 0 0;
    }

    /* Status Pill Cards */
    .status-card {
        background: rgba(30, 41, 59, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
        margin-bottom: 0.75rem;
    }
    .status-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.35rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
    }
    .pill-online {
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    .pill-offline {
        background: rgba(239, 68, 68, 0.14);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    .dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        display: inline-block;
    }
    .dot-online { background-color: #10B981; }
    .dot-offline { background-color: #EF4444; }
    .meta-line {
        font-size: 0.76rem;
        color: #94A3B8;
        margin: 0.2rem 0 0 0;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Main Hero Header */
    .hero-title {
        font-size: 1.95rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: #F8FAFC;
        margin: 0 0 0.3rem 0;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #94A3B8;
        margin: 0 0 0.85rem 0;
        line-height: 1.5;
    }
    .stack-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 1.15rem;
    }
    .stack-badge {
        font-size: 0.74rem;
        font-weight: 500;
        color: #CBD5E1;
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 6px;
        padding: 0.22rem 0.55rem;
    }

    /* KPI Metric Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.75rem;
        margin-bottom: 1.25rem;
    }
    @media (max-width: 820px) {
        .kpi-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    .kpi-card {
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.72) 0%, rgba(17, 24, 39, 0.82) 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.15rem;
        font-weight: 600;
        color: #F8FAFC;
        word-break: break-word;
        line-height: 1.3;
    }
    .kpi-hint {
        font-size: 0.73rem;
        color: #64748B;
        margin-top: 0.25rem;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Welcome Card */
    .welcome-box {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(99, 102, 241, 0.28);
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin: 0.5rem 0 1rem 0;
    }
    .welcome-title {
        font-size: 1rem;
        font-weight: 600;
        color: #E2E8F0;
        margin: 0 0 0.35rem 0;
    }
    .welcome-desc {
        font-size: 0.86rem;
        color: #94A3B8;
        margin: 0;
        line-height: 1.5;
    }

    /* Telemetry Chips */
    .telemetry-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.65rem;
        margin-bottom: 0.35rem;
    }
    .tel-chip {
        font-size: 0.72rem;
        font-family: 'JetBrains Mono', monospace;
        color: #94A3B8;
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 6px;
        padding: 0.18rem 0.5rem;
    }
    .tel-chip-accent {
        color: #A5B4FC;
        border-color: rgba(99, 102, 241, 0.32);
        background: rgba(99, 102, 241, 0.12);
    }

    /* Citation Chunk Cards */
    .chunk-card {
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-left: 3px solid #6366F1;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.6rem;
    }
    .chunk-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-bottom: 0.4rem;
        font-size: 0.78rem;
        font-weight: 600;
        color: #E2E8F0;
    }
    .chunk-score {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #A5B4FC;
        background: rgba(99, 102, 241, 0.15);
        padding: 0.12rem 0.45rem;
        border-radius: 999px;
    }
    .chunk-body {
        font-size: 0.82rem;
        color: #CBD5E1;
        line-height: 1.5;
        white-space: pre-wrap;
    }

    /* Chat Message Polish */
    div[data-testid="stChatMessage"] {
        background: rgba(17, 24, 39, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.75rem;
    }

    /* Button Polish */
    .stButton > button {
        border-radius: 8px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        font-size: 0.84rem;
        font-weight: 500;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }
    .stButton > button:hover {
        border-color: #6366F1;
    }
    </style>
    """,
        unsafe_allow_html=True,
    )

    # Synchronize active API key and provider configuration
    active_key = resolve_api_key()
    if active_key:
        settings.GROQ_API_KEY = active_key
        os.environ["GROQ_API_KEY"] = active_key
    provider_ready = settings.is_provider_configured()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logger = logging.getLogger(__name__)

    usage_tracker = get_daily_usage_tracker()
    today_str = str(datetime.date.today())
    if usage_tracker.get("date") != today_str:
        usage_tracker["date"] = today_str
        usage_tracker["count"] = 0

    # --- Sidebar Configuration ---
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <p class="brand-title">Hybrid RAG Studio</p>
                <p class="brand-subtitle">v1.4.2 | MIT Open Source</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        remaining_daily = max(0, settings.DAILY_GLOBAL_QUERY_LIMIT - usage_tracker["count"])
        quota_ratio = (
            min(1.0, remaining_daily / settings.DAILY_GLOBAL_QUERY_LIMIT) if settings.DAILY_GLOBAL_QUERY_LIMIT else 0.0
        )

        if provider_ready:
            st.markdown(
                f"""
                <div class="status-card">
                    <div class="status-row">
                        <span style="font-size:0.78rem;font-weight:600;color:#CBD5E1;">Inference Engine</span>
                        <span class="status-pill pill-online"><span class="dot dot-online"></span>Connected</span>
                    </div>
                    <p class="meta-line">Provider: {html.escape(settings.LLM_PROVIDER.upper())} | {html.escape(settings.active_model_name)}</p>
                    <p class="meta-line">Daily Quota: {remaining_daily}/{settings.DAILY_GLOBAL_QUERY_LIMIT} remaining</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(quota_ratio)
        else:
            missing_hint = (
                "Configure GROQ_API_KEY in .env or Streamlit Secrets."
                if settings.LLM_PROVIDER == "groq"
                else "Configure LLM_BASE_URL in .env for your OpenAI-compatible server."
            )
            st.markdown(
                f"""
                <div class="status-card">
                    <div class="status-row">
                        <span style="font-size:0.78rem;font-weight:600;color:#CBD5E1;">Inference Engine</span>
                        <span class="status-pill pill-offline"><span class="dot dot-offline"></span>Config Missing</span>
                    </div>
                    <p class="meta-line">{html.escape(missing_hint)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("Document Source")
        allowed_exts = sorted(SUPPORTED_UPLOAD_EXTENSIONS)
        allowed_ext_labels = ", ".join(allowed_exts)
        uploaded_files = st.file_uploader(
            f"Upload documents ({allowed_ext_labels})",
            type=[ext.lstrip(".") for ext in allowed_exts],
            accept_multiple_files=True,
            help="Upload one or multiple files. Collections are isolated per workspace via SHA-256 content hashes.",
        )

        data_dir = BASE_DIR / "data"
        available_library_files = (
            sorted(
                f.name for f in data_dir.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_UPLOAD_EXTENSIONS
            )
            if data_dir.is_dir()
            else []
        )
        default_selection = (
            ["financial_report.pdf"]
            if "financial_report.pdf" in available_library_files
            else available_library_files[:1]
        )
        selected_library_files = st.multiselect(
            "Or select from data/ library",
            options=available_library_files,
            default=default_selection,
            help="Combine multiple library documents for cross-document Q&A.",
        )

        doc_paths: tuple[str, ...] = ()
        doc_hash = ""
        active_doc_name = ""

        max_ui_upload_bytes = 50 * 1024 * 1024
        if uploaded_files:
            data_dir.mkdir(parents=True, exist_ok=True)
            resolved_paths = []
            names = []
            hashes = []
            for uf in uploaded_files:
                raw_bytes = uf.getbuffer()
                if len(raw_bytes) == 0:
                    st.error(f"Skipped empty file: {uf.name}")
                    continue
                if len(raw_bytes) > max_ui_upload_bytes:
                    st.error(f"Skipped oversized file (>50 MB): {uf.name}")
                    continue
                try:
                    safe_name = sanitize_upload_filename(uf.name, SUPPORTED_UPLOAD_EXTENSIONS)
                except ValueError as exc:
                    st.error(f"Invalid upload '{uf.name}': {exc}")
                    continue
                target_file = data_dir / safe_name
                if os.path.commonpath([str(data_dir.resolve()), str(target_file.resolve())]) != str(data_dir.resolve()):
                    st.error(f"Rejected unsafe destination for file: {uf.name}")
                    continue
                with open(target_file, "wb") as f:
                    f.write(raw_bytes)
                resolved_paths.append(str(target_file))
                names.append(safe_name)
                hashes.append(compute_file_hash(str(target_file)))
            if resolved_paths:
                doc_paths = tuple(resolved_paths)
                doc_hash = (
                    hashlib.sha256("|".join(sorted(hashes)).encode("utf-8")).hexdigest()[:16]
                    if len(hashes) > 1
                    else hashes[0]
                )
                active_doc_name = (
                    names[0]
                    if len(names) == 1
                    else f"{len(names)} files ({', '.join(names[:2])}{'...' if len(names) > 2 else ''})"
                )
                st.session_state["active_doc_name"] = active_doc_name
        elif selected_library_files:
            resolved_paths = []
            hashes = []
            for fname in selected_library_files:
                candidate = data_dir / Path(fname).name
                if candidate.is_file():
                    resolved_paths.append(str(candidate))
                    hashes.append(compute_file_hash(str(candidate)))
            if resolved_paths:
                doc_paths = tuple(resolved_paths)
                doc_hash = (
                    hashlib.sha256("|".join(sorted(hashes)).encode("utf-8")).hexdigest()[:16]
                    if len(hashes) > 1
                    else hashes[0]
                )
                active_doc_name = (
                    selected_library_files[0]
                    if len(selected_library_files) == 1
                    else f"{len(selected_library_files)} files ({', '.join(selected_library_files[:2])}{'...' if len(selected_library_files) > 2 else ''})"
                )
                st.session_state["active_doc_name"] = active_doc_name

        if active_doc_name:
            st.markdown(
                f"""
                <div class="status-card" style="margin-top:0.5rem;">
                    <div class="status-row">
                        <span style="font-size:0.76rem;color:#94A3B8;">Indexed Workspace</span>
                        <span class="meta-line" style="margin:0;">{html.escape(doc_hash)}</span>
                    </div>
                    <p style="font-size:0.83rem;font-weight:600;color:#F8FAFC;margin:0.15rem 0 0 0;word-break:break-word;">
                        {html.escape(active_doc_name)}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        workspace_filenames = [Path(p).name for p in doc_paths]
        selected_doc_filters: list[str] = []
        if len(workspace_filenames) > 1:
            selected_doc_filters = st.multiselect(
                "Filter Query by Document(s)",
                options=workspace_filenames,
                default=[],
                help="Optionally restrict retrieval to specific files within the loaded multi-document workspace.",
            )

        compare_mode = False
        target_a_provider = settings.LLM_PROVIDER
        target_a_model = settings.active_model_name
        target_b_provider = "ollama"
        target_b_model = "llama3.2"
        target_b_url = settings.LLM_BASE_URL or "http://localhost:11434/v1"

        with st.expander("Side-by-Side Model Comparison", expanded=False):
            compare_mode = st.toggle(
                "Compare two providers/models per query",
                value=False,
                help="Retrieve evidence once and compare answers side-by-side (e.g., Groq vs. local Ollama).",
            )
            if compare_mode:
                target_a_provider = st.selectbox("Model A Provider", ["groq", "ollama", "openai_compatible"], index=0)
                target_a_model = st.text_input("Model A Name", value=settings.GROQ_MODEL)
                target_b_provider = st.selectbox("Model B Provider", ["ollama", "groq", "openai_compatible"], index=0)
                target_b_model = st.text_input("Model B Name", value="llama3.2")
                target_b_url = st.text_input("Model B Base URL (Ollama / OpenAI)", value=target_b_url)

        with st.expander("Retrieval & Model Settings", expanded=False):
            adaptive_retrieval = st.toggle(
                "Adaptive Hybrid Weights",
                value=settings.ENABLE_ADAPTIVE_RETRIEVAL,
                help="Dynamically tilts weights toward BM25 for numeric/table queries or toward dense vectors for conceptual questions.",
            )
            settings.ENABLE_ADAPTIVE_RETRIEVAL = adaptive_retrieval

            enable_cache = st.toggle(
                "Semantic Query Cache",
                value=settings.ENABLE_QUERY_CACHE,
                help="Caches repeated standalone questions in memory without consuming API quota.",
            )
            settings.ENABLE_QUERY_CACHE = enable_cache

            rerank_top_n = st.slider(
                "Rerank Top-N Chunks",
                min_value=1,
                max_value=10,
                value=settings.RERANK_TOP_N,
                help="Candidate chunks passed to FlashRank cross-encoder.",
            )
            score_threshold = st.slider(
                "Confidence Score Threshold",
                min_value=0.0,
                max_value=0.95,
                value=float(settings.SCORE_THRESHOLD),
                step=0.05,
                help="Minimum blended relevance score required before passing chunks to the LLM.",
            )
            temperature = st.slider(
                "LLM Temperature",
                min_value=0.0,
                max_value=1.0,
                value=settings.TEMPERATURE,
                step=0.05,
                help="Lower values yield more deterministic, grounded answers.",
            )
            settings.RERANK_TOP_N = rerank_top_n
            settings.SCORE_THRESHOLD = score_threshold
            settings.TEMPERATURE = temperature

        ws_key = doc_hash or "default"
        messages_by_doc = st.session_state.setdefault("messages_by_doc", {})
        if st.session_state.get("active_ws_key") != ws_key:
            st.session_state["active_ws_key"] = ws_key
            st.session_state["messages"] = messages_by_doc.get(ws_key, [])

        export_fmt = st.radio("Export Format", options=["Markdown", "JSON"], horizontal=True)
        col_exp, col_clr = st.columns(2)
        with col_exp:
            if st.session_state.get("messages"):
                if export_fmt == "Markdown":
                    export_payload = "# Conversation & Retrieval Audit Report\n\n"
                    export_payload += f"**Workspace:** {st.session_state.get('active_doc_name', 'Document')}\n"
                    export_payload += f"**Timestamp:** {datetime.datetime.now().isoformat()}\n\n---\n\n"
                    for msg in st.session_state.messages:
                        role = "User" if msg["role"] == "user" else "Assistant"
                        export_payload += f"### {role}\n{msg['content']}\n\n"
                        tel = msg.get("telemetry")
                        if isinstance(tel, dict):
                            export_payload += (
                                f"- **Telemetry:** Latency {tel.get('latency_s', 0.0):.2f}s | "
                                f"Cache: {tel.get('cache', 'Miss')} | "
                                f"Chunks: {tel.get('chunks', 0)} | "
                                f"Citations: {tel.get('citation_status', 'N/A')}\n"
                            )
                        srcs = msg.get("sources") or []
                        if srcs:
                            export_payload += "- **Retrieved Evidence:**\n"
                            for s_idx, src in enumerate(srcs, 1):
                                excerpt = str(src.get("text", "")).replace("\n", " ")[:240]
                                export_payload += (
                                    f"  - Chunk #{s_idx} (`{src.get('file', 'Document')}`, "
                                    f"Page {src.get('page', 'N/A')}, Score {src.get('score', 'N/A')}): {excerpt}\n"
                                )
                            export_payload += "\n"
                    export_ext, export_mime = "md", "text/markdown"
                else:
                    export_payload = json.dumps(
                        {
                            "workspace": st.session_state.get("active_doc_name", "Document"),
                            "timestamp": datetime.datetime.now().isoformat(),
                            "messages": st.session_state.messages,
                        },
                        indent=2,
                    )
                    export_ext, export_mime = "json", "application/json"

                st.download_button(
                    f"Export (.{export_ext})",
                    data=export_payload,
                    file_name=f"rag_audit_{datetime.date.today()}.{export_ext}",
                    mime=export_mime,
                    use_container_width=True,
                )
            else:
                st.button("Export", disabled=True, use_container_width=True)

        with col_clr:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                messages_by_doc[ws_key] = []
                st.session_state.last_query_text = ""
                st.session_state.last_query_time = 0.0
                st.rerun()

        st.caption(
            "[GitHub Repository](https://github.com/ShashankS1011/advanced-hybrid-rag) | "
            "[Good First Issues](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22)"
        )

    # --- Top Hero Bar ---
    head_left, head_right = st.columns([5, 1.4], vertical_alignment="center")
    with head_left:
        st.markdown(
            """
            <h1 class="hero-title">Advanced Hybrid RAG Engine</h1>
            <p class="hero-sub">
                Explainable document Q&amp;A combining BM25 keyword retrieval, isolated ChromaDB vector search,
                FlashRank cross-encoder reranking, and grounded Groq streaming.
            </p>
            <div class="stack-badges">
                <span class="stack-badge">PyMuPDF Tables + Multi-Format</span>
                <span class="stack-badge">BM25 + ChromaDB</span>
                <span class="stack-badge">FlashRank TinyBERT</span>
                <span class="stack-badge">Prompt Security Guardrails</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with head_right:
        with st.popover("About & Stack", use_container_width=True):
            st.markdown("**Architecture Pipeline**")
            st.markdown(
                """
                1. **Ingestion:** Extracts PDFs with layout tables plus `.txt`, `.md`, `.csv`, and `.tsv` using SHA-256 collection isolation.
                2. **Adaptive Retrieval:** Shifts BM25 vs. dense vector weights automatically based on numeric vs. conceptual query intent.
                3. **Cross-Encoder Reranking:** Rescores candidates via FlashRank `ms-marco-TinyBERT-L-2-v2`.
                4. **Security Guardrails:** Enforces injection filters, request cooldowns, session/daily quotas, and credential redaction.
                """
            )
            st.markdown(
                "[Repository](https://github.com/ShashankS1011/advanced-hybrid-rag) | "
                "[Contributing](https://github.com/ShashankS1011/advanced-hybrid-rag/blob/main/CONTRIBUTING.md) | "
                "[Security Policy](https://github.com/ShashankS1011/advanced-hybrid-rag/blob/main/SECURITY.md)"
            )

    if not provider_ready:
        st.warning(
            "LLM Provider Configuration Required: Configure GROQ_API_KEY in .env or Streamlit Cloud Secrets "
            "(or set LLM_PROVIDER=ollama / openai_compatible with LLM_BASE_URL) to activate document querying."
        )
    elif doc_paths and all(os.path.exists(p) for p in doc_paths):
        try:
            pipeline = get_pipeline(doc_paths, doc_hash)
            doc_pages = pipeline.metrics.get("document_pages", 1)
            doc_chunks = pipeline.metrics.get("chunks_created", 1)
            ext_badge = (
                Path(doc_paths[0]).suffix.upper().lstrip(".") if len(doc_paths) == 1 else f"{len(doc_paths)} FILES"
            )
            adaptive_mode = "Adaptive" if settings.ENABLE_ADAPTIVE_RETRIEVAL else "Static"

            st.markdown(
                f"""
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-label">Active Document</div>
                        <div class="kpi-value">{html.escape(active_doc_name)}</div>
                        <div class="kpi-hint">{html.escape(ext_badge)} | ID {html.escape(doc_hash[:8])}</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Indexed Corpus</div>
                        <div class="kpi-value">{doc_pages} Pages / {doc_chunks} Chunks</div>
                        <div class="kpi-hint">all-MiniLM-L6-v2 + BM25</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Reranking Policy</div>
                        <div class="kpi-value">Top-{settings.RERANK_TOP_N} ({html.escape(adaptive_mode)})</div>
                        <div class="kpi-hint">ms-marco-TinyBERT-L-2-v2</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Session Quota</div>
                        <div class="kpi-value">{st.session_state.get("session_queries", 0)} / {settings.MAX_SESSION_QUERIES} Used</div>
                        <div class="kpi-hint">Temp {settings.TEMPERATURE:.2f} | Cache {"On" if settings.ENABLE_QUERY_CACHE else "Off"}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if "messages" not in st.session_state:
                st.session_state.messages = []

            # Welcome Card & Quick Prompts when chat is empty
            if not st.session_state.messages:
                st.markdown(
                    f"""
                    <div class="welcome-box">
                        <p class="welcome-title">Ready to query {html.escape(active_doc_name)}</p>
                        <p class="welcome-desc">
                            Ask a question below or pick a starter prompt. Answers include page-level citations
                            and expandable FlashRank evidence chunks.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if active_doc_name == "financial_report.pdf":
                qcol1, qcol2, qcol3 = st.columns(3)
                with qcol1:
                    if st.button("Q4 2025 Net Revenue", use_container_width=True):
                        st.session_state["pending_query"] = (
                            "What was the total revenue recorded by Acme Corporation in Q4 2025?"
                        )
                with qcol2:
                    if st.button("Operating Expenses & EBITDA", use_container_width=True):
                        st.session_state["pending_query"] = (
                            "What were the operating expenses, EBITDA margin, and cash reserves in Q4 2025?"
                        )
                with qcol3:
                    if st.button("FY2026 Operational Risks", use_container_width=True):
                        st.session_state["pending_query"] = (
                            "What are the primary operational risks identified for FY2026?"
                        )

            for message in st.session_state.messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if isinstance(message.get("telemetry"), dict):
                        _render_telemetry_chips(message["telemetry"])
                    elif message.get("telemetry"):
                        st.caption(message["telemetry"])
                    if message.get("sources"):
                        _render_chunk_cards(message["sources"])

            user_query = None
            if st.session_state.get("pending_query"):
                user_query = st.session_state.pop("pending_query")
            else:
                chat_input_text = st.chat_input(f"Ask a question about {active_doc_name}...")
                if chat_input_text:
                    user_query = chat_input_text

            if user_query:
                if not provider_ready:
                    st.error(
                        "LLM provider is not configured in the host environment or Streamlit Secrets. "
                        "Configure GROQ_API_KEY or set LLM_PROVIDER=ollama / openai_compatible."
                    )
                    st.stop()

                sec_check = check_prompt_security(user_query, max_length=settings.MAX_QUERY_LENGTH)
                if not sec_check.is_safe:
                    st.error(sec_check.reason)
                    st.stop()

                now = time.time()
                last_time = st.session_state.get("last_query_time", 0.0)
                last_query = st.session_state.get("last_query_text", "")
                if last_query == user_query.strip() and (now - last_time) < 4.0:
                    st.warning(
                        "Duplicate query detected. Please wait a moment before re-submitting identical requests."
                    )
                    st.stop()

                if (now - last_time) < settings.RATE_LIMIT_SECONDS:
                    st.warning(
                        f"Rate limit active. Please wait {settings.RATE_LIMIT_SECONDS} seconds between requests."
                    )
                    st.stop()

                session_count = st.session_state.get("session_queries", 0)
                if session_count >= settings.MAX_SESSION_QUERIES:
                    st.error(
                        f"Session query limit reached ({settings.MAX_SESSION_QUERIES} queries). "
                        "Please refresh the browser tab to start a new session."
                    )
                    st.stop()

                if usage_tracker["count"] >= settings.DAILY_GLOBAL_QUERY_LIMIT:
                    st.error(
                        "Daily system query quota reached for this deployment. "
                        "Queries are paused until the daily quota resets."
                    )
                    st.stop()

                st.session_state.last_query_time = now
                st.session_state.last_query_text = user_query.strip()
                st.session_state.messages.append({"role": "user", "content": user_query})
                messages_by_doc[ws_key] = st.session_state.messages

                with st.chat_message("user"):
                    st.markdown(user_query)

                with st.chat_message("assistant"):
                    try:
                        prior_history = st.session_state.messages[:-1]
                        req_start = time.time()
                        if compare_mode:
                            compare_targets = [
                                {
                                    "label": f"A ({target_a_provider}: {target_a_model})",
                                    "provider": target_a_provider,
                                    "model": target_a_model,
                                },
                                {
                                    "label": f"B ({target_b_provider}: {target_b_model})",
                                    "provider": target_b_provider,
                                    "model": target_b_model,
                                    "base_url": target_b_url,
                                },
                            ]
                            with st.spinner("Retrieving evidence and querying both models side-by-side..."):
                                comp = pipeline.compare_models(
                                    user_query,
                                    compare_targets,
                                    prior_history,
                                    doc_filter=selected_doc_filters or None,
                                )
                            comp_sources = [
                                {
                                    "file": s.get("file", "Document"),
                                    "page": s.get("page", "N/A"),
                                    "score": f"{s['score']:.4f}" if isinstance(s.get("score"), (int, float)) else "N/A",
                                    "text": s.get("text", ""),
                                }
                                for s in comp.get("sources", [])
                            ]
                            cols = st.columns(len(comp["comparisons"]))
                            summary_parts = []
                            for col_obj, entry in zip(cols, comp["comparisons"]):
                                with col_obj:
                                    st.markdown(f"**{entry['label']}**")
                                    if entry.get("error"):
                                        st.error(sanitize_error_message(Exception(entry["error"])))
                                        summary_parts.append(f"**{entry['label']}**: Error")
                                    else:
                                        st.markdown(entry["answer"])
                                        st.caption(
                                            f"Latency: {entry['latency_ms']:.0f} ms | Citations: {entry['citation_verification'].get('status', 'n/a')}"
                                        )
                                        summary_parts.append(
                                            f"**{entry['label']}** ({entry['latency_ms']:.0f} ms):\n{entry['answer']}"
                                        )
                            _render_chunk_cards(comp_sources)
                            combined_md = "\n\n---\n\n".join(summary_parts)
                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": combined_md,
                                    "sources": comp_sources,
                                }
                            )
                            messages_by_doc[ws_key] = st.session_state.messages
                            usage_tracker["count"] += 1
                            st.session_state.session_queries = session_count + 1
                        else:
                            cached_res = (
                                None if selected_doc_filters else pipeline.get_cached_answer(user_query, prior_history)
                            )

                            if cached_res is not None:
                                full_answer = cached_res["answer"]
                                st.markdown(full_answer)
                                gen_elapsed = time.time() - req_start
                                sources_info = [
                                    {
                                        "file": s.get("file", "Document"),
                                        "page": s.get("page", "N/A"),
                                        "score": f"{s['score']:.4f}"
                                        if isinstance(s.get("score"), (int, float))
                                        else "N/A",
                                        "text": s.get("text", ""),
                                    }
                                    for s in cached_res.get("sources", [])
                                ]
                                cache_label = "Hit (Instant)"
                                retrieval_meta = getattr(pipeline, "last_retrieval_meta", {})
                            else:
                                with st.spinner("Retrieving candidates and reranking with FlashRank..."):
                                    docs = (
                                        pipeline.retrieve_chunks(
                                            user_query, prior_history, doc_filter=selected_doc_filters
                                        )
                                        if selected_doc_filters
                                        else pipeline.retrieve_chunks(user_query, prior_history)
                                    )

                                if not docs:
                                    no_results = "No relevant chunks were found for that question. Try rephrasing it or adjust retrieval settings."
                                    st.warning(no_results)
                                    st.session_state.messages.append({"role": "assistant", "content": no_results})
                                    messages_by_doc[ws_key] = st.session_state.messages
                                    st.stop()

                                sources_info = []
                                structured_sources = []
                                for doc in docs:
                                    file_name = doc.metadata.get("source_file", "Document")
                                    page_num = doc.metadata.get("page_number", "N/A")
                                    score = getattr(doc, "relevance_score", None)
                                    sources_info.append(
                                        {
                                            "file": file_name,
                                            "page": page_num,
                                            "score": f"{score:.4f}" if isinstance(score, (int, float)) else "N/A",
                                            "text": doc.page_content,
                                        }
                                    )
                                    structured_sources.append(
                                        {
                                            "file": file_name,
                                            "page": page_num if isinstance(page_num, int) else 1,
                                            "score": score,
                                            "text": doc.page_content,
                                        }
                                    )

                                response_generator = pipeline.stream_answer(
                                    user_query,
                                    docs,
                                    prior_history,
                                )
                                full_answer = st.write_stream(response_generator)
                                gen_elapsed = time.time() - req_start

                                if not selected_doc_filters:
                                    pipeline.store_cached_answer(
                                        user_query,
                                        {
                                            "answer": str(full_answer).strip(),
                                            "sources": structured_sources,
                                            "retrieved_chunks": docs,
                                            "query": user_query,
                                            "cached": False,
                                        },
                                        prior_history,
                                    )
                                usage_tracker["count"] += 1
                                st.session_state.session_queries = session_count + 1
                                cache_label = "Miss" if not selected_doc_filters else "Filtered"
                                retrieval_meta = getattr(pipeline, "last_retrieval_meta", {})

                            pages = sorted({s["page"] for s in sources_info if s["page"] != "N/A"})
                            pages_str = ", ".join([f"Page {p}" for p in pages])
                            source_files = sorted({s["file"] for s in sources_info})
                            files_str = ", ".join([f"`{f}`" for f in source_files])
                            citation_footer = (
                                f"\n\n**Sources:** {files_str} ({pages_str})"
                                if sources_info
                                else "\n\n**Sources:** `Document` (N/A)"
                            )
                            st.markdown(citation_footer)

                            citation_check = verify_answer_citations(str(full_answer), sources_info)
                            telemetry_data = {
                                "latency_s": gen_elapsed,
                                "cache": cache_label,
                                "chunks": len(sources_info),
                                "dense_weight": retrieval_meta.get("dense_weight", settings.DENSE_WEIGHT),
                                "sparse_weight": retrieval_meta.get("sparse_weight", settings.SPARSE_WEIGHT),
                                "mode": "Adaptive" if settings.ENABLE_ADAPTIVE_RETRIEVAL else "Static",
                                "sub_queries": len(retrieval_meta.get("sub_queries", [user_query])),
                                "citation_status": citation_check["status"],
                                "cited_pages": citation_check["cited_pages"],
                            }
                            _render_telemetry_chips(telemetry_data)
                            _render_chunk_cards(sources_info)

                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": str(full_answer) + citation_footer,
                                    "sources": sources_info,
                                    "telemetry": telemetry_data,
                                }
                            )
                            messages_by_doc[ws_key] = st.session_state.messages
                    except Exception as exc:
                        logger.exception("Search or generation failed")
                        safe_error = sanitize_error_message(exc)
                        st.error(f"Search or generation failed: {safe_error}")
                        st.session_state.messages.append({"role": "assistant", "content": f"Error: {safe_error}"})
                        messages_by_doc[ws_key] = st.session_state.messages

        except Exception as exc:
            logger.exception("Error initializing the RAG pipeline")
            st.error(f"Error initializing the RAG pipeline: {sanitize_error_message(exc)}")
    elif not provider_ready:
        pass
    else:
        st.info("Please upload a supported document (.pdf, .txt, .md, .csv, .tsv) in the sidebar to begin.")


if __name__ == "__main__":
    main()
