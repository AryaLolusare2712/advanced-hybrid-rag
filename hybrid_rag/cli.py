"""Command-line interface for Advanced Hybrid RAG Engine."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from hybrid_rag import __version__


def _resolve_streamlit_app(explicit_path: str | None = None) -> Path | None:
    if explicit_path:
        candidate = Path(explicit_path).expanduser().resolve()
        return candidate if candidate.is_file() else None
    for candidate in (
        Path(__file__).resolve().parent / "streamlit_app.py",
        Path.cwd() / "app.py",
        Path(__file__).resolve().parent.parent / "app.py",
    ):
        if candidate.is_file():
            return candidate
    return None


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print(
            'API dependencies are not installed. Run: pip install "advanced-hybrid-rag[api]"',
            file=sys.stderr,
        )
        return 1

    uvicorn.run(
        "src.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print(
            'UI dependencies are not installed. Run: pip install "advanced-hybrid-rag[ui]"',
            file=sys.stderr,
        )
        return 1

    app_path = _resolve_streamlit_app(args.app)
    if app_path is None:
        print(
            "Could not locate app.py. Run this command from the repository root or pass --app /path/to/app.py.",
            file=sys.stderr,
        )
        return 1

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        f"--server.port={args.port}",
        f"--server.address={args.address}",
    ]
    return subprocess.call(cmd)


def _cmd_query(args: argparse.Namespace) -> int:
    from src.config import settings
    from src.pipeline import RAGPipeline, verify_answer_citations

    if args.provider:
        settings.LLM_PROVIDER = args.provider.strip().lower()
    if args.model:
        if settings.LLM_PROVIDER == "groq":
            settings.GROQ_MODEL = args.model.strip()
        else:
            settings.LLM_MODEL = args.model.strip()

    doc_targets = [os.path.abspath(p) for p in args.documents]
    pipeline = RAGPipeline(doc_targets[0] if len(doc_targets) == 1 else doc_targets)
    doc_filter = args.filter_files if args.filter_files else None

    if doc_filter:
        docs = pipeline.retrieve_chunks(args.question, doc_filter=doc_filter)
        if not docs:
            payload = {
                "question": args.question,
                "answer": "I couldn't find relevant information in the supplied document.",
                "sources": [],
                "doc_id": pipeline.doc_id,
                "retrieval_meta": getattr(pipeline, "last_retrieval_meta", {}),
                "citation_verification": {"status": "no_citations", "cited_pages": [], "valid_pages": []},
            }
        else:
            answer = "".join(pipeline.stream_answer(args.question, docs)).strip()
            sources = [
                {
                    "file": d.metadata.get("source_file", "Document"),
                    "page": d.metadata.get("page_number", 1),
                    "score": getattr(d, "relevance_score", None),
                    "text": d.page_content,
                }
                for d in docs
            ]
            payload = {
                "question": args.question,
                "answer": answer,
                "sources": sources,
                "doc_id": pipeline.doc_id,
                "retrieval_meta": getattr(pipeline, "last_retrieval_meta", {}),
                "citation_verification": verify_answer_citations(answer, sources),
            }
    else:
        res = pipeline.generate_answer(args.question)
        sources = res.get("sources", [])
        payload = {
            "question": args.question,
            "answer": res.get("answer", ""),
            "sources": sources,
            "doc_id": pipeline.doc_id,
            "retrieval_meta": getattr(pipeline, "last_retrieval_meta", {}),
            "citation_verification": verify_answer_citations(res.get("answer", ""), sources),
        }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(payload["answer"])
        if payload["sources"]:
            cited = ", ".join(f"{s['file']}#p{s['page']}" for s in payload["sources"])
            print(f"\nSources: {cited}")
    return 0


def _cmd_eval(eval_args: Sequence[str]) -> int:
    from src.evaluate import main as eval_main

    saved_argv = sys.argv
    try:
        sys.argv = ["hybrid-rag-eval", *eval_args]
        eval_main()
    finally:
        sys.argv = saved_argv
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-rag",
        description="CLI for Advanced Hybrid RAG Engine (API server, Streamlit UI, document queries, and evaluation).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the FastAPI REST & SSE server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve_p.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    serve_p.set_defaults(handler=_cmd_serve)

    ui_p = sub.add_parser("ui", help="Launch the Streamlit interactive workbench")
    ui_p.add_argument("--address", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    ui_p.add_argument("--port", type=int, default=8501, help="Bind port (default: 8501)")
    ui_p.add_argument("--app", default=None, help="Optional path to app.py")
    ui_p.set_defaults(handler=_cmd_ui)

    query_p = sub.add_parser("query", help="Run a one-shot RAG query against local document(s)")
    query_p.add_argument("documents", nargs="+", help="One or more supported document paths")
    query_p.add_argument("-q", "--question", required=True, help="Question to answer")
    query_p.add_argument("--provider", choices=["groq", "ollama", "openai_compatible"], default=None)
    query_p.add_argument("--model", default=None, help="Optional model name override")
    query_p.add_argument(
        "--filter-file",
        dest="filter_files",
        action="append",
        default=[],
        help="Restrict retrieval to specific filename(s) or doc_id(s)",
    )
    query_p.add_argument("--json", action="store_true", help="Output structured JSON response")
    query_p.set_defaults(handler=_cmd_query)

    sub.add_parser("eval", help="Run retrieval & faithfulness evaluation (delegates to src.evaluate)")

    ver_p = sub.add_parser("version", help="Print installed version")
    ver_p.set_defaults(handler=lambda _args: (print(f"advanced-hybrid-rag {__version__}"), 0)[1])

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arg_list = list(sys.argv[1:] if argv is None else argv)
    if arg_list and arg_list[0] == "eval":
        return _cmd_eval(arg_list[1:])

    parser = build_parser()
    args = parser.parse_args(arg_list)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
