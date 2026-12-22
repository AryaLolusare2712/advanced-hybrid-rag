# Contributing to Advanced Production Hybrid RAG Engine

Thank you for considering contributing to this open-source project. Contributions of bug fixes, feature enhancements, retrieval benchmarks, documentation improvements, and test coverage are all welcome.

New to the codebase? Read the [Start Here: Architecture Map & Contributor Roadmap](https://github.com/ShashankS1011/advanced-hybrid-rag/discussions/70) discussion thread and browse open [Good First Issues](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22+no%3Aassignee+-linked%3Apr).

---

## Development Setup

1. Fork the repository and clone your fork locally:
   ```bash
   git clone https://github.com/<your-username>/advanced-hybrid-rag.git
   cd advanced-hybrid-rag
   ```

2. Create and activate a Python 3.11+ virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows PowerShell: .\venv\Scripts\Activate.ps1
   ```

3. Install runtime and development dependencies:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   pip install ruff
   ```

4. Copy `.env.example` to `.env` and add your Groq API key (`GROQ_API_KEY`) for end-to-end manual testing (unit tests run offline with mocks).

---

## Quality Checks Before Submitting a PR

Run linting, formatting, and the full test suite before committing (or install `pre-commit` hooks via `pip install pre-commit && pre-commit install` using [`.pre-commit-config.yaml`](.pre-commit-config.yaml)):

```bash
ruff check .
ruff format --check .
python -m pytest -v
```

### Guidelines
- Follow the formatting and lint rules defined in `pyproject.toml` (120-character line limit, Python 3.11 target).
- Keep functions modular and add unit tests under `tests/` for any new logic or bug fixes.
- Do not commit secrets, `.env` files, or generated vector store artifacts (`chroma_db/`).
- Avoid adding emojis in source files, documentation, commit messages, or pull request descriptions.
- Preserve path-traversal checks (`CWE-22`) and credential sanitization (`src/security.py`) on any API or ingestion changes.

---

## Issue & Pull Request Workflow

1. Check open [Good First Issues](https://github.com/ShashankS1011/advanced-hybrid-rag/issues?q=is%3Aopen+label%3A%22good+first+issue%22+no%3Aassignee+-linked%3Apr) or review the [Architecture Map & Contributor Roadmap](https://github.com/ShashankS1011/advanced-hybrid-rag/discussions/70) before opening a new issue.
2. Comment on the issue you plan to work on and create a focused feature or fix branch from `main`.
3. Reference the tracking issue in your pull request description (e.g., `Fixes #<issue-number>`) and complete the pull request checklist.
4. Ensure all GitHub Actions checks (CI tests, Ruff lint/format, CodeQL, Docker build) pass before requesting review.

---

## Reporting Security Vulnerabilities

Please do not open public issues for security vulnerabilities. Follow the private disclosure instructions in [SECURITY.md](SECURITY.md).
