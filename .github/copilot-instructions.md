## Purpose
This project is a document Q&A system that must answer only from provided documents and always return sources. See the compliance rule in the top-level README.

## Big Picture
- **Data flow:** Documents in [data/docs/](data/docs/) -> chunking and embeddings via `src/build_index.py` (or `src/lc_build_index.py`) -> FAISS index saved to [data/index/faiss.index](data/index/faiss.index) with metadata [data/index/meta.json](data/index/meta.json).
- **Retrieval & ranking:** Embeddings using the model `sentence-transformers/all-MiniLM-L6-v2`, nearest-neighbors via FAISS, then a lightweight keyword rerank implemented in [src/search_rerank.py](src/search_rerank.py) or `src/qa_engine.py`.
- **Answering:** Evidence-driven snippet extraction implemented in `build_answer` (see [src/search_rerank.py](src/search_rerank.py) and [src/build_answer.py](src/build_answer.py)). If no procedural/evidence cues are found the system returns the explicit fallback: "Not found in documents. Please refine the question or provide more documents." (also enforced by README).
- **APIs / UIs:** Two FastAPI entry points exist: [app/main.py](app/main.py) (uses `app.service`) and [app/api.py](app/api.py) (uses `src.qa_engine`). Both expose `/health` and `/ask` but return slightly different `sources` shapes.

## Key implementation details & conventions
- **Chunking:** `src/build_index.py` uses paragraph-based splitting then packs into chunks with `max_len=900` and `overlap=120`.
- **Meta previews:** `meta.json` stores trimmed previews (PDF chunks truncated to 3000 chars, TXT to 500 chars). Expect meta text to be a preview, not full original chunk.
- **Keyword rerank weights:** `src/search_rerank.py` uses final = sim*0.75 + k*0.25; `src/qa_engine.py` uses sim*0.85 + k*0.15 — be careful when changing scoring as weights differ between modules.
- **Safety/compliance rule:** System must not hallucinate answers; any authoritative response must be backed by a source chunk. The canonical fallback text is in `src/search_rerank.py` / `src/qa_engine.py` and in top-level `README.md`.
- **Encoding / robustness:** `src/build_index.py::read_txt` handles Unicode errors and skips unreadable files; temp files beginning with `~$` are filtered out.
- **Index alternatives:** A LangChain-based index is available at [src/lc_build_index.py](src/lc_build_index.py) and saved to [data/lc_index/](data/lc_index/). Use these if integrating with LangChain retrieval layers.

## Developer workflows (commands)
- **Install deps:** `pip install -r requirements.txt`
- **Build FAISS index (original pipeline):** `python src/build_index.py` (puts outputs in `data/index/`).
- **Build LangChain FAISS index (alternative):** `python src/lc_build_index.py` (outputs `data/lc_index/`).
- **Quick CLI retrieval check:** `python src/search.py` (loads `data/index/`) or `python src/lc_search.py` for LangChain index.
- **Run API locally:** `uvicorn app.api:app --reload --host 0.0.0.0 --port 8000` (or `uvicorn app.main:app` — note the two modules use different service layers).

## Common pitfalls & tips
- **Double model loading:** `app/service.py` loads the SentenceTransformer at import time (module-level). `src/qa_engine.py` uses lazy `load_resources()` globals. When running multiple modules in the same process prefer `src/qa_engine.py`'s pattern to avoid heavy startup cost or duplicate downloads.
- **Source shape differences:** `app/service.ask_question` returns `List[str]` sources (simple `doc chunk N` strings). `app/api` returns structured `Source` objects ([app/schema_api.py](app/schema_api.py)). Keep API consumer expectations in sync when editing the endpoint.
- **Meta previews vs. evidence:** Because `meta.json` stores previews, the current pipeline may return snippet previews rather than full chunk text. If precise offsets/full chunk text are required, update `src/build_index.py` to persist full chunk contents (and adjust `build_answer` usage).

## Files to inspect first
- **Indexing & chunking:** [src/build_index.py](src/build_index.py)
- **Retrieval & rerank:** [src/search_rerank.py](src/search_rerank.py), [src/search.py](src/search.py)
- **QA engine (lazy loads + structured sources):** [src/qa_engine.py](src/qa_engine.py)
- **API endpoints:** [app/api.py](app/api.py), [app/main.py](app/main.py)
- **LangChain alternative:** [src/lc_build_index.py](src/lc_build_index.py), [src/lc_search.py](src/lc_search.py)

## When editing or extending
- Preserve the evidence-first rule: any change to `build_answer` or ranking must not weaken the requirement to return a verifiable source. Tests (manual CLI runs) should confirm that unsupported/hallucinated answers still produce the canonical fallback.
- If adding persistent storage for full chunks, update `meta.json` format and adjust all callers that read `meta` (see `src/search_rerank.py` and `src/qa_engine.py`).

---
If any section is unclear or you want more detail (example requests, test harness, or a suggested refactor to deduplicate the two API modules), tell me which part to expand. I can iterate on this file.
