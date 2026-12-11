# ResearchPilot

ResearchPilot is an AI-powered research assistant and agentic Retrieval-Augmented Generation (RAG) engine built with FastAPI, SQLite, Sentence Transformers, Groq, Tavily, and React. It combines local multi-format document retrieval with optional live web search to decompose complex questions into subqueries, gather evidence through hybrid semantic and keyword retrieval, generate citation-grounded answers, verify claims against sources, and compile structured research reports.

---

## Key Features

- **Multi-Format Document Ingestion (`POST /documents/upload`)**: Accepts files up to 20 MB across 12 supported extensions (`.pdf`, `.txt`, `.md`, `.markdown`, `.xlsx`, `.csv`, `.docx`, `.pptx`, `.html`, `.htm`, `.json`, `.xml`), extracting text alongside structural metadata (`page_number` for PDFs and `source_location` such as page, sheet, CSV row, or slide).
- **Chunking & Dense Embeddings**: Splits extracted sections into overlapping character chunks (default `chunk_size=1000`, `overlap=150`), generates L2-normalized CPU embeddings with `sentence-transformers/all-MiniLM-L6-v2`, and persists vectors in SQLite. Supports re-chunking/re-embedding (`POST /documents/{document_id}/chunk`) and coordinated deletion of documents, their chunks, embeddings, and stored files (explicitly deleting related records in dependency order).
- **Hybrid Retrieval with Reciprocal Rank Fusion (RRF)**: Combines dense cosine similarity search (`numpy` dot product over normalized embeddings) with lexical `BM25Okapi` ranking (`rank-bm25`), fusing the top-20 candidates from each method via RRF ($k = 60$) to surface both paraphrased and exact-keyword evidence.
- **Research Planning & Iterative Retrieval**: Uses Groq (`temperature=0.0`, JSON mode) to decompose a question into 2–5 distinct subqueries, executes hybrid retrieval per subquery, deduplicates chunks by ID, and runs one bounded follow-up retrieval round (up to 3 unresolved queries) when a subquery yields no new evidence, capping final document evidence at 10 chunks.
- **Optional Web Research via Tavily**: When `include_web=true` and `WEB_RESEARCH_ENABLED=true` with a configured `TAVILY_API_KEY`, searches Tavily for up to 3 planned subqueries, deduplicates URLs, and merges web snippets into the evidence pool.
- **Evidence-Grounded Answer Generation**: Bounds prompt context to 6 sources (up to 1,800 characters per source and 9,000 total evidence characters), instructs the Groq LLM to treat retrieved text as untrusted data and cite claims inline with `[Source N]`, and retries transient rate-limit errors with bounded backoff.
- **Citation Validation & Claim Verification**: Validates `[Source N]` references with regex bounds checking (`citation_valid`, `cited_sources`, `invalid_sources`) and runs a secondary Groq verification pass (`verify_claims`) over up to 8 factual claims, classifying each as `supported`, `unsupported`, or `uncertain`.
- **Research Run Persistence & On-Demand Structured Reports**: Persists `ResearchRun` records (`pending` → atomic `in_progress` claim → `completed` / `failed`) to prevent duplicate concurrent execution (`409 Conflict`). Separately, structured reports (`title`, `executive_summary`, cited `sections`, `conclusion`, and `limitations`) are generated **on demand** from an existing question, answer, and sources via `POST /research/report`, rather than automatically for every research execution.
- **Interactive Workspace UI**: React + Vite single-page workspace featuring Research, Documents, and History views, dark/light themes, Markdown rendering with clickable superscript citation anchors, an inline evidence inspection view, structured report rendering, and a confirmation-guarded document deletion modal.

---

## Screenshots

No application screenshots are currently included in this repository.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend API** | Python 3.12, FastAPI, Uvicorn, Pydantic, Pydantic Settings |
| **Database & ORM** | SQLite, SQLAlchemy (`PRAGMA foreign_keys=ON`) |
| **LLM Inference** | Groq Python SDK (`groq`, default model `openai/gpt-oss-20b`) |
| **Embeddings & Retrieval** | `sentence-transformers` (`all-MiniLM-L6-v2` on CPU), `numpy`, `rank-bm25` (`BM25Okapi`), Reciprocal Rank Fusion |
| **Document Parsing** | `pypdf`, `python-docx`, `python-pptx`, `openpyxl`, `beautifulsoup4`, Python stdlib (`csv`, `json`, `xml.etree.ElementTree`) |
| **Web Search** | Tavily Search API via `httpx` |
| **Frontend** | React 19, Vite 8, `react-markdown`, `remark-gfm` |
| **Testing & Evaluation** | `pytest`, FastAPI `TestClient`, in-memory SQLite (`StaticPool`), custom Recall@K / MRR evaluation script |

---

## Architecture

1. **Frontend (`frontend/`)**: A React SPA served by Vite. In local development, Vite proxies requests from `/api/*` to the FastAPI backend at `http://127.0.0.1:8000` (stripping the `/api` prefix).
2. **Backend API (`backend/app/main.py`)**: Initializes SQLite tables and lightweight column checks on startup (`lifespan` → `init_db()`), exposing `/documents` and `/research` routers.
3. **Document Processing Pipeline**: Uploaded files are validated (extension and 20 MB limit), saved under `data/documents/`, parsed into text sections with location metadata, chunked, embedded with `all-MiniLM-L6-v2`, and stored across `documents`, `document_chunks`, and `chunk_embeddings`.
4. **Retrieval & Planning Pipeline**:
   - `research_planner.py` prompts Groq to produce 2–5 focused subqueries validated against `ResearchPlanResponse`.
   - `iterative_research.py` queries `retrieve_hybrid_relevant_chunks` for each subquery, fusing dense vector search and BM25 keyword search via RRF, followed by at most one follow-up round for retrieval gaps.
   - If web search is requested and enabled, `web_search.py` queries Tavily for up to 3 subqueries and appends deduplicated web sources.
5. **Generation & Verification Pipeline**:
   - `llm_service.py` prepares bounded evidence blocks (`[Source 1]`, `[Source 2]`, ...) and generates a Markdown answer using Groq.
   - `citation_validator.py` verifies `[Source N]` references against the provided source count.
   - `claim_verifier.py` performs a second Groq pass to assess up to 8 claims against the evidence (`supported`, `unsupported`, `uncertain`).
   - `report_generator.py` transforms a completed answer and its sources into a structured JSON report on demand.

```mermaid
flowchart TD
    UI["React + Vite Workspace (/api proxy)"] --> API["FastAPI Backend (backend/app/main.py)"]

    subgraph Ingestion["Document Ingestion Pipeline"]
        Upload["POST /documents/upload"] --> Extract["Text Extraction (PDF, DOCX, PPTX, XLSX, CSV, HTML, JSON, XML, MD, TXT)"]
        Extract --> Chunk["Sliding-Window Chunker (1000 chars, 150 overlap)"]
        Chunk --> Embed["all-MiniLM-L6-v2 Embeddings (CPU)"]
        Embed --> DB[("SQLite (researchpilot.db)")]
    end

    subgraph Research["Research & Verification Pipeline"]
        Ask["POST /research/ask or /research/{id}/execute"] --> Plan["Research Planner (Groq: 2-5 subqueries)"]
        Plan --> Hybrid["Hybrid Retrieval (Semantic Cosine + BM25 -> RRF)"]
        DB --> Hybrid
        Hybrid --> Iter["Iterative Gap Check (1 bounded follow-up round, max 10 chunks)"]
        Plan -->|"if include_web=true & enabled"| Web["Tavily Web Search (max 3 subqueries)"]
        Iter --> Bound["Evidence Bounding (max 6 sources / 9000 chars)"]
        Web --> Bound
        Bound --> Answer["Grounded Answer Generation (Groq)"]
        Answer --> Cite["Citation Validator ([Source N])"]
        Answer --> Verify["Claim Verifier (Groq, up to 8 claims)"]
        Answer -.->|"on demand"| Report["Structured Report Generator (POST /research/report)"]
    end

    API --> Upload
    API --> Ask
    API --> Report
```

---

## Project Structure

```text
ResearchPilot/
├── .env.example                               # Sample environment configuration
├── .gitignore
├── README.md
├── backend/
│   ├── requirements.txt                       # Pinned Python dependencies
│   ├── app/
│   │   ├── config.py                          # Pydantic Settings (.env)
│   │   ├── database.py                        # SQLAlchemy engine, SQLite FK pragma, init_db
│   │   ├── main.py                            # FastAPI app and router registration
│   │   ├── models.py                          # ResearchRun, Document, DocumentChunk, ChunkEmbedding
│   │   ├── schemas.py                         # Request/response Pydantic schemas
│   │   ├── routers/
│   │   │   ├── documents.py                   # /documents endpoints
│   │   │   └── research.py                    # /research endpoints & pipeline orchestration
│   │   └── services/
│   │       ├── chunker.py                     # Character chunking with overlap and metadata
│   │       ├── citation_validator.py          # [Source N] regex validation
│   │       ├── claim_verifier.py              # Secondary LLM claim verification
│   │       ├── document_pipeline.py           # Extract -> chunk -> store orchestration
│   │       ├── document_processor.py          # Multi-format text extractors
│   │       ├── embedding_service.py           # all-MiniLM-L6-v2 loader and inference
│   │       ├── embedding_storage.py           # Embedding persistence in SQLite
│   │       ├── hybrid_retrieval.py            # Reciprocal Rank Fusion (RRF)
│   │       ├── iterative_research.py          # Bounded multi-subquery + follow-up retrieval
│   │       ├── keyword_search.py              # BM25Okapi keyword ranking
│   │       ├── llm_service.py                 # Groq client, retry logic, grounded answering
│   │       ├── report_generator.py            # Structured JSON report generation
│   │       ├── research_planner.py            # Question -> subquery decomposition
│   │       ├── retrieval_service.py           # Semantic baseline & hybrid retrieval entrypoints
│   │       ├── vector_search.py               # Cosine similarity over stored embeddings
│   │       └── web_search.py                  # Tavily Search API integration
│   ├── evaluation/
│   │   ├── evaluation_corpus.json             # 8-passage offline retrieval evaluation set
│   │   └── retrieval_evaluation.py            # Recall@3 and MRR comparison script
│   └── tests/                                 # Pytest suite (17 test modules)
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.js                         # Dev proxy (/api -> http://127.0.0.1:8000)
    └── src/
        ├── App.jsx                            # Research, Documents, and History UI
        ├── App.css
        ├── MarkdownRenderer.jsx               # GFM Markdown & clickable [Source N] links
        ├── MarkdownRenderer.css
        ├── index.css
        └── main.jsx
```

*(Runtime directories `data/documents/` and `researchpilot.db` are created automatically at the repository root and ignored by Git.)*

---

## Installation and Setup

### Prerequisites

- **Python 3.12+**
- **`uv`** for Python environment and package management
- **Node.js and npm** for the React frontend
- **Groq API key** (required for planning, answer generation, claim verification, and report generation)
- **Tavily API key** (optional; required only when enabling live web research)

> **Platform Note:** WSL (Linux) is the recommended development environment. `backend/requirements.txt` reflects a Linux/WSL environment freeze that includes Linux-only packages (`uvloop==0.23.0`, `triton==3.9.0`) as well as pinned `cuda-*` and `nvidia-*` packages (e.g., `cuda-toolkit`, `nvidia-cuda-runtime`), although `embedding_service.py` executes `all-MiniLM-L6-v2` on CPU (`device="cpu"`). Installing natively on Windows outside WSL requires omitting or replacing Linux-only packages.

### 1. Clone the Repository

```bash
git clone https://github.com/yashwanth2277/ResearchPilot.git
cd ResearchPilot
```

### 2. Configure Environment Variables

An `.env.example` file is provided at the repository root. Copy it to `.env` and set your credentials:

```bash
cp .env.example .env
```

At minimum, set `GROQ_API_KEY` in `.env`. If you want to use web search from the UI (where the **"Include web research"** toggle defaults to enabled), also set `WEB_RESEARCH_ENABLED=true` and `TAVILY_API_KEY`; otherwise, toggle web research off in the UI before submitting a query.

### 3. Backend Setup & Startup (`uv`)

Run backend commands from the repository root so `.env`, `researchpilot.db`, and `data/documents/` resolve in the root directory:

```bash
uv venv --python 3.12
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
uv pip install -r backend/requirements.txt

uv run --active uvicorn app.main:app --app-dir backend
```

*(Note: `--reload` is intentionally omitted because the recommended WSL development environment has limited RAM.)*

The backend API will be available at `http://127.0.0.1:8000`.

### 4. Frontend Setup & Startup

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Vite serves the frontend locally (typically at `http://localhost:5173`) and proxies `/api` requests to `http://127.0.0.1:8000`.

---

## Environment Variables

Defined in `backend/app/config.py` using `pydantic-settings` (reading from `.env` at the working directory):

| Variable | Default | Required | Description |
| :--- | :--- | :--- | :--- |
| `APP_NAME` | `"ResearchPilot"` | No | FastAPI application title. |
| `ENVIRONMENT` | `"development"` | No | Application environment label. |
| `DATABASE_URL` | `"sqlite:///./researchpilot.db"` | No | SQLAlchemy database connection URL. |
| `GROQ_API_KEY` | `""` | Yes (for LLM features) | API key used by the Groq client for planning, answering, verification, and report generation. |
| `GROQ_MODEL` | `"openai/gpt-oss-20b"` | No | Groq model ID used across LLM services. |
| `TAVILY_API_KEY` | `""` | Only if web research enabled | Bearer token for the Tavily Search API. |
| `WEB_RESEARCH_ENABLED` | `False` | No | Enables live Tavily web search when `include_web=true` is passed. |
| `WEB_SEARCH_MAX_RESULTS` | `5` | No | Default maximum Tavily results per subquery (clamped to `1–20` at runtime). |

---

## API Documentation

Interactive Swagger UI documentation is available when the backend is running at:

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`

### Implemented Endpoints

#### Health
| Method | Path | Status | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | `200` | Returns service status (`{"message": "Welcome to ResearchPilot", "status": "running"}`). |

#### Documents (`/documents`)
| Method | Path | Status | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/documents/upload` | `201` | Upload a supported file (max 20 MB), extract text, chunk, and generate embeddings. |
| `GET` | `/documents/` | `200` | List uploaded documents ordered by `created_at` descending. |
| `GET` | `/documents/{document_id}` | `200` | Retrieve document metadata and full extracted text. |
| `DELETE` | `/documents/{document_id}` | `204` | Delete a document along with its chunks, embeddings, and stored file on disk. |
| `POST` | `/documents/{document_id}/chunk` | `200` | Re-chunk and regenerate embeddings for an existing document. |
| `GET` | `/documents/{document_id}/chunks` | `200` | List stored chunks for a document ordered by `chunk_index`. |

#### Research (`/research`)
| Method | Path | Status | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/research/` | `201` | Create a new `pending` research run with a `question`. |
| `GET` | `/research/` | `200` | List all research runs, newest first. |
| `GET` | `/research/{research_id}` | `200` | Retrieve a single research run by ID. |
| `POST` | `/research/plan` | `200` | Generate a 2–5 subquery research plan without executing retrieval or answering. |
| `POST` | `/research/ask` | `200` | Run planning, iterative hybrid retrieval, optional web search, grounded answering, citation validation, and claim verification synchronously (does not persist a `ResearchRun`). |
| `POST` | `/research/{research_id}/execute` | `200` | Atomically claim a `pending` run (`in_progress`), execute the research pipeline (`include_web`), and persist `answer` and `sources` (or `failed` state). Returns `409` if already claimed. |
| `POST` | `/research/report` | `200` | Generate a structured report (`title`, `executive_summary`, `sections`, `conclusion`, `limitations`) from a question, answer, and 1–10 sources. |

---

## Testing

### Backend Test Suite

Run the backend test suite from the repository root with `backend` on `PYTHONPATH`:

```bash
PYTHONPATH=backend uv run --active pytest backend/tests -q
```

The backend test suite in `backend/tests/` passes all 111 test cases across 17 test modules (106 test functions, including parametrized cases), covering document extraction, chunking, pipeline persistence and SQLite foreign keys, vector search, BM25 keyword search, RRF hybrid retrieval, retrieval quality metrics, research planning, iterative retrieval, Tavily web search handling, LLM retry/grounding logic, citation validation, claim verification, report generation, and FastAPI endpoints. External LLM/web APIs and embedding inference are mocked in unit/API tests using an in-memory SQLite database.

### Offline Retrieval Evaluation Script

To compare Semantic Search, BM25 Keyword Search, and Hybrid Retrieval (RRF) using Recall@3 and Mean Reciprocal Rank (MRR) on the 8-passage evaluation corpus (`backend/evaluation/evaluation_corpus.json`) without making Groq calls:

```bash
PYTHONPATH=backend uv run --active python backend/evaluation/retrieval_evaluation.py
```

### Frontend Production Build

Verify the frontend production bundle with:

```bash
npm --prefix frontend run build
```

*(Note: While all 111 backend unit and API tests pass, production-scale load testing and large-corpus performance benchmarking have not been performed.)*

---

## Current Limitations

- **In-Memory Linear Search**: `vector_search.py` and `keyword_search.py` load all stored embeddings or chunks from SQLite into memory per query and compute cosine similarity / `BM25Okapi` scores linearly rather than querying a persistent vector index or FTS5 index.
- **Synchronous Request Execution**: Document embedding, research execution, and report generation execute synchronously inside HTTP request handlers; SQLite is suited for local single-node development rather than concurrent multi-user production traffic.
- **No Authentication, Authorization, or CORS Middleware**: There is no user authentication, workspace isolation, rate limiting, or CORS configuration—the frontend relies on the Vite `/api` development proxy.
- **Verification Metadata Not Persisted on Research Runs**: `POST /research/ask` returns `citation_valid`, `cited_sources`, `invalid_sources`, `claim_verifications`, and `verification_status`, whereas `ResearchRun` records created and executed via `/research/` and `/research/{id}/execute` currently persist only `answer` and `sources`.
- **Extraction & Chunking Constraints**: PDF extraction via `pypdf` does not perform OCR on scanned pages or images, chunking uses fixed character counts (`1000` characters, `150` overlap) rather than token- or structure-aware boundaries, and `file_path` is stored as an absolute path at upload time.
- **Schema Management**: `init_db()` creates missing tables and runs lightweight `ALTER TABLE` checks on `research_runs` instead of using a formal migration tool.

---

## Future Improvements

- Add a persistent vector store (such as `pgvector`, FAISS, or Qdrant) and SQLite FTS5 or dedicated search indexing for larger document collections.
- Offload document ingestion and research execution to background workers with streaming or polling progress updates.
- Persist `claim_verifications`, citation validation results, and generated research plans in the database and display claim-level verification badges in the UI.
- Introduce Alembic migrations, PostgreSQL support, user authentication, configurable CORS, and containerization (`Dockerfile` / Compose) for production deployment.
- Add OCR support for scanned PDFs and token-aware or semantic document chunking.

---

## License

No license file is currently specified in this repository.
