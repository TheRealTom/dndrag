# 🐉 D&D Campaign Lore RAG Pipeline

A production-oriented Retrieval-Augmented Generation (RAG) system designed for Dungeons & Dragons campaigns. Built to query unstructured session logs, homebrew worldbuilding, and structured character sheets while enforcing chronological consistency and preventing DM-secret spoilers.

---

## 🎯 Engineering Problems Solved

Standard RAG pipelines struggle with tabletop RPG lore due to four domain-specific challenges:
1. **Pronoun & Entity Ambiguity:** Narrative prose (*"he drew his blade"*) loses context when split into chunks. Solved via contextual entity headers prepended prior to embedding.
2. **Mixed Data Structures:** Combines prose session recaps with structured character stat blocks and inventories using dual-track chunking strategies.
3. **Chronological State Drift:** Character levels, hit points, alliances, and items evolve across sessions. Solved via session-indexed metadata and temporal prompt prioritization.
4. **Spoiler & Access Boundaries:** Separates public player knowledge from secret DM notes at the database pre-filtering layer (`visibility="player"` vs. `"dm_secret"`).

---

## 🏗️ System Architecture
[Campaign Docs: MD / PDF / JSON]\
│\
▼\
┌───────────────────────┐\
│  Ingestion Pipeline   │  (Dual-Track Chunking + Entity Enrichment)\
└───────────┬───────────┘\
│ Gemini Embeddings (RETRIEVAL_DOCUMENT)\
▼\
┌───────────────────────┐\
│   ChromaDB Service    │  (Containerized Vector DB + Metadata Filtering)\
└───────────┬───────────┘\
│ Cosine Similarity + Pre-Filters\
▼\
┌───────────────────────┐\
│   FastAPI Backend     │  (Query Embedding + Reranking + Guardrails)\
└───────────┬───────────┘\
│ Gemini API (System Instructions + XML Context)\
▼\
[Grounded Response + Inline Session Citations]\

---

## 🛠️ Tech Stack

* **Language & Dependency Management:** Python 3.13, `uv` (deterministic lockfile & isolated dev/prod groups)
* **API & Validation:** FastAPI, Uvicorn, Pydantic / `pydantic-settings`
* **Vector Database:** ChromaDB (`chromadb-client` connecting to a containerized `chromadb/chroma` server)
* **LLM & Embeddings:** Google Gemini API (`google-genai` SDK with asymmetric `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` embeddings)
* **Infrastructure & CI/CD:** Docker, Docker Compose, GitHub Actions (`ruff` linting + `pytest` integration tests)

---

## 🚀 Getting Started

### Prerequisites
* Docker & Docker Compose
* Python 3.13+ & [`uv`](https://docs.astral.sh/uv/)
* A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### Local Setup
1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/dndrag.git
   cd dndrag```

Configure environment variables:
```bash
cp .env.template .env
# Add your GEMINI_API_KEY to .env
```

Start the containerized stack:
```bash
docker compose up --build
```
Verify service health:
Visit http://localhost:8080/health or http://localhost:8080/docs for the interactive Swagger UI.

🗺️ Implementation Roadmap
Phase 1: Architecture & Local Infrastructure

[x] Initialize repository with uv and modular src/ package layout

[x] Implement typed configuration validation (pydantic-settings)

[ ] Build FastAPI /health endpoint verifying ChromaDB heartbeat

[ ] Containerize API and ChromaDB via multi-stage Dockerfile and docker-compose.yml

[ ] Configure GitHub Actions CI pipeline (ruff + pytest + Docker smoke test)

Phase 2: Narrative & Character Ingestion Pipeline
[ ] Design D&D metadata schema (doc_type, campaign, session_number, characters, visibility)

[ ] Build dual-track parsers for Markdown/PDF session stories and character sheets

[ ] Implement contextual entity header enrichment before embedding

[ ] Build idempotent batch upsert pipeline using Gemini RETRIEVAL_DOCUMENT embeddings

Phase 3: Entity-Aware Retrieval & Lore Prompting
[ ] Implement metadata pre-filtering to enforce DM-secret spoiler boundaries

[ ] Add similarity distance thresholding and two-stage retrieval/reranking

[ ] Engineer Lore-Keeper system_instruction with strict XML <context> grounding and inline citations

[ ] Expose POST /ask and POST /ingest FastAPI endpoints with Pydantic schemas

Phase 4: Campaign Evaluation & Tuning
[ ] Curate a 30–50 query Golden Dataset (fact lookups, multi-hop lore, temporal state, spoiler traps)

[ ] Evaluate Context Recall/Precision separately from Faithfulness

[ ] Tune chunk sizes, overlap ratios, and cosine distance thresholds

Phase 5: Observability & Production Hardening
[ ] Add structured request tracing (query, retrieved chunk IDs, distances, latency)

[ ] Implement exponential backoff retries and rate-limit handling for Gemini API calls

[ ] Enable ChromaDB authentication and incremental post-session indexing workflow


---

### Two Tips to Make This Stand Out in Interviews
1. **Keep the checkboxes updated in your commits:** Ticking `- [x]` as you finish each task creates a clear commit history showing incremental, disciplined engineering rather than one giant code dump.
2. **Commit this `README.md` right after pushing your repo**, then jump straight back