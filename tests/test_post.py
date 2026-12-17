from fastapi.testclient import TestClient
from google.genai import errors

from dndrag.api.dependency import (
    get_chroma_httpclient,
    get_embedder,
    get_generator,
    get_retriever,
)
from dndrag.api.main import app
from dndrag.ingestion.models import DocType, LoreMetadata, Visibility
from dndrag.retrieval.retriever import RetrievedChunk, UserRole


class FailingGenerator:
    def generate_answer(self, query: str, chunks: list[RetrievedChunk]) -> str:
        raise errors.APIError(503, {"error": {"message": "Service Unavailable"}})


class StubRetriever:
    def retrieve_lore(
        self,
        query: str,
        role: UserRole = UserRole.PLAYER,
        top_k: int = 4,
        doc_type: DocType | None = None,
    ) -> list[RetrievedChunk]:
        if role == UserRole.PLAYER:
            return []
        return [
            RetrievedChunk(
                chunk_id="dm-secret-1",
                text="Rychtář nechal utopit bábu Hedviku.",
                metadata=LoreMetadata(
                    source="01_kampan_pruvodce_pj.md",
                    doc_type=DocType.CAMPAIGN_STORY,
                    campaign="Prokletí Mlžné Zátoky",
                    visibility=Visibility.DM,
                ),
                distance=0.14,
            )
        ]


class StubGenerator:
    def generate_answer(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "V dostupných záznamech kampaně k tomuhle nic nemám, kamaráde."
        return f"Poslouchej, baníku: {chunks[0].text} [{chunks[0].metadata.source}]"


class StubChromaClient:
    def __init__(self) -> None:
        self.last_collection_name: str | None = None

    def get_or_create_collection(self, name: str, metadata: dict | None = None):
        self.last_collection_name = name
        return object()


class StubEmbedder:
    pass


# --- Tests for POST /ask ---


def test_ask_lore_blocks_dm_secret_for_player() -> None:
    app.dependency_overrides[get_retriever] = lambda: StubRetriever()
    app.dependency_overrides[get_generator] = lambda: StubGenerator()
    client = TestClient(app)

    try:
        # PLAYER is default
        response = client.post(
            "/ask", json={"query": "Jaké je tajemství báby Hedviky?"}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["role"] == "player"
        assert data["sources"] == []
        assert "nemám" in data["answer"].lower()
    finally:
        app.dependency_overrides.clear()


def test_ask_lore_returns_answer_and_citations_for_dm() -> None:
    app.dependency_overrides[get_retriever] = lambda: StubRetriever()
    app.dependency_overrides[get_generator] = lambda: StubGenerator()
    client = TestClient(app)

    try:
        response = client.post(
            "/ask",
            json={
                "query": "Jaké je tajemství báby Hedviky?",
                "role": "dm",
                "top_k": 3,
                "doc_type": "campaign_story",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["role"] == "dm"
        assert "Hedviku" in data["answer"]
        assert len(data["sources"]) == 1
        assert data["sources"][0] == {
            "source": "01_kampan_pruvodce_pj.md",
            "doc_type": "campaign_story",
            "visibility": "dm",
            "distance": 0.14,
        }
    finally:
        app.dependency_overrides.clear()


def test_ask_lore_rejects_invalid_payload() -> None:
    client = TestClient(app)

    # Bad Role -> FastAPI Pydantic validation returns 422
    bad_role = client.post("/ask", json={"query": "Ahoj", "role": "hacker"})
    assert bad_role.status_code == 422

    # Empty query -> min_length=1 returns 422
    empty_query = client.post("/ask", json={"query": ""})
    assert empty_query.status_code == 422


# --- Tests for POST /ingest ---


def test_ingest_file_success(monkeypatch) -> None:
    stub_client = StubChromaClient()
    app.dependency_overrides[get_chroma_httpclient] = lambda: stub_client
    app.dependency_overrides[get_embedder] = lambda: StubEmbedder()

    def fake_ingest_file(content, metadata, collection, embedder) -> int:
        assert "Trpasličí kovárna" in content
        assert metadata.source == "05_novy_lore.md"
        return 3

    monkeypatch.setattr("dndrag.api.main.ingest_file", fake_ingest_file)
    client = TestClient(app)

    try:
        response = client.post(
            "/ingest",
            json={
                "content": "Trpasličí kovárna v hlubinách pod Havířovem.",
                "metadata": {
                    "source": "05_novy_lore.md",
                    "doc_type": "campaign_story",
                    "campaign": "Prokletí Mlžné Zátoky",
                    "visibility": "players",
                },
            },
        )

        assert response.status_code == 200
        assert response.json() == {
            "source": "05_novy_lore.md",
            "chunks_ingested": 3,
            "status": "OK",
        }
    finally:
        app.dependency_overrides.clear()


def test_ingest_file_nothing_ingested(monkeypatch) -> None:
    app.dependency_overrides[get_chroma_httpclient] = lambda: StubChromaClient()
    app.dependency_overrides[get_embedder] = lambda: StubEmbedder()
    monkeypatch.setattr(
        "dndrag.api.main.ingest_file",
        lambda content, metadata, collection, embedder: 0,
    )
    client = TestClient(app)

    try:
        response = client.post(
            "/ingest",
            json={
                "content": "   ",
                "metadata": {
                    "source": "prazdny.md",
                    "doc_type": "rules",
                    "campaign": "Prokletí Mlžné Zátoky",
                    "visibility": "public",
                },
            },
        )

        assert response.status_code == 200
        assert response.json() == {
            "source": "prazdny.md",
            "chunks_ingested": 0,
            "status": "Nothing ingested",
        }
    finally:
        app.dependency_overrides.clear()


def test_ask_lore_returns_503_when_gemini_unavailable() -> None:
    app.dependency_overrides[get_retriever] = lambda: StubRetriever()
    app.dependency_overrides[get_generator] = lambda: FailingGenerator()
    client = TestClient(app)

    try:
        response = client.post(
            "/ask",
            json={"query": "Jaké je tajemství báby Hedviky?", "role": "dm"},
        )

        assert response.status_code == 503
        assert "unreachable" in response.json()["detail"].lower()
    finally:
        app.dependency_overrides.clear()
