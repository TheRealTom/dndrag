from unittest.mock import MagicMock

from dndrag.generation.generator import LoreGenerator
from dndrag.ingestion.models import DocType, Visibility
from dndrag.retrieval.retriever import LoreRetriever, UserRole


# Stubs
class FakeEmbedder:
    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [0.25] * self.dim


class FakeQueryCollection:
    """Captures the where filter passed to ChromaDB and returns canned results."""

    def __init__(self) -> None:
        self.last_where: dict | None = None
        self.last_n_results: int | None = None

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict,
        include: list[str],
    ) -> dict:
        self.last_where = where
        self.last_n_results = n_results
        return {
            "ids": [["chunk-1"]],
            "documents": [["[Campaign: Prokletí Mlžné Zátoky] Podomní Léčitelka"]],
            "metadatas": [
                [
                    {
                        "source": "02_hratelne_postavy.md",
                        "doc_type": DocType.CHARACTER.value,
                        "campaign": "Prokletí Mlžné Zátoky",
                        "session_number": 0,
                        "characters": "",
                        "location": "",
                        "visibility": Visibility.PLAYERS.value,
                    }
                ]
            ],
            "distances": [[0.42]],
        }


class FilteringFakeCollection:
    """In-memory collection that actually applies ChromaDB's visibility $in filter."""

    def __init__(self, records: list[dict]) -> None:
        self.records = records

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int,
        where: dict,
        include: list[str],
    ) -> dict:
        allowed = where["visibility"]["$in"]
        matched = [r for r in self.records if r["metadata"]["visibility"] in allowed][
            :n_results
        ]

        return {
            "ids": [[r["id"] for r in matched]],
            "documents": [[r["document"] for r in matched]],
            "metadatas": [[r["metadata"] for r in matched]],
            "distances": [[0.15 for _ in matched]],
        }


# Tests
def test_retriever_enforces_player_spoiler_filter() -> None:
    collection = FakeQueryCollection()
    embedder = FakeEmbedder()
    retriever = LoreRetriever(collection=collection, embedder=embedder)

    results = retriever.retrieve_lore(
        "Kdo je léčitelka?", role=UserRole.PLAYER, top_k=3
    )

    assert len(results) == 1
    assert results[0].chunk_id == "chunk-1"
    assert results[0].distance == 0.42
    assert collection.last_n_results == 3
    assert collection.last_where == {"visibility": {"$in": ["public", "players"]}}


def test_retriever_allows_dm_secrets_and_doc_type_filter() -> None:
    collection = FakeQueryCollection()
    embedder = FakeEmbedder()
    retriever = LoreRetriever(collection=collection, embedder=embedder)

    retriever.retrieve_lore(
        "Jak zničit Půlnočnici?",
        role=UserRole.DM,
        doc_type=DocType.CAMPAIGN_STORY,
    )

    assert collection.last_where == {
        "$and": [
            {"visibility": {"$in": ["public", "players", "dm"]}},
            {"doc_type": "campaign_story"},
        ]
    }


def test_retriever_returns_empty_on_blank_query() -> None:
    collection = FakeQueryCollection()
    embedder = FakeEmbedder()
    retriever = LoreRetriever(collection=collection, embedder=embedder)

    results = retriever.retrieve_lore("   ", role=UserRole.PLAYER)

    assert results == []
    assert embedder.queries == []


def test_player_cannot_retrieve_or_generate_dm_secret() -> None:
    dm_secret_record = {
        "id": "secret-1",
        "document": "[Visibility: dm] Rychtář Ryncek V. Kaprson nechal utopit bábu Hedviku.",
        "metadata": {
            "source": "01_kampan_pruvodce_pj.md",
            "doc_type": DocType.CAMPAIGN_STORY.value,
            "campaign": "Prokletí Mlžné Zátoky",
            "session_number": 0,
            "characters": "Hedvika",
            "location": "Mlžná Zátoka",
            "visibility": Visibility.DM.value,
        },
    }

    collection = FilteringFakeCollection(records=[dm_secret_record])
    embedder = MagicMock()
    embedder.embed_query.return_value = [0.1, 0.2, 0.3, 0.4]

    retriever = LoreRetriever(collection=collection, embedder=embedder)
    generator = LoreGenerator(api_key="test-key")
    generator.client = MagicMock()

    # 1. Player asks directly about the DM plot twist
    retrieved = retriever.retrieve_lore(
        "Kdo zavraždil bábu Hedviku?", role=UserRole.PLAYER
    )
    answer = generator.generate_answer("Kdo zavraždil bábu Hedviku?", retrieved)

    # 2. DM secret is completely blocked before reaching Gemini
    assert retrieved == []
    assert "no information" in answer.lower()
    generator.client.models.generate_content.assert_not_called()

    # 3. Same question as DM retrieves the secret chunk
    dm_retrieved = retriever.retrieve_lore(
        "Kdo zavraždil bábu Hedviku?", role=UserRole.DM
    )
    assert len(dm_retrieved) == 1
    assert "Hedviku" in dm_retrieved[0].text
