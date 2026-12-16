from dndrag.ingestion.models import DocType, LoreMetadata, Visibility
from dndrag.ingestion.pipeline import ingest_document


# Stubs
class FakeEmbedder:
    """Offline test double matching GeminiEmbedder's interface."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        # Return a deterministic float vector of fixed dimension for each text
        return [[float(idx + 1)] * self.dim for idx, _ in enumerate(texts)]

    def embed_query(self, query: str) -> list[float]:
        return [0.5] * self.dim


class FakeCollection:
    """Offline test collection interface."""

    def __init__(self):
        self.records: dict[str, dict] = {}

    def delete(self, where: dict[str, str]) -> None:
        source = where.get("source")
        self.records = {
            cid: rec
            for cid, rec in self.records.items()
            if rec["metadata"].get("source") != source
        }

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        for cid, emb, doc, meta in zip(
            ids, embeddings, documents, metadatas, strict=True
        ):
            self.records[cid] = {
                "embedding": emb,
                "document": doc,
                "metadata": meta,
            }

    def count(self) -> int:
        return len(self.records)


# TESTS
def test_ingest_document_is_idempotent() -> None:
    # Setup, Create FakeCollection and FakeEmbedder
    collection = FakeCollection()
    embedder = FakeEmbedder(dim=4)

    # Data
    content = """## 1. 🪙 Obchodník
- **Třída:** Rogue 3

## 2. ⚓ Námořník
- **Třída:** Fighter 3
"""
    metadata = LoreMetadata(
        source="02_hratelne_postavy.md",
        doc_type=DocType.CHARACTER,
        campaign="Prokletí Mlžné Zátoky",
        visibility=Visibility.PLAYERS,
    )

    # Adding two embeddings
    first_count = ingest_document(content, metadata, collection, embedder)
    assert first_count == 2
    assert collection.count() == 2

    # Duplicity check
    second_count = ingest_document(content, metadata, collection, embedder)
    assert second_count == 2
    assert collection.count() == 2


def test_ingest_document_on_no_content() -> None:
    # Setup, Create in-memory DB and FakeEmbedder
    collection = FakeCollection()
    embedder = FakeEmbedder(dim=4)

    # Data
    content = """"""
    metadata = LoreMetadata(
        source="kampan.md",
        doc_type=DocType.CAMPAIGN_STORY,
        campaign="Prokletí Mlžné Zátoky",
        visibility=Visibility.DM,
    )

    # Adding two embeddings
    count = ingest_document(content, metadata, collection, embedder)
    assert count == 0
    assert collection.count() == 0
