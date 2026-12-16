import json
from pathlib import Path

import chromadb

from dndrag.config import get_settings
from dndrag.ingestion.embedder import GeminiEmbedder
from dndrag.ingestion.models import LoreMetadata
from dndrag.ingestion.pipeline import ingest_document

DATA_DIR = Path("data")
METADATA_PATH = DATA_DIR / "metadata.json"


def main() -> None:
    # Setup
    settings = get_settings()

    entries: dict[list[dict]] = json.loads(METADATA_PATH.read_text(encoding="UTF-8"))

    client = chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    collection = client.get_or_create_collection(name=settings.chroma_collection)

    embedder = GeminiEmbedder(settings.gemini_api_key, settings.embedding_model)

    # Run
    total_chunks = 0
    for entry in entries["collection"]:
        metadata = LoreMetadata.model_validate(entry)

        file_path = DATA_DIR / metadata.source

        if not file_path.exists():
            print(f"Missing file at: {file_path}")
            continue

        content = file_path.read_text(encoding="UTF-8")
        count = ingest_document(content, metadata, collection, embedder)
        total_chunks += count
        print(f"[OK] {metadata.source} -> {count} chunks ({metadata.visibility.value})")

    print(
        f"\nDone! Total chunks indexed in '{settings.chroma_collection}': {collection.count()}"
    )


if __name__ == "__main__":
    main()
