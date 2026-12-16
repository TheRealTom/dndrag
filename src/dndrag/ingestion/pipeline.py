import chromadb

from dndrag.ingestion.chunker import chunk_document
from dndrag.ingestion.embedder import GeminiEmbedder
from dndrag.ingestion.models import LoreMetadata


def ingest_document(
    content: str,
    metadata: LoreMetadata,
    collection: chromadb.Collection,
    embedder: GeminiEmbedder,
) -> int:
    # get clean chunks from document
    chunks = chunk_document(content, metadata)

    # No chunks
    if len(chunks) == 0:
        return 0

    embeddings = embedder.embed_documents([c.text for c in chunks])

    # ChromaDB delete previous from source, upsert new
    collection.delete(where={"source": metadata.source})
    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings,
        metadatas=[c.metadata.to_chroma_dict() for c in chunks],
        documents=[c.text for c in chunks],
    )

    # return number of chunks ingested
    return len(chunks)
