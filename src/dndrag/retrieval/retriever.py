from enum import StrEnum

import chromadb
from pydantic import BaseModel, Field

from dndrag.ingestion.embedder import GeminiEmbedder
from dndrag.ingestion.models import DocType, LoreMetadata, Visibility


class UserRole(StrEnum):
    PUBLIC = "public"
    PLAYER = "player"
    DM = "dm"


ROLE_VISIBILITY: dict[UserRole, list[str]] = {
    UserRole.PUBLIC: [Visibility.PUBLIC.value],
    UserRole.PLAYER: [Visibility.PUBLIC.value, Visibility.PLAYERS.value],
    UserRole.DM: [
        Visibility.PUBLIC.value,
        Visibility.PLAYERS.value,
        Visibility.DM.value,
    ],
}


class RetrievedChunk(BaseModel):
    chunk_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    metadata: LoreMetadata
    distance: float


class LoreRetriever:
    """Retrieves the chunks based on query"""

    def __init__(self, collection: chromadb.Collection, embedder: GeminiEmbedder):
        self.collection = collection
        self.embedder = embedder

    def retrieve_lore(
        self,
        query: str,
        role: UserRole = UserRole.PLAYER,
        top_k: int = 5,
        doc_type: DocType | None = None,
    ) -> list[RetrievedChunk]:
        """Translates Query to embedding and makes requests to self.collection. Returns top_k relevant chunks."""
        if not query.strip():
            return []
        # Query to Embedding
        query_embedding = self.embedder.embed_query(query)

        # Contraints
        allowed_visibility = ROLE_VISIBILITY[role]
        visibility_filter = {"visibility": {"$in": allowed_visibility}}

        if doc_type is not None:
            where_filter = {"$and": [visibility_filter, {"doc_type": doc_type.value}]}
        else:
            where_filter = visibility_filter

        # Query
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        # Unpack results
        ids = results["ids"][0]
        documents = results["documents"][0]
        distances = results["distances"][0]
        metadatas = results["metadatas"][0]

        return [
            RetrievedChunk(chunk_id=cid, text=doc, metadata=meta, distance=dist)
            for cid, doc, dist, meta in zip(ids, documents, distances, metadatas)
        ]
