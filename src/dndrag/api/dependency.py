from functools import lru_cache
from typing import Annotated

from chromadb import HttpClient
from chromadb.api import ClientAPI
from fastapi import Depends

from dndrag.config import get_settings
from dndrag.generation.generator import LoreGenerator
from dndrag.ingestion.embedder import GeminiEmbedder
from dndrag.retrieval.retriever import LoreRetriever


@lru_cache
def get_retriever() -> LoreRetriever:
    settings = get_settings()
    chroma_client = get_chroma_httpclient()
    embedder = get_embedder()
    collection = chroma_client.get_or_create_collection(
        name=settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )

    return LoreRetriever(collection=collection, embedder=embedder)


@lru_cache
def get_generator() -> LoreGenerator:
    settings = get_settings()

    return LoreGenerator(
        api_key=settings.gemini_api_key, model=settings.generation_model
    )


@lru_cache
def get_chroma_httpclient() -> ClientAPI:
    settings = get_settings()

    return HttpClient(
        host=settings.chroma_host,
        port=settings.chroma_port,
    )


@lru_cache
def get_embedder() -> GeminiEmbedder:
    settings = get_settings()

    return GeminiEmbedder(
        api_key=settings.gemini_api_key, model=settings.embedding_model
    )


# Type alias for injection
RetrieverDep = Annotated[LoreRetriever, Depends(get_retriever)]
GeneratorDep = Annotated[LoreGenerator, Depends(get_generator)]
EmbedderDep = Annotated[GeminiEmbedder, Depends(get_embedder)]
ClientDep = Annotated[ClientAPI, Depends(get_chroma_httpclient)]
