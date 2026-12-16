from fastapi import FastAPI, HTTPException, status

from dndrag.api.dependency import (
    ClientDep,
    EmbedderDep,
    GeneratorDep,
    RetrieverDep,
    get_chroma_httpclient,
)
from dndrag.api.schemas import (
    AskRequest,
    AskResponse,
    IngestRequest,
    IngestResponse,
    SourceCitation,
)
from dndrag.config import get_settings
from dndrag.ingestion import pipeline

app = FastAPI(title="DnD Lore RAG API", version="0.1.0", description="")


@app.get("/health")
def health_check():
    # check
    try:
        client = get_chroma_httpclient()
        heartbeat = client.heartbeat()
        return {"status": "ok", "chroma_heartbeat": heartbeat}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"ChromaDB unreachable for Dwarfs: {exc}",
        ) from exc


@app.post("/ask")
def ask_lore(
    req: AskRequest, retriever: RetrieverDep, generator: GeneratorDep
) -> AskResponse:
    chunks = retriever.retrieve_lore(
        query=req.query, role=req.role, top_k=req.top_k, doc_type=req.doc_type
    )

    answer = generator.generate_answer(query=req.query, chunks=chunks)

    citations = [
        SourceCitation(
            visibility=chunk.metadata.visibility,
            source=chunk.metadata.source,
            doc_type=chunk.metadata.doc_type,
            distance=chunk.distance,
        )
        for chunk in chunks
    ]

    return AskResponse(answer=answer, role=req.role, sources=citations)


@app.post("/ingest")
def ingest_document(
    req: IngestRequest, embedder: EmbedderDep, client: ClientDep
) -> IngestResponse:
    settings = get_settings()
    collection = client.get_or_create_collection(settings.chroma_collection)

    count = pipeline.ingest_document(req.content, req.metadata, collection, embedder)

    return IngestResponse(
        source=req.metadata.source,
        chunks_ingested=count,
        status="OK" if count > 0 else "Nothing ingested",
    )
