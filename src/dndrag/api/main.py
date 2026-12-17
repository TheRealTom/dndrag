from fastapi import FastAPI, HTTPException, Request, status
from google.genai.errors import APIError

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
from dndrag.ingestion.pipeline import ingest_file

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

    try:
        answer = generator.generate_answer(query=req.query, chunks=chunks)
    except APIError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model unreachable for Dwarfs: {exc}",
        ) from exc

    citations = [
        SourceCitation(
            visibility=chunk.metadata.visibility,
            source=chunk.metadata.source,
            doc_type=chunk.metadata.doc_type,
            distance=chunk.distance,
        )
        for chunk in chunks
        if chunk.metadata.source != ""
    ]

    return AskResponse(answer=answer, role=req.role, sources=citations)


@app.post("/ingest")
def ingest_document(
    req: IngestRequest, embedder: EmbedderDep, client: ClientDep
) -> IngestResponse:
    settings = get_settings()
    collection = client.get_or_create_collection(settings.chroma_collection)

    count = ingest_file(req.content, req.metadata, collection, embedder)

    return IngestResponse(
        source=req.metadata.source,
        chunks_ingested=count,
        status="OK" if count > 0 else "Nothing ingested",
    )


@app.middleware("http")
async def ensure_utf8_charset(request: Request, call_next):
    response = await call_next(request)
    if response.headers.get("content-type") == "application/json":
        response.headers["content-type"] = "application/json; charset=utf-8"
    return response
