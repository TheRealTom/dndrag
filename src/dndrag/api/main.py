"""Minimal Health Check API"""

from chromadb import HttpClient
from fastapi import FastAPI, HTTPException, status

from dndrag.config import get_settings

app = FastAPI(title="DnD Lore RAG API", version="0.1.0")

@app.get("/health")
def health_check():
    settings = get_settings()
    # check
    try:
        client = HttpClient(host=settings.chroma_host, port=settings.chroma_port)
        heartbeat = client.heartbeat()
        return {"status": "ok", "chroma_heartbeat": heartbeat}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, 
            detail=f"ChromaDB unreachable for Dwarfs: {exc}"
        ) from exc


