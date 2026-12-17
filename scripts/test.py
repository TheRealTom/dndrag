import chromadb
from dndrag.config import Settings
from dndrag.ingestion.embedder import GeminiEmbedder

s = Settings()
client = chromadb.HttpClient(host=s.chroma_host, port=s.chroma_port)
col = client.get_collection(s.chroma_collection)
embedder = GeminiEmbedder(api_key=s.gemini_api_key, model=s.embedding_model)

q_vec = embedder.embed_query("Jaké kouzla a schopnosti má Podomní Léčitelka?")
results = col.query(
    query_embeddings=[q_vec],
    n_results=2,
    where={"visibility": {"$in": ["public", "players"]}},
)
for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
    print(f"Distance: {dist:.4f} | Source: {meta['source']} | Visibility: {meta['visibility']}")
    print(doc, "\n")
