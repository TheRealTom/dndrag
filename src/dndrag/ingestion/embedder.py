from google.genai import Client, types


class GeminiEmbedder:
    """Wrapper for Google Embedder"""

    def __init__(self, api_key: str, model: str):
        self.client = Client(api_key=api_key)
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        if len(texts) == 0:
            return embeddings

        response = self.client.models.embed_content(
            contents=texts,
            model=self.model,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        embeddings += [e.values for e in response.embeddings]

        return embeddings

    def embed_query(self, query: str) -> list[float]:
        if len(query) == 0:
            return []

        response = self.client.models.embed_content(
            contents=query,
            model=self.model,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )

        # Response can be empty
        if not response.embeddings or response.embeddings[0].values is None:
            return []
        return response.embeddings[0].values
