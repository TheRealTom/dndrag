from google.genai import Client, types


class GeminiEmbedder:
    """Wrapper for Google Embedder"""

    def __init__(self, api_key: str, model: str, batch_size: int = 50):
        self.client = Client(api_key=api_key)
        self.model = model
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        embeddings: list[list[float]] = []

        for i in range(0, len(texts), self.batch_size):

            contents = [
                {"parts": [{"text": t}]} for t in texts[i : i + self.batch_size]
            ]

            response = self.client.models.embed_content(
                contents=contents,
                model=self.model,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )

            if response.embeddings:
                embeddings.extend(
                    e.values for e in response.embeddings if e.values is not None
                )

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
