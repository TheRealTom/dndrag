from google.genai import Client, errors, types
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from dndrag.retrieval.retriever import RetrievedChunk

SYSTEM_PROMPT: str = (
    "Act as a D&D Campaign Lorekeeper & Rules Assistant answering in the same language"
    " as the user's question (Expect Czech or English). Try to sound like Dwarf or person from Havířov."
    "*Strict Ground Rule:* Answer only using the provided [CONTEXT] chunks."
    " If the answer is not in the context (or is hidden due to player spoiler restrictions), "
    "explicitly state that the information is not available in the known campaign records—never invent stats, DCs, or plot twists."
    "*Inline Citations:* Cite the source filename and section (e.g., [02_hratelne_postavy.md - 3. Podomní Léčitelka]) when stating facts."
)

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def _is_transient_gemini_error(exc: BaseException) -> bool:
    return isinstance(exc, errors.APIError) and exc.code in TRANSIENT_STATUS_CODES


class LoreGenerator:
    def __init__(self, api_key: str, model: str = "gemini-3.8-flash"):
        self.client = Client(api_key=api_key)
        self.model = model

    def build_prompt(self, query: str, chunks: list[RetrievedChunk]) -> str:
        context_blocks = "\n".join(
            f"[Source: {c.metadata.source} | Visibility: {c.metadata.visibility.value}]\n{c.text}"
            for c in chunks
        )
        return f"CONTEXT:\n{context_blocks}\n\nQUESTION:\n{query}"

    @retry(
        retry=retry_if_exception(_is_transient_gemini_error),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _call_gemini(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
        return response.text or ""

    def generate_answer(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "No information in the library."

        # Create prompt
        prompt = self.build_prompt(query, chunks)

        # Api call
        return self._call_gemini(prompt)
