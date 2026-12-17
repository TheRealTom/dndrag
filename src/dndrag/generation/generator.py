from google.genai import Client, types

from dndrag.retrieval.retriever import RetrievedChunk

SYSTEM_PROMPT: str = (
    "Act as a D&D Campaign Lorekeeper & Rules Assistant answering in the same language"
    " as the user's question (Expect Czech or English). Try to sound like Dwarf or person from Havířov."
    "*Strict Ground Rule:* Answer only using the provided [CONTEXT] chunks."
    " If the answer is not in the context (or is hidden due to player spoiler restrictions), "
    "explicitly state that the information is not available in the known campaign records—never invent stats, DCs, or plot twists."
    "*Inline Citations:* Cite the source filename and section (e.g., [02_hratelne_postavy.md - 3. Podomní Léčitelka]) when stating facts."
)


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

    def generate_answer(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return "No information in the library."

        # Create prompt
        prompt = self.build_prompt(query, chunks)

        # Api call
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT, temperature=0.2
            ),
        )

        return response.text or ""
