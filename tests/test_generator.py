from unittest.mock import MagicMock

from dndrag.generation.generator import SYSTEM_PROMPT, LoreGenerator
from dndrag.ingestion.models import DocType, LoreMetadata, Visibility
from dndrag.retrieval.retriever import RetrievedChunk


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="abc123",
        text="[Campaign: Prokletí Mlžné Zátoky] Podomní Léčitelka má 24 HP.",
        metadata=LoreMetadata(
            source="02_hratelne_postavy.md",
            doc_type=DocType.CHARACTER,
            campaign="Prokletí Mlžné Zátoky",
            visibility=Visibility.PLAYERS,
        ),
        distance=0.55,
    )


def test_build_prompt_includes_context_and_question() -> None:
    gen = LoreGenerator(api_key="test-key", model="gemini-3.8-flash")
    chunk = _sample_chunk()

    prompt = gen.build_prompt("Kolik má léčitelka životů?", [chunk])

    assert "02_hratelne_postavy.md" in prompt
    assert "Podomní Léčitelka má 24 HP." in prompt
    assert "QUESTION:\nKolik má léčitelka životů?" in prompt


def test_generate_answer_skips_api_when_no_chunks() -> None:
    gen = LoreGenerator(api_key="test-key")
    gen.client = MagicMock()

    answer = gen.generate_answer("Jaké je tajemství rychtáře?", [])

    assert "no information" in answer.lower()
    gen.client.models.generate_content.assert_not_called()


def test_generate_answer_calls_gemini_with_system_instruction() -> None:
    gen = LoreGenerator(api_key="test-key", model="gemini-3.8-flash")
    mock_response = MagicMock()
    mock_response.text = "Má 24 HP, baníku! [02_hratelne_postavy.md]"
    gen.client = MagicMock()
    gen.client.models.generate_content.return_value = mock_response

    answer = gen.generate_answer("Kolik má léčitelka životů?", [_sample_chunk()])

    assert answer == "Má 24 HP, baníku! [02_hratelne_postavy.md]"
    gen.client.models.generate_content.assert_called_once()

    call_kwargs = gen.client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.8-flash"
    assert call_kwargs["config"].system_instruction == SYSTEM_PROMPT
    assert call_kwargs["config"].temperature == 0.2
