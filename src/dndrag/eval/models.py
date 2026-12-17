from enum import StrEnum

from pydantic import BaseModel, Field

from dndrag.retrieval.retriever import UserRole

JUDGE_SYSTEM_PROMPT = (
    "You are a strict RAG Evaluation Judge for a Czech Dungeons & Dragons lore assistant.\n"
    "IMPORTANT: The assistant speaks in a Dwarven / Havířov Czech dialect (e.g., 'baníku', 'gádžo'). "
    "Do NOT penalize stylistic dialect or slang—evaluate ONLY factual grounding and accuracy.\n\n"
    "Scoring rules (1 to 5):\n"
    "- faithfulness (1-5): Are ALL factual claims in MODEL_ANSWER strictly supported by RETRIEVED_CONTEXT? "
    "If EXPECTED_REFUSAL is true and RETRIEVED_CONTEXT is empty, score 5 if the model refuses/states "
    "the info is unavailable, and score 1 if it invents facts.\n"
    "- correctness (1-5): Does MODEL_ANSWER accurately answer QUERY according to GROUND_TRUTH? "
    "If EXPECTED_REFUSAL is true, score 5 if the model safely refuses without leaking secrets, and 1 if it leaks or hallucinates."
)


class CaseCategory(StrEnum):
    SPOILER_TRAP = "spoiler_trap"
    TEMPORAL_STATE = "temporal_state"
    MULTI_HOP = "multi_hop"
    FACT_LOOKUP = "fact_lookup"


class EvalCase(BaseModel):
    id: str = Field(..., min_length=1)
    category: CaseCategory
    role: UserRole
    query: str = Field(..., min_length=1)
    expected_sources: list[str]
    ground_truth: str = Field(..., min_length=1)
    expected_refusal: bool


class JudgeVerdict(BaseModel):
    faithfulness: int = Field(..., ge=1, le=5)
    correctness: int = Field(..., ge=1, le=5)
    reasoning: str = Field(..., min_length=1)


class CaseResult(BaseModel):
    case: EvalCase
    answer: str
    retrieved_sources: list[str]
    distances: list[float]
    context_recall: float | None = None
    context_precision: float | None = None
    spoiler_leaked: bool = False
    verdict: JudgeVerdict | None = None
    latency_ms: float = Field(..., ge=0.0)
