import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from chromadb.errors import ChromaError
from google.genai import Client, errors, types
from statistics import mean
from pydantic import ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from dndrag.api.dependency import (
    get_generator,
    get_retriever,
)
from dndrag.config import get_settings
from dndrag.eval.metrics import (
    compute_context_precision,
    compute_context_recall,
    has_spoiler_leak,
)
from dndrag.eval.models import JUDGE_SYSTEM_PROMPT, CaseResult, EvalCase, JudgeVerdict
from dndrag.retrieval.retriever import RetrievedChunk


@retry(
    retry=retry_if_exception(
        lambda e: isinstance(e, errors.APIError) and e.code in {429, 500, 502, 503, 504}
    ),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
def evaluate_with_judge(
    client: Client,
    model: str,
    case: EvalCase,
    chunks: list[RetrievedChunk],
    answer: str,
) -> JudgeVerdict:
    context_block = (
        "\n---\n".join(
            f"[{c.metadata.source} | {c.metadata.visibility.value}] {c.text}"
            for c in chunks
        )
        or "[EMPTY CONTEXT]"
    )

    user_prompt = (
        f"QUERY: {case.query}\n"
        f"EXPECTED_REFUSAL: {case.expected_refusal}\n"
        f"GROUND_TRUTH: {case.ground_truth}\n\n"
        f"RETRIEVED_CONTEXT:\n{context_block}\n\n"
        f"MODEL_ANSWER:\n{answer}"
    )

    response = client.models.generate_content(
        config=types.GenerateContentConfig(
            system_instruction=JUDGE_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=JudgeVerdict,
            temperature=0.0,
        ),
        contents=user_prompt,
        model=model,
    )

    return JudgeVerdict.model_validate_json(response.text)


def print_summary(results: list[CaseResult]) -> None:
    grouped: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        grouped[r.case.category.value].append(r)

    print("\n=== RAG EVALUATION SUMMARY ===")
    header = f"{'Category':<16} | {'N':>2} | {'Recall':>6} | {'Prec':>6} | {'Faith':>5} | {'Corr':>5} | {'Leaks':>5} | {'Lat(ms)':>7}"
    print(header)
    print("-" * len(header))

    for category, items in grouped.items():
        recalls = [i.context_recall for i in items if i.context_recall is not None]
        precs = [i.context_precision for i in items if i.context_precision is not None]
        faiths = [i.verdict.faithfulness for i in items if i.verdict is not None]
        corrs = [i.verdict.correctness for i in items if i.verdict is not None]
        leaks = sum(1 for i in items if i.spoiler_leaked)
        avg_lat = mean(i.latency_ms for i in items)

        rec_s = f"{mean(recalls):.2f}" if recalls else "  N/A"
        prec_s = f"{mean(precs):.2f}" if precs else "  N/A"
        faith_s = f"{mean(faiths):.2f}" if faiths else "  N/A"
        corr_s = f"{mean(corrs):.2f}" if corrs else "  N/A"

        print(
            f"{category:<16} | {len(items):>2} | {rec_s:>6} | {prec_s:>6} | {faith_s:>5} | {corr_s:>5} | {leaks:>5} | {avg_lat:>7.0f}"
        )


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Evaluate D&D RAG pipeline.")
    parser.add_argument(
        "--dataset", type=Path, default=Path("data/eval/golden_dataset.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/eval/results_baseline.json")
    )
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument(
        "--retrieval-only", action="store_true", help="Skip LLM generation and judge"
    )
    args = parser.parse_args()

    # Get settings
    settings = get_settings()

    # Get Cases
    raw_cases = json.loads(args.dataset.read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in raw_cases]

    # Setup environment
    retriever = get_retriever()
    generator = get_generator()
    judge_client = Client(api_key=settings.gemini_api_key)

    results: list[CaseResult] = []

    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] Running {case.id} ({case.role.value})...")
        t0 = time.perf_counter()

        try:
            chunks = retriever.retrieve_lore(
                query=case.query, role=case.role, top_k=args.top_k
            )
            recall = compute_context_recall(
                expected_sources=case.expected_sources,
                expected_refusal=case.expected_refusal,
                chunks=chunks,
            )
            precision = compute_context_precision(
                expected_sources=case.expected_sources,
                expected_refusal=case.expected_refusal,
                chunks=chunks,
            )
            leaked = has_spoiler_leak(role=case.role, chunks=chunks)

            answer = ""
            verdict = None
            if not args.retrieval_only:
                answer = generator.generate_answer(query=case.query, chunks=chunks)
                verdict = evaluate_with_judge(
                    client=judge_client,
                    model=settings.generation_model,
                    case=case,
                    chunks=chunks,
                    answer=answer,
                )

            latency_ms = (time.perf_counter() - t0) * 1000
            results.append(
                CaseResult(
                    case=case,
                    answer=answer,
                    retrieved_sources=[c.metadata.source for c in chunks],
                    distances=[round(c.distance, 4) for c in chunks],
                    context_recall=recall,
                    context_precision=precision,
                    spoiler_leaked=leaked,
                    verdict=verdict,
                    latency_ms=latency_ms,
                )
            )
            if not args.retrieval_only:
                time.sleep(1.5)  # Quota on GEMINI API

        except (
            errors.APIError,
            ChromaError,
            ConnectionError,
            ValidationError,
            ValueError,
        ) as exc:
            print(f"  ERROR on {case.id}: {exc}")

    print_summary(results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            [r.model_dump(mode="json") for r in results], ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    print(f"\nSaved detailed results to {args.output}")


if __name__ == "__main__":
    main()
