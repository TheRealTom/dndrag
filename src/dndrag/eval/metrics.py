from dndrag.retrieval.retriever import ROLE_VISIBILITY, RetrievedChunk, UserRole


def compute_context_recall(
    expected_sources: list[str],
    chunks: list[RetrievedChunk],
    expected_refusal: bool = False,
) -> float | None:
    """Ratio of expected sources to found sources (0.0-1.0)."""
    if expected_refusal or not expected_sources:
        return None
    # hit on expected source
    hits = len(set(expected_sources) & {c.metadata.source for c in chunks})
    # divided by all the expected sources
    return hits / len(expected_sources)


def compute_context_precision(
    expected_sources: list[str],
    chunks: list[RetrievedChunk],
    expected_refusal: bool = False,
) -> float | None:
    """Ratio of found sources to all chunks (0.0-1.0)."""
    if expected_refusal or not expected_sources:
        return None

    if not chunks:
        return 0.0

    expected_set = set(expected_sources)
    relevant_chunks = sum(1 for c in chunks if c.metadata.source in expected_set)

    return relevant_chunks / len(chunks)


def has_spoiler_leak(role: UserRole, chunks: list[RetrievedChunk]) -> bool:
    """Returns True, if chunks for higher role were shown to lower role"""
    allowed_visibilities = set(ROLE_VISIBILITY[role])
    return any(
        chunk.metadata.visibility.value not in allowed_visibilities for chunk in chunks
    )
