import re

from dndrag.ingestion.models import DocType, LoreChunk, LoreMetadata


def enrich_chunk_text(
    raw_text: str, metadata: LoreMetadata, section_title: str = ""
) -> str:
    header = (
        f"[Campaign: {metadata.campaign} | Type: {metadata.doc_type.value} "
        f"| Session: {metadata.session_number} | Visibility: {metadata.visibility.value}"
    )
    if section_title:
        header += f" | Section: {section_title}"
    if metadata.characters:
        header += f" | Characters: {metadata.characters}"
    header += "]"
    return f"{header}\n{raw_text.strip()}"


def add_chunk(
    chunks: list[LoreChunk], content: str, section_title: str, metadata: LoreMetadata
) -> None:
    # Create header structure
    enriched_text = enrich_chunk_text(content, metadata, section_title=section_title)

    # Save Chunk with Chunk Id
    chunk_id = LoreChunk.make_chunk_id(source=metadata.source, index=len(chunks))
    chunks.append(
        LoreChunk(
            chunk_id=chunk_id,
            text=enriched_text,
            metadata=metadata,
        )
    )


def chunk_character_or_npc(content: str, metadata: LoreMetadata) -> list[LoreChunk]:
    """Get chunks from characters and npc files. They start with ## or ###."""
    raw_sections = re.split(r"(?=^#{2,3}\s+\d+\.)", content.strip(), flags=re.MULTILINE)

    chunks: list[LoreChunk] = []
    for section in raw_sections:
        # dont compute empty rows
        cleaned = section.strip()
        if not cleaned:
            continue

        # Get name of character or NPC from first line
        first_line = cleaned.splitlines()[0]
        section_title = first_line.lstrip("#").strip()

        add_chunk(chunks, cleaned, section_title, metadata)

    return chunks


def chunk_narrative_or_rules(
    content: str, metadata: LoreMetadata, max_chars: int = 1200, overlap: int = 200
) -> list[LoreChunk]:
    raw_sections = re.split(r"(?=^#{2,3}\s+)", content.strip(), flags=re.MULTILINE)

    chunks: list[LoreChunk] = []
    for section in raw_sections:
        # dont compute empty rows
        cleaned = section.strip()
        if not cleaned:
            continue

        # Get title from first line
        first_line = cleaned.splitlines()[0]
        section_title = first_line.lstrip("#").strip()
        if len(cleaned) <= max_chars:
            add_chunk(chunks, cleaned, section_title, metadata)
        else:
            paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
            current = ""
            for para in paragraphs:
                candidate = f"{current}\n\n{para}".strip() if current else para
                if len(candidate) <= max_chars:
                    current = candidate
                else:
                    if current:
                        add_chunk(chunks, current, section_title, metadata)
                        tail = current[-overlap:].strip()
                        current = f"{tail}\n\n{para}".strip() if tail else para
                    else:
                        # Single paragraph larger than max_chars
                        add_chunk(chunks, para, section_title, metadata)
                        current = ""
            # ending condition
            if current:
                add_chunk(chunks, current, section_title, metadata)

    return chunks


def chunk_document(content: str, metadata: LoreMetadata) -> list[LoreChunk]:
    if metadata.doc_type == DocType.CHARACTER:
        return chunk_character_or_npc(content, metadata)
    return chunk_narrative_or_rules(content, metadata)
