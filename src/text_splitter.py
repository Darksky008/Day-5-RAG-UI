"""Structure-aware recursive text chunking with overlap and source metadata."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import CHUNK_OVERLAP_CHARS, CHUNK_SIZE_CHARS
from src.document_loader import LoadedDocument

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", "; ", " ", "")


@dataclass(frozen=True)
class DocumentChunk:
    """A single indexed text chunk linked back to its source document and location."""

    chunk_id: str
    doc_id: str
    filename: str
    file_type: str
    location_label: str
    page_number: int | None
    chunk_index: int
    text: str


def _split_recursive(
    text: str,
    chunk_size: int,
    separators: tuple[str, ...],
) -> list[str]:
    """Recursively split oversized text along the coarsest natural separator available."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= chunk_size or not separators:
        if len(stripped) <= chunk_size:
            return [stripped]
        return [
            stripped[i : i + chunk_size].strip()
            for i in range(0, len(stripped), chunk_size)
            if stripped[i : i + chunk_size].strip()
        ]

    sep = separators[0]
    remaining_seps = separators[1:]
    if not sep:
        return [
            stripped[i : i + chunk_size].strip()
            for i in range(0, len(stripped), chunk_size)
            if stripped[i : i + chunk_size].strip()
        ]

    if sep not in stripped:
        return _split_recursive(stripped, chunk_size, remaining_seps)

    raw_parts = stripped.split(sep)
    pieces: list[str] = []
    # Re-attach sentence punctuation to the preceding piece for natural phrasing
    keep_punctuation = sep in {". ", "? ", "! ", "; "}
    for idx, part in enumerate(raw_parts):
        candidate = part.strip()
        if not candidate:
            continue
        if keep_punctuation and idx < len(raw_parts) - 1:
            candidate = f"{candidate}{sep.strip()}"
        if len(candidate) <= chunk_size:
            pieces.append(candidate)
        else:
            pieces.extend(_split_recursive(candidate, chunk_size, remaining_seps))

    return pieces


def split_text_with_overlap(
    text: str,
    chunk_size: int = CHUNK_SIZE_CHARS,
    chunk_overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[str]:
    """Split text into overlapping chunks bounded by chunk_size."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    pieces = _split_recursive(cleaned, chunk_size, DEFAULT_SEPARATORS)
    if not pieces:
        return []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for piece in pieces:
        joiner_len = 1 if current_parts else 0
        if current_parts and current_len + joiner_len + len(piece) > chunk_size:
            chunk_text = " ".join(current_parts).strip()
            if chunk_text:
                chunks.append(chunk_text)

            # Carry tail pieces as overlap into the next chunk while leaving room for piece
            overlap_parts: list[str] = []
            overlap_len = 0
            for prev_part in reversed(current_parts):
                added = len(prev_part) + (1 if overlap_parts else 0)
                if overlap_len + added > chunk_overlap:
                    break
                if overlap_len + added + 1 + len(piece) > chunk_size:
                    break
                overlap_parts.insert(0, prev_part)
                overlap_len += added

            current_parts = overlap_parts + [piece]
            current_len = sum(len(p) for p in current_parts) + max(0, len(current_parts) - 1)
        else:
            current_parts.append(piece)
            current_len += joiner_len + len(piece)

    if current_parts:
        last_chunk = " ".join(current_parts).strip()
        if last_chunk and (not chunks or last_chunk != chunks[-1]):
            chunks.append(last_chunk)

    return chunks


def chunk_document(
    document: LoadedDocument,
    chunk_size: int = CHUNK_SIZE_CHARS,
    chunk_overlap: int = CHUNK_OVERLAP_CHARS,
) -> list[DocumentChunk]:
    """Split all extracted segments of a LoadedDocument into metadata-rich DocumentChunks."""
    chunks: list[DocumentChunk] = []
    chunk_index = 0
    for segment in document.segments:
        text_chunks = split_text_with_overlap(
            segment.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for text in text_chunks:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document.doc_id}:{chunk_index}",
                    doc_id=document.doc_id,
                    filename=document.filename,
                    file_type=document.file_type,
                    location_label=segment.label,
                    page_number=segment.page_number,
                    chunk_index=chunk_index,
                    text=text,
                )
            )
            chunk_index += 1
    return chunks
