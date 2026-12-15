"""Document validation and text extraction for PDF (.pdf) and Word (.docx) files."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from src.config import SUPPORTED_EXTENSIONS


class DocumentProcessingError(Exception):
    """Base error for document validation and text extraction."""


class UnsupportedFileFormatError(DocumentProcessingError):
    """Raised when an uploaded file has an unsupported format."""


class EmptyDocumentError(DocumentProcessingError):
    """Raised when a file is empty or contains no extractable text."""


class DocumentExtractionError(DocumentProcessingError):
    """Raised when a supported document cannot be parsed or decrypted."""


@dataclass(frozen=True)
class ExtractedSegment:
    """A page (PDF) or logical section (DOCX) extracted from a document."""

    label: str
    text: str
    page_number: int | None = None


@dataclass(frozen=True)
class LoadedDocument:
    """Validated and extracted document ready for chunking and indexing."""

    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    page_count: int | None
    segments: tuple[ExtractedSegment, ...]
    content_hash: str

    @property
    def total_chars(self) -> int:
        return sum(len(seg.text) for seg in self.segments)


def normalize_text(raw_text: str) -> str:
    """Normalize line endings, whitespace, and control characters while preserving structure."""
    if not raw_text:
        return ""
    text = raw_text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _extract_pdf(data: bytes, filename: str) -> tuple[int, list[ExtractedSegment]]:
    """Extract text page-by-page from a PDF byte payload using pypdf."""
    if b"%PDF" not in data[:1024]:
        raise DocumentExtractionError(
            f"'{filename}' does not appear to be a valid PDF file."
        )

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    raise DocumentExtractionError(
                        f"'{filename}' is password-protected and cannot be read."
                    )
            except DocumentExtractionError:
                raise
            except Exception as exc:
                raise DocumentExtractionError(
                    f"'{filename}' is encrypted and could not be decrypted."
                ) from exc

        total_pages = len(reader.pages)
        if total_pages == 0:
            raise EmptyDocumentError(f"'{filename}' contains zero pages.")

        segments: list[ExtractedSegment] = []
        for idx, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text() or ""
            except Exception as exc:
                raise DocumentExtractionError(
                    f"Failed to extract text from page {idx} of '{filename}': {exc}"
                ) from exc
            cleaned = normalize_text(raw)
            if cleaned:
                segments.append(
                    ExtractedSegment(
                        label=f"Page {idx}",
                        text=cleaned,
                        page_number=idx,
                    )
                )
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            f"Could not read PDF '{filename}': {exc}"
        ) from exc

    if not segments:
        raise EmptyDocumentError(
            f"No extractable text was found in '{filename}'. "
            "If it is a scanned PDF, please run OCR first."
        )
    return total_pages, segments


def _extract_table_markdown(table: Table) -> str:
    """Convert a python-docx Table into readable pipe-delimited rows."""
    rows_out: list[str] = []
    for row in table.rows:
        seen_cells: set[int] = set()
        cells: list[str] = []
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_cells:
                continue
            seen_cells.add(tc_id)
            cell_text = re.sub(r"\s+", " ", cell.text or "").strip()
            cells.append(cell_text)
        if any(cells):
            rows_out.append(" | ".join(cells))
    return "\n".join(rows_out)


def _extract_docx(data: bytes, filename: str) -> tuple[None, list[ExtractedSegment]]:
    """Extract paragraphs and tables in reading order from a DOCX file."""
    if data[:4] == b"\xd0\xcf\x11\xe0":
        raise UnsupportedFileFormatError(
            f"'{filename}' appears to be a legacy binary .doc file. "
            "Please save or convert it to .docx."
        )
    if data[:2] != b"PK":
        raise DocumentExtractionError(
            f"'{filename}' does not appear to be a valid .docx archive."
        )

    try:
        doc = DocxDocument(io.BytesIO(data))
        blocks: list[tuple[bool, str]] = []
        for child in doc.element.body:
            tag = child.tag
            if tag.endswith("}p"):
                para = Paragraph(child, doc)
                text = normalize_text(para.text)
                if not text:
                    continue
                style_name = (para.style.name if para.style else "") or ""
                is_heading = style_name.lower().startswith("heading")
                if is_heading:
                    level_match = re.search(r"(\d+)", style_name)
                    level = min(int(level_match.group(1)), 4) if level_match else 1
                    text = f"{'#' * level} {text}"
                blocks.append((is_heading, text))
            elif tag.endswith("}tbl"):
                table_text = _extract_table_markdown(Table(child, doc))
                if table_text:
                    blocks.append((False, table_text))
    except DocumentProcessingError:
        raise
    except Exception as exc:
        raise DocumentExtractionError(
            f"Could not read Word document '{filename}': {exc}"
        ) from exc

    if not blocks:
        raise EmptyDocumentError(
            f"No extractable text was found in '{filename}'."
        )

    # Group blocks under top-level headings to preserve meaningful section references
    segments: list[ExtractedSegment] = []
    current_label = "Document"
    current_parts: list[str] = []
    section_index = 0

    for is_heading, block_text in blocks:
        if is_heading and current_parts:
            segments.append(
                ExtractedSegment(
                    label=current_label,
                    text="\n\n".join(current_parts),
                    page_number=None,
                )
            )
            current_parts = []
        if is_heading:
            section_index += 1
            heading_title = block_text.lstrip("#").strip()
            short_title = (
                f"{heading_title[:36]}..." if len(heading_title) > 36 else heading_title
            )
            current_label = f"Section {section_index}: {short_title}"
        current_parts.append(block_text)

    if current_parts:
        segments.append(
            ExtractedSegment(
                label=current_label,
                text="\n\n".join(current_parts),
                page_number=None,
            )
        )

    return None, segments


def load_document(filename: str, data: bytes) -> LoadedDocument:
    """Validate and extract text segments from raw PDF or DOCX bytes."""
    clean_name = Path(filename).name.strip()
    if not clean_name:
        raise DocumentProcessingError("Uploaded file is missing a filename.")

    if not data:
        raise EmptyDocumentError(f"'{clean_name}' is empty (0 bytes).")

    ext = Path(clean_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported_list = ", ".join(SUPPORTED_EXTENSIONS)
        raise UnsupportedFileFormatError(
            f"Unsupported format '{ext or 'unknown'}' for '{clean_name}'. "
            f"Supported formats: {supported_list}."
        )

    if ext == ".pdf":
        page_count, segments = _extract_pdf(data, clean_name)
        file_type = "pdf"
    else:
        page_count, segments = _extract_docx(data, clean_name)
        file_type = "docx"

    content_hash = hashlib.sha256(data).hexdigest()
    return LoadedDocument(
        doc_id=content_hash[:16],
        filename=clean_name,
        file_type=file_type,
        size_bytes=len(data),
        page_count=page_count,
        segments=tuple(segments),
        content_hash=content_hash,
    )
