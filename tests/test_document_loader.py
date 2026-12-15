"""Unit tests for PDF and DOCX validation and text extraction."""

from __future__ import annotations

import io
import unittest

from docx import Document as DocxDocument

from src.document_loader import (
    DocumentExtractionError,
    EmptyDocumentError,
    UnsupportedFileFormatError,
    load_document,
)


def build_minimal_pdf(pages_text: list[str]) -> bytes:
    """Construct a valid uncompressed PDF containing the supplied page strings."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Helvetica Font, then pairs of (Page, Content)
    page_ids: list[int] = []
    next_id = 4
    page_objects: list[tuple[int, int, bytes]] = []

    for text in pages_text:
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_ids.append(page_id)
        escaped = (
            text.replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )
        stream_data = (
            f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET"
            if text.strip()
            else ""
        ).encode("latin-1")
        page_objects.append((page_id, content_id, stream_data))

    kids_ref = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_ref}] /Count {len(page_ids)} >>\nendobj\n".encode(
            "ascii"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for page_id, content_id, stream_data in page_objects:
        objects.append(
            (
                f"{page_id} 0 obj\n"
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
                f"endobj\n"
            ).encode("ascii")
        )
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("ascii")
            + stream_data
            + b"\nendstream\nendobj\n"
        )

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


def build_docx_bytes(
    headings_and_paras: list[tuple[str | None, str]],
    table_rows: list[list[str]] | None = None,
) -> bytes:
    """Build an in-memory .docx document with headings, paragraphs, and an optional table."""
    doc = DocxDocument()
    for style, text in headings_and_paras:
        if style:
            doc.add_heading(text, level=1)
        else:
            doc.add_paragraph(text)
    if table_rows:
        tbl = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = val
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class DocumentLoaderTests(unittest.TestCase):
    def test_extracts_multipage_pdf_with_page_labels(self) -> None:
        pdf_bytes = build_minimal_pdf(
            ["Quarterly revenue reached 4.2 million dollars.", "Customer churn dropped to 2.1 percent."]
        )
        loaded = load_document("annual_report.pdf", pdf_bytes)
        self.assertEqual(loaded.filename, "annual_report.pdf")
        self.assertEqual(loaded.file_type, "pdf")
        self.assertEqual(loaded.page_count, 2)
        self.assertEqual(len(loaded.segments), 2)
        self.assertEqual(loaded.segments[0].label, "Page 1")
        self.assertIn("4.2 million", loaded.segments[0].text)
        self.assertEqual(loaded.segments[1].label, "Page 2")
        self.assertIn("2.1 percent", loaded.segments[1].text)

    def test_extracts_docx_paragraphs_and_tables(self) -> None:
        docx_bytes = build_docx_bytes(
            headings_and_paras=[
                ("Heading 1", "Deployment Policy"),
                (None, "All releases require automated test verification."),
            ],
            table_rows=[
                ["Environment", "Owner"],
                ["Production", "Platform Team"],
            ],
        )
        loaded = load_document("policy.docx", docx_bytes)
        self.assertEqual(loaded.file_type, "docx")
        self.assertIsNone(loaded.page_count)
        self.assertEqual(len(loaded.segments), 1)
        self.assertIn("Deployment Policy", loaded.segments[0].label)
        self.assertIn("automated test verification", loaded.segments[0].text)
        self.assertIn("Production | Platform Team", loaded.segments[0].text)

    def test_rejects_empty_and_unsupported_files(self) -> None:
        with self.assertRaises(EmptyDocumentError):
            load_document("empty.pdf", b"")

        with self.assertRaises(UnsupportedFileFormatError):
            load_document("notes.txt", b"plain text content")

        with self.assertRaises(UnsupportedFileFormatError):
            load_document("legacy.doc", b"\xd0\xcf\x11\xe0dummy")

    def test_rejects_corrupt_and_blank_text_documents(self) -> None:
        with self.assertRaises(DocumentExtractionError):
            load_document("fake.pdf", b"not actually a pdf")

        with self.assertRaises(DocumentExtractionError):
            load_document("fake.docx", b"not a zip archive")

        blank_pdf = build_minimal_pdf(["   ", ""])
        with self.assertRaises(EmptyDocumentError):
            load_document("blank.pdf", blank_pdf)

        blank_docx = build_docx_bytes([(None, "   ")])
        with self.assertRaises(EmptyDocumentError):
            load_document("blank.docx", blank_docx)


if __name__ == "__main__":
    unittest.main()
