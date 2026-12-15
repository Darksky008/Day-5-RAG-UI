"""Integration and unit tests for chunking, embeddings, vector store, and RAG retrieval."""

from __future__ import annotations

import unittest

from src.embeddings import EmbeddingGenerator
from src.rag_pipeline import RAGPipeline
from src.text_splitter import split_text_with_overlap
from src.vector_store import InMemoryVectorStore
from tests.test_document_loader import build_docx_bytes, build_minimal_pdf


class RAGPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.embedder = EmbeddingGenerator()
        cls.pipeline = RAGPipeline(embedder=cls.embedder, chunk_size=300, chunk_overlap=50)

    def test_text_splitter_respects_bounds_and_overlap(self) -> None:
        paragraph = " ".join([f"Sentence number {i} contains useful policy context." for i in range(25)])
        chunks = split_text_with_overlap(paragraph, chunk_size=240, chunk_overlap=45)
        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 240)
            self.assertTrue(chunk.strip())

    def test_ingest_retrieve_and_remove_documents(self) -> None:
        store = InMemoryVectorStore()
        pdf_bytes = build_minimal_pdf(
            [
                "Apollo Refund Policy: Customers can request a full refund within 30 calendar days of purchase.",
                "Support Hours: Our technical engineering desk operates Monday through Friday from 9am to 6pm UTC.",
            ]
        )
        docx_bytes = build_docx_bytes(
            headings_and_paras=[
                ("Heading 1", "Architecture Notes"),
                (None, "The payment microservice uses PostgreSQL 16 and Redis caching."),
            ]
        )

        pdf_info, dup_pdf = self.pipeline.ingest_document("refund_policy.pdf", pdf_bytes, store)
        docx_info, dup_docx = self.pipeline.ingest_document("arch.docx", docx_bytes, store)
        self.assertFalse(dup_pdf)
        self.assertFalse(dup_docx)
        self.assertGreaterEqual(store.chunk_count, 3)

        # Duplicate upload detection
        _, is_dup = self.pipeline.ingest_document(
            "refund_policy.pdf",
            pdf_bytes,
            store,
            existing_doc_ids=[pdf_info.doc_id, docx_info.doc_id],
        )
        self.assertTrue(is_dup)

        # Specific semantic query matches the right PDF page
        refund_hits = self.pipeline.retrieve("How many days do customers have for a refund?", store)
        self.assertTrue(refund_hits)
        self.assertEqual(refund_hits[0].chunk.filename, "refund_policy.pdf")
        self.assertEqual(refund_hits[0].chunk.location_label, "Page 1")
        self.assertIn("30 calendar days", refund_hits[0].chunk.text)

        # Cross-document query matches DOCX
        db_hits = self.pipeline.retrieve("Which database does the payment microservice use?", store)
        self.assertTrue(db_hits)
        self.assertEqual(db_hits[0].chunk.filename, "arch.docx")
        self.assertIn("PostgreSQL 16", db_hits[0].chunk.text)

        # Summary query returns representative chunks across documents
        summary_hits = self.pipeline.retrieve("Summarize these documents", store)
        self.assertTrue(summary_hits)

        # Out-of-scope query returns no high-confidence hits
        unrelated_hits = self.pipeline.retrieve("What is the recipe for chocolate soufflé?", store)
        self.assertEqual(unrelated_hits, [])

        # Removing PDF leaves only DOCX chunks
        removed_count = store.remove_document(pdf_info.doc_id)
        self.assertGreater(removed_count, 0)
        self.assertEqual(store.document_ids, [docx_info.doc_id])
        self.assertEqual(
            self.pipeline.retrieve("refund within 30 calendar days", store),
            [],
        )


if __name__ == "__main__":
    unittest.main()
