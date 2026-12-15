"""End-to-end RAG ingestion and retrieval orchestration."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol, Sequence

import numpy as np

from src.config import (
    CHUNK_OVERLAP_CHARS,
    CHUNK_SIZE_CHARS,
    MIN_SIMILARITY_SCORE,
    TOP_K_CHUNKS,
)
from src.document_loader import LoadedDocument, load_document
from src.text_splitter import chunk_document
from src.vector_store import InMemoryVectorStore, RetrievedChunk

_FOLLOWUP_PRONOUNS = frozenset(
    {"it", "its", "they", "their", "them", "that", "this", "these", "those", "above"}
)

_SUMMARY_PATTERNS = (
    r"\bsummar(?:ize|ise|y)\b",
    r"\boverview\b",
    r"\bkey\s+(?:points|takeaways|findings|topics|highlights)\b",
    r"\bmain\s+(?:points|ideas|topics|themes)\b",
    r"\btl;?dr\b",
    r"\bwhat\s+is\s+(?:this|the)\s+(?:doc|document|file|pdf|paper|report)\s+about\b",
    r"\bexplain\s+(?:this|the)\s+(?:doc|document|file|pdf)\b",
)


class Embedder(Protocol):
    """Minimal protocol satisfied by EmbeddingGenerator and test doubles."""

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


@dataclass(frozen=True)
class IndexedDocumentInfo:
    """Metadata summary displayed in UI for an uploaded and indexed document."""

    doc_id: str
    filename: str
    file_type: str
    size_bytes: int
    page_count: int | None
    segment_count: int
    chunk_count: int
    uploaded_at: datetime


class RAGPipeline:
    """Coordinates document parsing, chunking, embedding generation, and vector retrieval."""

    def __init__(
        self,
        embedder: Embedder,
        chunk_size: int = CHUNK_SIZE_CHARS,
        chunk_overlap: int = CHUNK_OVERLAP_CHARS,
    ) -> None:
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def ingest_document(
        self,
        filename: str,
        data: bytes,
        vector_store: InMemoryVectorStore,
        existing_doc_ids: Sequence[str] = (),
    ) -> tuple[IndexedDocumentInfo, bool]:
        """Parse, chunk, embed, and index a file into vector_store.

        Returns (IndexedDocumentInfo, already_indexed).
        """
        loaded: LoadedDocument = load_document(filename, data)
        if loaded.doc_id in existing_doc_ids:
            return (
                IndexedDocumentInfo(
                    doc_id=loaded.doc_id,
                    filename=loaded.filename,
                    file_type=loaded.file_type,
                    size_bytes=loaded.size_bytes,
                    page_count=loaded.page_count,
                    segment_count=len(loaded.segments),
                    chunk_count=0,
                    uploaded_at=datetime.now(timezone.utc),
                ),
                True,
            )

        chunks = chunk_document(
            loaded,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        embeddings = self.embedder.embed_texts([chunk.text for chunk in chunks])
        vector_store.add_chunks(chunks, embeddings)

        info = IndexedDocumentInfo(
            doc_id=loaded.doc_id,
            filename=loaded.filename,
            file_type=loaded.file_type,
            size_bytes=loaded.size_bytes,
            page_count=loaded.page_count,
            segment_count=len(loaded.segments),
            chunk_count=len(chunks),
            uploaded_at=datetime.now(timezone.utc),
        )
        return info, False

    def retrieve(
        self,
        query: str,
        vector_store: InMemoryVectorStore,
        previous_user_query: str | None = None,
        top_k: int = TOP_K_CHUNKS,
        min_score: float = MIN_SIMILARITY_SCORE,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant document chunks, blending prior query context for brief follow-ups."""
        cleaned_query = query.strip()
        if not cleaned_query or vector_store.chunk_count == 0:
            return []

        query_vec = self.embedder.embed_query(cleaned_query)
        search_text = cleaned_query

        if previous_user_query and self._is_followup_query(cleaned_query):
            prev_vec = self.embedder.embed_query(previous_user_query.strip())
            blended = (0.78 * query_vec) + (0.22 * prev_vec)
            norm = float(np.linalg.norm(blended))
            if norm > 0:
                query_vec = blended / norm
            search_text = f"{cleaned_query} {previous_user_query.strip()}"

        results = vector_store.search(
            query_embedding=query_vec,
            query_text=search_text,
            top_k=top_k,
            min_score=min_score,
        )
        if not results and self._is_summary_query(cleaned_query):
            return vector_store.sample_representative(top_k=top_k)
        return results

    @staticmethod
    def _is_summary_query(query: str) -> bool:
        lowered = query.lower()
        return any(re.search(pattern, lowered) for pattern in _SUMMARY_PATTERNS)

    @staticmethod
    def _is_followup_query(query: str) -> bool:
        words = re.findall(r"[a-z0-9]+", query.lower())
        if len(words) <= 6:
            return True
        return any(word in _FOLLOWUP_PRONOUNS for word in words)
