"""Per-conversation in-memory vector store for document chunk embeddings."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.config import MIN_SIMILARITY_SCORE, TOP_K_CHUNKS
from src.text_splitter import DocumentChunk

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "of", "on", "or",
        "that", "the", "this", "to", "was", "what", "when", "where",
        "which", "who", "why", "will", "with", "you", "your",
    }
)


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved DocumentChunk paired with its semantic similarity score."""

    chunk: DocumentChunk
    score: float


def _tokenize_keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


class InMemoryVectorStore:
    """Stores normalized chunk embeddings and supports fast cosine-similarity search."""

    def __init__(self) -> None:
        self._chunks: list[DocumentChunk] = []
        self._embeddings: np.ndarray | None = None

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def document_ids(self) -> list[str]:
        seen: list[str] = []
        for chunk in self._chunks:
            if chunk.doc_id not in seen:
                seen.append(chunk.doc_id)
        return seen

    def add_chunks(self, chunks: Sequence[DocumentChunk], embeddings: np.ndarray) -> None:
        """Append new chunks and their normalized embedding matrix to the store."""
        if not chunks:
            return
        emb_matrix = np.asarray(embeddings, dtype=np.float32)
        if emb_matrix.ndim == 1:
            emb_matrix = emb_matrix.reshape(1, -1)
        if len(chunks) != emb_matrix.shape[0]:
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({emb_matrix.shape[0]})."
            )

        # Ensure L2 normalization even if caller passed unnormalized vectors
        norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        emb_matrix = emb_matrix / norms

        self._chunks.extend(chunks)
        if self._embeddings is None or self._embeddings.size == 0:
            self._embeddings = emb_matrix
        else:
            self._embeddings = np.vstack([self._embeddings, emb_matrix])

    def remove_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to doc_id and return how many were removed."""
        if not self._chunks:
            return 0
        keep_indices = [i for i, c in enumerate(self._chunks) if c.doc_id != doc_id]
        removed_count = len(self._chunks) - len(keep_indices)
        if removed_count == 0:
            return 0

        self._chunks = [self._chunks[i] for i in keep_indices]
        if self._chunks and self._embeddings is not None:
            self._embeddings = self._embeddings[keep_indices]
        else:
            self._embeddings = None
        return removed_count

    def clear(self) -> None:
        """Remove all indexed chunks and embeddings."""
        self._chunks.clear()
        self._embeddings = None

    def search(
        self,
        query_embedding: np.ndarray,
        query_text: str = "",
        top_k: int = TOP_K_CHUNKS,
        min_score: float = MIN_SIMILARITY_SCORE,
    ) -> list[RetrievedChunk]:
        """Return up to top_k relevant chunks ranked by cosine similarity (+ subtle lexical tie-break)."""
        if not self._chunks or self._embeddings is None or top_k <= 0:
            return []

        q_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []
        q_vec = q_vec / q_norm

        semantic_scores = self._embeddings @ q_vec
        query_keywords = _tokenize_keywords(query_text) if query_text else set()

        scored: list[tuple[float, float, int]] = []
        for idx, sem_score_raw in enumerate(semantic_scores):
            sem_score = float(sem_score_raw)
            if sem_score < min_score:
                continue
            rank_score = sem_score
            if query_keywords:
                chunk_keywords = _tokenize_keywords(self._chunks[idx].text)
                overlap = len(query_keywords & chunk_keywords) / len(query_keywords)
                # Gentle lexical tie-break helps exact identifiers/numbers rank accurately
                rank_score += 0.08 * overlap
            scored.append((rank_score, sem_score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            RetrievedChunk(chunk=self._chunks[idx], score=sem_score)
            for _, sem_score, idx in scored[:top_k]
        ]

    def sample_representative(self, top_k: int = TOP_K_CHUNKS) -> list[RetrievedChunk]:
        """Return evenly spaced representative chunks across attached documents for summary queries."""
        if not self._chunks or top_k <= 0:
            return []
        total = len(self._chunks)
        if total <= top_k:
            return [RetrievedChunk(chunk=chunk, score=1.0) for chunk in self._chunks]

        indices = sorted({round(i * (total - 1) / (top_k - 1)) for i in range(top_k)})
        return [RetrievedChunk(chunk=self._chunks[idx], score=1.0) for idx in indices]
