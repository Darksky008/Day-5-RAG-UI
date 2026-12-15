"""Dense text embedding generator backed by sentence-transformers."""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from src.config import EMBEDDING_MODEL_NAME

# Suppress noisy Windows symlink warnings from huggingface_hub
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class EmbeddingGenerator:
    """Generates L2-normalized float32 embeddings for document chunks and queries."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                # Prefer cached local model first so restarts are fast and offline-safe
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of texts into normalized 2D float32 vectors."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        model = self._get_model()
        vectors = model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a normalized 1D float32 vector."""
        vectors = self.embed_texts([query])
        return vectors[0]
