"""
embedder.py
-----------
100% FREE local embeddings using sentence-transformers.
Model: all-MiniLM-L6-v2 — fast, lightweight, excellent quality.
Downloads once (~90MB), then runs fully offline on CPU.
"""

import logging
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Best free model: fast on CPU, 384-dim embeddings, excellent semantic quality
# Phase 9: Upgraded to BAAI/bge-small-en-v1.5 for enterprise retrieval
MODEL_NAME = "BAAI/bge-small-en-v1.5"


class Embedder:
    """Singleton embedding model wrapper."""

    _instance = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            logger.info(f"Loading embedding model: {MODEL_NAME}")
            try:
                # Try to load locally first to prevent httpx 'closed client' thread issues
                cls._instance._model = SentenceTransformer(MODEL_NAME, local_files_only=True)
            except Exception as e:
                logger.info(f"Local load failed ({e}), downloading...")
                cls._instance._model = SentenceTransformer(MODEL_NAME)
            logger.info("Embedding model loaded successfully.")
        return cls._instance

    import functools

    @functools.lru_cache(maxsize=1024)
    def _cached_embed(self, text: str) -> tuple:
        if not text or not text.strip():
            return tuple([0.0] * 384)
        vec = self._model.encode(text, normalize_embeddings=True)
        return tuple(vec.tolist())

    def embed(self, text: str) -> List[float]:
        """Embed a single string. Returns a list of floats (cached under the hood)."""
        return list(self._cached_embed(text))

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Embed a list of strings efficiently.
        Uses batched processing so even 10,000 chunks work fine on CPU.
        """
        if not texts:
            return []
        logger.info(f"Embedding {len(texts)} chunks (batch_size={batch_size})...")
        vecs = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 100,
        )
        logger.info(f"Embedding complete.")
        return [v.tolist() for v in vecs]
