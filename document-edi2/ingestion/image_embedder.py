"""
image_embedder.py
-----------------
True Multimodal Embedding using OpenAI CLIP.
Model: sentence-transformers/clip-ViT-B-32
Downloads once (~600MB), then runs locally.

IMPORTANT: Model is loaded lazily on first use.
           DO NOT load at module import time.
"""

import logging
import os
from typing import List

logger = logging.getLogger(__name__)

MODEL_NAME = "sentence-transformers/clip-ViT-B-32"


class ImageEmbedder:
    """CLIP embedding wrapper with lazy loading and fallback."""

    _instance = None
    _model = None
    _loaded = False
    _load_failed = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def _load(self) -> bool:
        """Attempt to load CLIP. Returns True if loaded successfully."""
        if self._loaded:
            return True
        if self._load_failed:
            return False
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading CLIP model: {MODEL_NAME} (first use only)...")
            try:
                self._model = SentenceTransformer(MODEL_NAME, local_files_only=True)
            except Exception as e:
                logger.info(f"Local CLIP load failed ({e}), downloading...")
                self._model = SentenceTransformer(MODEL_NAME)
            self._loaded = True
            logger.info("CLIP model loaded successfully.")
            return True
        except Exception as e:
            self._load_failed = True
            logger.error(f"CLIP failed to load: {e}. Will use text-only fallback.")
            return False

    def embed_text(self, text: str) -> List[float]:
        """Embed text into CLIP's shared vector space (for query-time matching)."""
        if not self._load():
            return self._fallback_text_embed(text)
        try:
            vec = self._model.encode(text, normalize_embeddings=True)
            return vec.tolist()
        except Exception as e:
            logger.error(f"CLIP text encode failed: {e}")
            return self._fallback_text_embed(text)

    def embed_image(self, image_path: str) -> List[float]:
        """Embed an image file into CLIP's shared vector space."""
        if not os.path.exists(image_path):
            logger.warning(f"Image not found: {image_path} — using zero vector.")
            return [0.0] * 512

        if not self._load():
            # Fallback: read BLIP caption from the image_path and embed as text
            return self._fallback_image_embed(image_path)

        try:
            from PIL import Image
            img = Image.open(image_path).convert("RGB")
            vec = self._model.encode(img, normalize_embeddings=True)
            return vec.tolist()
        except Exception as e:
            logger.error(f"CLIP image encode failed for {image_path}: {e}")
            return self._fallback_image_embed(image_path)

    def _fallback_text_embed(self, text: str) -> List[float]:
        """Use MiniLM as fallback text encoder (384-dim padded to 512)."""
        try:
            from sentence_transformers import SentenceTransformer
            try:
                m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
            except Exception:
                m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            vec = m.encode(text, normalize_embeddings=True).tolist()
            # Pad to 512 dims so schema stays consistent
            return (vec + [0.0] * 512)[:512]
        except Exception:
            return [0.0] * 512

    def _fallback_image_embed(self, image_path: str) -> List[float]:
        """
        When CLIP is unavailable, run OCR + BLIP caption on the image
        and embed that as text using MiniLM (padded to 512-dim).
        This gives semantic matching even without CLIP.
        """
        from ingestion.image_captioner import caption_image
        caption = caption_image(image_path)
        if caption:
            return self._fallback_text_embed(caption)
        return [0.0] * 512
