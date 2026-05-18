"""
image_captioner.py — LIGHTWEIGHT VERSION (v3)
-----------------------------------------------
During INGESTION: NO ML models called. Zero blocking.
  - Only stores image paths + nearby text context
  
On-demand (at query time via /ask): 
  - Qwen2-VL called ONLY when user asks about diagrams/figures

detect_figure_label() kept as a pure regex utility (fast, no models).
"""

import logging
import os
import re
from typing import Optional

logger = logging.getLogger(__name__)


def caption_image(image_path: str, context_hint: str = "") -> str:
    """
    FAST ingestion-time caption: NO ML models.
    Returns the nearby text context only.
    Qwen2-VL runs ON-DEMAND at query time, not here.
    """
    # Return context hint if available — it's the nearby page text which is good enough
    if context_hint and len(context_hint.strip()) > 5:
        return context_hint.strip()[:500]
    return f"Image: {os.path.basename(image_path)}"


def caption_image_simple(image_path: str) -> str:
    """Quick caption — just returns filename for now."""
    return f"Image: {os.path.basename(image_path)}"


def detect_figure_label(text: str) -> Optional[str]:
    """
    Detect figure labels like 'Fig 1', 'Figure 2.3', 'Fig. 5-1' from surrounding text.
    Pure regex — fast, no models. Returns 'fig_1' format or None.
    """
    if not text:
        return None

    patterns = [
        r'(?:fig(?:ure)?\.?\s*)(\d+(?:[.\-]\d+)?)',
        r'(?:diagram\.?\s*)(\d+(?:[.\-]\d+)?)',
        r'(?:chart\.?\s*)(\d+(?:[.\-]\d+)?)',
        r'(?:table\.?\s*)(\d+(?:[.\-]\d+)?)',
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            num = match.group(1)
            prefix = "fig"
            if "table" in text.lower():
                prefix = "table"
            elif "diagram" in text.lower():
                prefix = "diagram"
            elif "chart" in text.lower():
                prefix = "chart"
            return f"{prefix}_{num}".replace("-", "_")

    return None
