"""
vision_analyzer.py — True Visual Intelligence
-----------------------------------------------
Uses Qwen2-VL via OpenRouter to ACTUALLY SEE and understand:
  - Flowcharts, UML diagrams, activity diagrams
  - System architecture diagrams
  - Tables embedded as images
  - Any visual content in documents

This is the KEY upgrade: instead of relying on weak BLIP captions,
we send the actual image to a multimodal LLM that can read arrows,
boxes, labels, and explain the full structure.
"""

import base64
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# ─── Lazy-loaded OpenRouter client ────────────────────────────────────────────
_client = None
_model_loaded = False
_model_failed = False

def _load_model():
    """Lazy-load OpenRouter client for Qwen2-VL."""
    global _client, _model_loaded, _model_failed
    if _model_loaded or _model_failed:
        return

    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        _model_failed = True
        logger.warning("OPENROUTER_API_KEY not set. Vision analysis disabled.")
        return

    try:
        from openai import OpenAI
        _client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
        _model_loaded = True
        logger.info("OpenRouter Qwen2-VL client loaded.")
    except Exception as e:
        _model_failed = True
        logger.error(f"Failed to load OpenRouter client: {e}")

def _encode_image(image_path: str) -> str:
    """Encode an image file to a base64 string."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def analyze_image_for_ingestion(image_path: str, context_text: str = "") -> Optional[str]:
    """
    Deep visual analysis for PDF ingestion pipeline.
    Runs ONCE per image at upload time. Result is stored in ChromaDB.
    """
    _load_model()
    if not _model_loaded:
        return None

    if not os.path.exists(image_path):
        return None

    try:
        base64_image = _encode_image(image_path)
        ctx = f"\nCONTEXT FROM THE SAME PAGE:\n{context_text[:600]}\n" if context_text else ""

        prompt = (
            "You are an expert technical document analyst. Study this image carefully and provide "
            "a comprehensive, structured analysis.\n"
            f"{ctx}\n"
            "ANALYSIS INSTRUCTIONS:\n\n"
            "1. VISUAL TYPE: What kind of visual is this?\n"
            "2. COMPLETE TEXT EXTRACTION: List EVERY piece of text visible in the image.\n"
            "3. STRUCTURE & FLOW: Describe the structure in detail (flowcharts, UML, charts).\n"
            "4. RELATIONSHIPS: Explain how elements connect (arrows, inputs, outputs).\n"
            "5. PURPOSE: What is the main message or purpose of this visual?\n"
            "Be thorough and precise. Use the exact text/labels visible in the image."
        )

        response = _client.chat.completions.create(
            model="qwen/qwen-2-vl-72b-instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}",
                            },
                        },
                    ],
                }
            ],
            temperature=0.1,
            max_tokens=2000
        )

        result = response.choices[0].message.content.strip()
        logger.info(f"  [VISION-INGEST] {os.path.basename(image_path)}: {result[:100]}...")
        return result

    except Exception as e:
        logger.warning(f"  [VISION-INGEST] Failed on {os.path.basename(image_path)}: {e}")
        return None

def analyze_image(image_path: str, user_question: str = "", context_text: str = "") -> Optional[str]:
    """
    Send an image to Qwen2-VL for deep understanding.
    """
    _load_model()
    if not _model_loaded:
        return None

    if not os.path.exists(image_path):
        logger.warning(f"Image not found: {image_path}")
        return None

    try:
        base64_image = _encode_image(image_path)

        if user_question:
            prompt = _build_prompt(user_question, context_text)
        else:
            prompt = _default_prompt(context_text)

        response = _client.chat.completions.create(
            model="qwen/qwen-2-vl-72b-instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}",
                            },
                        },
                    ],
                }
            ],
            temperature=0.3,
            max_tokens=1500
        )

        result = response.choices[0].message.content.strip()
        logger.info(f"  [VISION] Analyzed {os.path.basename(image_path)}: {result[:80]}...")
        return result

    except Exception as e:
        logger.error(f"Qwen2-VL analysis failed for {image_path}: {e}")
        return None

def _build_prompt(user_question: str, context_text: str = "") -> str:
    """Build a targeted prompt based on the user's question."""
    base = (
        "You are an expert document analyst. Analyze this image from a technical document.\n\n"
        f"USER'S QUESTION: {user_question}\n\n"
    )

    if context_text:
        base += f"SURROUNDING TEXT FROM THE SAME PAGE:\n{context_text[:500]}\n\n"

    base += (
        "INSTRUCTIONS:\n"
        "1. Identify the type (UML, flowchart, architecture, etc.)\n"
        "2. List ALL components/boxes/nodes visible\n"
        "3. Describe the flow: arrows, connections, data movement\n"
        "4. Explain each step in order\n"
        "5. Answer the user's question directly using what you see\n"
        "6. Structure your answer with bullet points and clear headings\n"
    )
    return base

def _default_prompt(context_text: str = "") -> str:
    """Default prompt for general image analysis."""
    prompt = (
        "Analyze this image from a technical document in detail.\n\n"
    )
    if context_text:
        prompt += f"CONTEXT FROM THE SAME PAGE:\n{context_text[:500]}\n\n"

    prompt += (
        "Provide:\n"
        "1. What type of visual is this? (diagram, flowchart, table, chart, photo, etc.)\n"
        "2. Describe ALL visible components, labels, and text\n"
        "3. If it shows a process/flow, explain each step in order\n"
        "4. If it shows architecture, explain each layer/component\n"
        "5. Summarize the key message this visual communicates\n"
    )
    return prompt

def is_vision_available() -> bool:
    """Check if Qwen2-VL via OpenRouter is configured and available."""
    _load_model()
    return _model_loaded
