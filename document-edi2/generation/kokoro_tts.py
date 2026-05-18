import os
import requests
from io import BytesIO
import logging

logger = logging.getLogger(__name__)

# Kokoro TTS default API port (FastAPI standard)
KOKORO_API_URL = os.getenv("KOKORO_API_URL", "http://localhost:8880/v1/audio/speech")

def synthesize_speech(text: str, voice: str = "af_bella", speed: float = 1.0) -> bytes:
    """
    Synthesize speech using Kokoro TTS (local API) with fallback to gTTS.
    Returns audio bytes (mp3 or wav).
    """
    if not text.strip():
        return b""

    # Attempt to use Kokoro TTS
    try:
        payload = {
            "model": "kokoro",
            "input": text,
            "voice": voice,
            "response_format": "mp3",
            "speed": speed
        }
        res = requests.post(KOKORO_API_URL, json=payload, timeout=5.0)
        if res.status_code == 200:
            return res.content
        else:
            logger.warning(f"Kokoro TTS API returned {res.status_code}: {res.text}. Falling back.")
    except Exception as e:
        logger.warning(f"Kokoro TTS not available at {KOKORO_API_URL}: {e}. Falling back to gTTS.")

    # Fallback: gTTS
    try:
        from gtts import gTTS
        tts = gTTS(text=text, lang="en", slow=(speed < 0.9))
        fp = BytesIO()
        tts.write_to_fp(fp)
        return fp.getvalue()
    except ImportError:
        logger.error("gTTS not installed, cannot synthesize speech.")
        return b""
    except Exception as e:
        logger.error(f"Fallback gTTS failed: {e}")
        return b""
