"""Utilities for working with Google Cloud TTS voice names and models."""

from typing import Optional

# Gemini TTS model options (short-name voices: Aoede, Kore, Achernar, etc.)
GEMINI_TTS_MODELS: list[str] = [
    "gemini-2.5-flash-tts",             # default — no extra IAM permissions required
    "gemini-2.5-pro-tts",               # higher quality — requires aiplatform.endpoints.predict
    "gemini-2.5-flash-lite-preview-tts",# lightweight preview
    "gemini-3.1-flash-tts-preview",     # newest preview
]
GEMINI_TTS_DEFAULT_MODEL = GEMINI_TTS_MODELS[0]

# Ordered most-specific first so substrings don't shadow each other.
_MODEL_KEYWORDS: list[tuple[str, str]] = [
    ("chirp3-hd", "chirp3-hd"),
    ("chirp", "chirp"),
    ("journey", "journey"),
    ("studio", "studio"),
    ("neural2", "neural2"),
    ("wavenet", "wavenet"),
    ("standard", "standard"),
    ("polyglot", "polyglot"),
]


def infer_model_name(
    voice_name: str,
    gemini_model: str = GEMINI_TTS_DEFAULT_MODEL,
) -> Optional[str]:
    """Return the VoiceSelectionParams.model_name required for *voice_name*, or None.

    Short-name voices (no hyphens, e.g. "Aoede", "Achernar") are Gemini TTS
    voices that the API refuses without a model specified. *gemini_model* controls
    which Gemini model to use for those voices. Named voices like "en-US-Neural2-A"
    embed the model type in the name itself and ignore *gemini_model*.
    """
    lower = voice_name.lower()
    for keyword, model in _MODEL_KEYWORDS:
        if keyword in lower:
            return model
    # Short single-word names are Gemini TTS voices (Aoede, Achernar, Zephyr, etc.)
    if "-" not in voice_name:
        return gemini_model
    return None
