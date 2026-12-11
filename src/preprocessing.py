"""Deterministic text cleaning shared by training, evaluation, and prediction."""
from __future__ import annotations
import re
from html import unescape

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_NON_TEXT_RE = re.compile(r"[^a-z0-9\s']")
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalize one ticket while preserving digits and apostrophes."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = unescape(text)
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" URLTOKEN ", text)
    text = text.lower()
    text = _NON_TEXT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def clean_texts(texts):
    """Clean an iterable of ticket strings."""
    return [clean_text(text) for text in texts]
