# src/domain/parser/normalizer.py
from __future__ import annotations

import unicodedata


def strip_accents_lower(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def tokenize_clean(text: str) -> list[str]:
    """Tokeniza por varredura linear (sem regex), preservando ':' e '-' como separadores."""
    normalized = strip_accents_lower(text)
    tokens: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            tokens.append("".join(buffer))
            buffer.clear()

    for ch in normalized:
        if ch.isalnum():
            buffer.append(ch)
        elif ch in (":", "-"):
            flush()
            tokens.append(ch)
        else:
            flush()
    flush()
    return tokens
