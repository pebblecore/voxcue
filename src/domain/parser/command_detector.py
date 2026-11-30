# src/domain/parser/command_detector.py
from __future__ import annotations

from src.domain.bible.models import VoiceCommand

COMMAND_PATTERNS: dict[VoiceCommand, tuple[tuple[str, ...], ...]] = {
    VoiceCommand.NEXT: (
        ("proximo", "versiculo"),
        ("proximo", "slide"),
        ("passa", "o", "slide"),
        ("pode", "passar"),
    ),
    VoiceCommand.PREVIOUS: (
        ("versiculo", "anterior"),
        ("slide", "anterior"),
        ("volta", "um", "versiculo"),
        ("voltar", "slide"),
    ),
    VoiceCommand.CLEAR: (
        ("limpar", "tela"),
        ("limpa", "a", "tela"),
        ("remover", "projecao"),
        ("tirar", "da", "tela"),
    ),
}


def detect_voice_command(tokens: list[str]) -> VoiceCommand | None:
    n = len(tokens)
    for command, patterns in COMMAND_PATTERNS.items():
        for pat in patterns:
            plen = len(pat)
            for idx in range(0, n - plen + 1):
                if tuple(tokens[idx : idx + plen]) == pat:
                    return command
    return None
