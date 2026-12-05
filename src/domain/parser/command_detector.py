# src/domain/parser/command_detector.py
from __future__ import annotations

from src.domain.bible.models import VoiceCommand

COMMAND_PATTERNS: dict[VoiceCommand, tuple[tuple[str, ...], ...]] = {
    VoiceCommand.NEXT: (
        ("proximo", "versiculo"),
        ("proximo", "verso"),
        ("proximo", "slide"),
        ("passa", "o", "slide"),
        ("avanca", "o", "slide"),
        ("avancar", "slide"),
        ("pode", "passar"),
    ),
    VoiceCommand.PREVIOUS: (
        ("versiculo", "anterior"),
        ("verso", "anterior"),
        ("slide", "anterior"),
        ("volta", "o", "slide"),
        ("volta", "1", "versiculo"),
        ("volta", "um", "versiculo"),
        ("volta", "1", "verso"),
        ("volta", "um", "verso"),
        ("voltar", "1", "versiculo"),
        ("voltar", "um", "versiculo"),
        ("voltar", "slide"),
    ),
    VoiceCommand.CLEAR: (
        ("limpar", "tela"),
        ("limpar", "a", "tela"),
        ("limpa", "a", "tela"),
        ("remover", "projecao"),
        ("tirar", "da", "tela"),
        ("tira", "da", "tela"),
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
