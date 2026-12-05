# src/domain/parser/number_words_pt.py
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

UNITS: dict[str, int] = {
    "um": 1,
    "uma": 1,
    "dois": 2,
    "duas": 2,
    "tres": 3,
    "quatro": 4,
    "cinco": 5,
    "seis": 6,
    "sete": 7,
    "oito": 8,
    "nove": 9,
}
TEENS: dict[str, int] = {
    "dez": 10,
    "onze": 11,
    "doze": 12,
    "treze": 13,
    "quatorze": 14,
    "catorze": 14,
    "quinze": 15,
    "dezesseis": 16,
    "dezessete": 17,
    "dezoito": 18,
    "dezenove": 19,
}
TENS: dict[str, int] = {
    "vinte": 20,
    "trinta": 30,
    "quarenta": 40,
    "cinquenta": 50,
    "sessenta": 60,
    "setenta": 70,
    "oitenta": 80,
    "noventa": 90,
}
ORDINALS: dict[str, int] = {
    "primeira": 1,
    "primeiro": 1,
    "segunda": 2,
    "segundo": 2,
    "terceira": 3,
    "terceiro": 3,
}


class NumberKind(StrEnum):
    DIGIT = "DIGIT"
    ORDINAL = "ORDINAL"
    UNIT = "UNIT"
    TEEN = "TEEN"
    TEN = "TEN"
    HUNDRED_OPEN = "HUNDRED_OPEN"
    HUNDRED_TEN_OPEN = "HUNDRED_TEN_OPEN"
    COMPLETE = "COMPLETE"


@dataclass(frozen=True, slots=True)
class SpokenToken:
    """Token normalizado com metadados posicionais de numeral falado."""

    text: str
    number: int | None = None
    kind: NumberKind | None = None
    raw_text: str = ""


def tokenize_spoken_numbers(tokens: list[str]) -> list[SpokenToken]:
    """Converte numerais cardinais (1..199) e ordinais (1..3) preservando estrutura."""
    out: list[SpokenToken] = []
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]

        if tok.isdigit():
            val = int(tok)
            out.append(SpokenToken(text=str(val), number=val, kind=NumberKind.DIGIT, raw_text=tok))
            i += 1
            continue

        if tok in ORDINALS:
            val = ORDINALS[tok]
            out.append(
                SpokenToken(text=str(val), number=val, kind=NumberKind.ORDINAL, raw_text=tok)
            )
            i += 1
            continue

        if tok == "cem":
            out.append(SpokenToken(text="100", number=100, kind=NumberKind.COMPLETE, raw_text=tok))
            i += 1
            continue

        if tok == "cento":
            total = 100
            kind = NumberKind.HUNDRED_OPEN
            i += 1
            if i + 1 < n and tokens[i] == "e":
                nxt = tokens[i + 1]
                if nxt in TEENS:
                    total += TEENS[nxt]
                    kind = NumberKind.COMPLETE
                    i += 2
                elif nxt in TENS:
                    total += TENS[nxt]
                    i += 2
                    if i + 1 < n and tokens[i] == "e" and tokens[i + 1] in UNITS:
                        total += UNITS[tokens[i + 1]]
                        kind = NumberKind.COMPLETE
                        i += 2
                    else:
                        kind = NumberKind.HUNDRED_TEN_OPEN
                elif nxt in UNITS:
                    total += UNITS[nxt]
                    kind = NumberKind.COMPLETE
                    i += 2
            out.append(SpokenToken(text=str(total), number=total, kind=kind, raw_text=tok))
            continue

        if tok in TENS:
            total = TENS[tok]
            kind = NumberKind.TEN
            i += 1
            if i + 1 < n and tokens[i] == "e" and tokens[i + 1] in UNITS:
                total += UNITS[tokens[i + 1]]
                kind = NumberKind.COMPLETE
                i += 2
            out.append(SpokenToken(text=str(total), number=total, kind=kind, raw_text=tok))
            continue

        if tok in TEENS:
            val = TEENS[tok]
            out.append(SpokenToken(text=str(val), number=val, kind=NumberKind.TEEN, raw_text=tok))
            i += 1
            continue

        if tok in UNITS:
            val = UNITS[tok]
            out.append(SpokenToken(text=str(val), number=val, kind=NumberKind.UNIT, raw_text=tok))
            i += 1
            continue

        out.append(SpokenToken(text=tok, raw_text=tok))
        i += 1

    return out


def convert_spoken_numbers(tokens: list[str]) -> list[str]:
    """Converte numerais cardinais (1..199) e ordinais (1..3) em strings de inteiros."""
    return [tok.text for tok in tokenize_spoken_numbers(tokens)]
