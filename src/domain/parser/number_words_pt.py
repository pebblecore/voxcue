# src/domain/parser/number_words_pt.py
from __future__ import annotations

UNITS: dict[str, int] = {
    "um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4,
    "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9,
}
TEENS: dict[str, int] = {
    "dez": 10, "onze": 11, "doze": 12, "treze": 13, "quatorze": 14, "catorze": 14,
    "quinze": 15, "dezesseis": 16, "dezessete": 17, "dezoito": 18, "dezenove": 19,
}
TENS: dict[str, int] = {
    "vinte": 20, "trinta": 30, "quarenta": 40, "cinquenta": 50,
    "sessenta": 60, "setenta": 70, "oitenta": 80, "noventa": 90,
}
ORDINALS: dict[str, int] = {
    "primeira": 1, "primeiro": 1,
    "segunda": 2, "segundo": 2,
    "terceira": 3, "terceiro": 3,
}


def convert_spoken_numbers(tokens: list[str]) -> list[str]:
    """Converte numerais cardinais (1..199) e ordinais (1..3) em strings de inteiros."""
    out: list[str] = []
    i = 0
    n = len(tokens)

    while i < n:
        tok = tokens[i]

        if tok.isdigit():
            out.append(str(int(tok)))
            i += 1
            continue

        if tok in ORDINALS:
            out.append(str(ORDINALS[tok]))
            i += 1
            continue

        if tok == "cem":
            out.append("100")
            i += 1
            continue

        if tok == "cento":
            total = 100
            i += 1
            if i + 1 < n and tokens[i] == "e":
                nxt = tokens[i + 1]
                if nxt in TEENS:
                    total += TEENS[nxt]
                    i += 2
                elif nxt in TENS:
                    total += TENS[nxt]
                    i += 2
                    if i + 1 < n and tokens[i] == "e" and tokens[i + 1] in UNITS:
                        total += UNITS[tokens[i + 1]]
                        i += 2
                elif nxt in UNITS:
                    total += UNITS[nxt]
                    i += 2
            out.append(str(total))
            continue

        if tok in TENS:
            total = TENS[tok]
            i += 1
            if i + 1 < n and tokens[i] == "e" and tokens[i + 1] in UNITS:
                total += UNITS[tokens[i + 1]]
                i += 2
            out.append(str(total))
            continue

        if tok in TEENS:
            out.append(str(TEENS[tok]))
            i += 1
            continue

        if tok in UNITS:
            out.append(str(UNITS[tok]))
            i += 1
            continue

        out.append(tok)
        i += 1

    return out
