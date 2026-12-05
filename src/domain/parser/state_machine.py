# src/domain/parser/state_machine.py
from __future__ import annotations

from enum import StrEnum

from src.domain.bible.catalog import BibleCatalog, BookEntry
from src.domain.bible.models import ParseResult, RejectReason
from src.domain.parser.book_matcher import BookMatcher
from src.domain.parser.command_detector import detect_voice_command
from src.domain.parser.normalizer import tokenize_clean
from src.domain.parser.number_words_pt import (
    NumberKind,
    SpokenToken,
    tokenize_spoken_numbers,
)

CHAPTER_KEYWORDS = frozenset({"capitulo", "cap"})
VERSE_KEYWORDS = frozenset({"versiculo", "versiculos", "verso", "versos", "v"})
RANGE_CONNECTORS = frozenset({"a", "ao", "ate", "-"})
RANGE_INTRO_PREPOSITIONS = frozenset({"do", "da", "dos", "das"})
RANGE_END_ARTICLES = frozenset({"o", "os", "a", "as"})
FILLER_PREPOSITIONS = frozenset({"de", "do", "da", "dos", "das", "no", "na", "em", ":"})
OPEN_COMPOUND_KINDS = frozenset(
    {
        NumberKind.HUNDRED_OPEN,
        NumberKind.HUNDRED_TEN_OPEN,
        NumberKind.TEN,
    }
)


class _State(StrEnum):
    AFTER_BOOK = "AFTER_BOOK"
    AFTER_CHAPTER = "AFTER_CHAPTER"
    AFTER_VERSE_START = "AFTER_VERSE_START"
    EXPECT_VERSE_END = "EXPECT_VERSE_END"


def _is_article_um(tok: SpokenToken) -> bool:
    return tok.kind == NumberKind.UNIT and tok.raw_text in ("um", "uma")


def _can_absorb_unit(
    tokens: list[SpokenToken],
    unit_idx: int,
    *,
    guard_article_um: bool,
) -> bool:
    unit_tok = tokens[unit_idx]
    if unit_tok.kind != NumberKind.UNIT or unit_tok.number is None:
        return False
    if not guard_article_um or not _is_article_um(unit_tok):
        return True
    next_idx = unit_idx + 1
    if next_idx >= len(tokens):
        return True
    nxt = tokens[next_idx].text
    return (
        nxt in RANGE_CONNECTORS or nxt in VERSE_KEYWORDS or nxt in FILLER_PREPOSITIONS or nxt == ":"
    )


def _try_conjunctionless_compound(
    tokens: list[SpokenToken],
    idx: int,
    *,
    guard_article_um: bool,
) -> tuple[int, int] | None:
    """Combina compostos sem 'e' apenas a partir de numerais ainda abertos."""
    tok = tokens[idx]
    if tok.number is None or tok.kind not in OPEN_COMPOUND_KINDS:
        return None
    nxt_idx = idx + 1
    if nxt_idx >= len(tokens):
        return None
    nxt = tokens[nxt_idx]
    if nxt.number is None:
        return None

    if tok.kind == NumberKind.HUNDRED_OPEN:
        if nxt.kind == NumberKind.TEEN:
            return tok.number + nxt.number, nxt_idx + 1
        if nxt.kind == NumberKind.COMPLETE and 21 <= nxt.number <= 99:
            return tok.number + nxt.number, nxt_idx + 1
        if nxt.kind == NumberKind.TEN:
            unit_idx = nxt_idx + 1
            if unit_idx < len(tokens) and _can_absorb_unit(
                tokens, unit_idx, guard_article_um=guard_article_um
            ):
                unit_num = tokens[unit_idx].number
                assert unit_num is not None
                return tok.number + nxt.number + unit_num, unit_idx + 1
            return tok.number + nxt.number, nxt_idx + 1
        if _can_absorb_unit(tokens, nxt_idx, guard_article_um=guard_article_um):
            return tok.number + nxt.number, nxt_idx + 1
        return None

    # HUNDRED_TEN_OPEN (120..190) ou TEN (20..90)
    if _can_absorb_unit(tokens, nxt_idx, guard_article_um=guard_article_um):
        return tok.number + nxt.number, nxt_idx + 1
    return None


def _has_explicit_verse_boundary(tokens: list[SpokenToken], idx: int) -> bool:
    """Verifica se ha marcador explicito de versiculo logo apos um composto no capitulo."""
    if idx >= len(tokens):
        return False
    tok = tokens[idx].text
    if tok in VERSE_KEYWORDS or tok == ":":
        return True
    if tok in RANGE_INTRO_PREPOSITIONS and idx + 1 < len(tokens):
        return tokens[idx + 1].text in VERSE_KEYWORDS or tokens[idx + 1].number is not None
    return False


class TranscriptParser:
    def __init__(self, catalog: BibleCatalog) -> None:
        self._catalog = catalog
        self._matcher = BookMatcher(catalog)

    def parse(self, raw_text: str) -> ParseResult:
        spoken_tokens = tokenize_spoken_numbers(tokenize_clean(raw_text))
        if not spoken_tokens:
            return ParseResult(reject_reason=RejectReason.NO_MATCH)

        token_texts = [tok.text for tok in spoken_tokens]

        # 1. Tenta extrair referencia biblica pela FSM
        best_rejection: ParseResult | None = None
        i = 0
        while i < len(spoken_tokens):
            match = self._matcher.match_at(token_texts, i)
            if match is None:
                i += 1
                continue

            if match.is_ambiguous_tie:
                best_rejection = ParseResult(
                    reject_reason=RejectReason.AMBIGUOUS_BOOK,
                    detail=f"Empate fuzzy no token '{token_texts[i]}'",
                )
                i += 1
                continue

            attempt = self._consume_reference(match.book, spoken_tokens, match.end_idx)
            if attempt.reference is not None:
                return attempt
            if attempt.reject_reason not in (None, RejectReason.NO_MATCH):
                best_rejection = attempt
            i = match.end_idx

        # 2. Se nao ha referencia valida, verifica comando declarativo de navegacao
        cmd = detect_voice_command(token_texts)
        if cmd is not None:
            return ParseResult(command=cmd)

        return best_rejection or ParseResult(reject_reason=RejectReason.NO_MATCH)

    def _consume_reference(
        self, book: BookEntry, tokens: list[SpokenToken], start_pos: int
    ) -> ParseResult:
        state = _State.AFTER_BOOK
        chapter: int | None = None
        verse_start: int | None = None
        verse_end: int | None = None
        saw_chapter_keyword = False
        saw_verse_keyword = False
        saw_colon = False

        idx = start_pos
        while idx < len(tokens):
            tok = tokens[idx]
            text = tok.text

            if state == _State.AFTER_BOOK:
                if text in FILLER_PREPOSITIONS:
                    if text == ":":
                        saw_colon = True
                    idx += 1
                    continue
                if (
                    text == "o"
                    and idx + 1 < len(tokens)
                    and tokens[idx + 1].text in CHAPTER_KEYWORDS
                ):
                    idx += 1
                    continue
                if text in CHAPTER_KEYWORDS:
                    saw_chapter_keyword = True
                    idx += 1
                    continue
                if text in VERSE_KEYWORDS and book.is_single_chapter:
                    chapter = 1
                    saw_verse_keyword = True
                    state = _State.AFTER_CHAPTER
                    idx += 1
                    continue

                compound = _try_conjunctionless_compound(tokens, idx, guard_article_um=False)
                if compound is not None:
                    compound_val, next_idx = compound
                    if _has_explicit_verse_boundary(tokens, next_idx):
                        chapter = compound_val
                        state = _State.AFTER_CHAPTER
                        idx = next_idx
                        continue
                    # Falha fechada: composto sem 'e' no capitulo sem marcador de versiculo
                    return ParseResult(
                        reject_reason=RejectReason.MISSING_CHAPTER_OR_VERSE,
                        detail=(
                            f"Composto ambiguo apos '{book.name}' sem marcador "
                            "explicito de versiculo."
                        ),
                    )

                if tok.number is not None:
                    chapter = tok.number
                    state = _State.AFTER_CHAPTER
                    idx += 1
                    continue
                break

            elif state == _State.AFTER_CHAPTER:
                if text in FILLER_PREPOSITIONS:
                    if text == ":":
                        saw_colon = True
                    idx += 1
                    continue
                if (
                    text in ("o", "os")
                    and idx + 1 < len(tokens)
                    and tokens[idx + 1].text in VERSE_KEYWORDS
                ):
                    idx += 1
                    continue
                if (
                    text == "a"
                    and idx + 2 < len(tokens)
                    and tokens[idx + 1].text == "partir"
                    and tokens[idx + 2].text in ("do", "da", "de")
                ):
                    idx += 2
                    continue
                if text in VERSE_KEYWORDS:
                    saw_verse_keyword = True
                    idx += 1
                    continue
                if (
                    text in RANGE_CONNECTORS
                    and book.is_single_chapter
                    and not book.requires_context_without_verse
                    and not saw_chapter_keyword
                    and chapter is not None
                    and verse_start is None
                    and chapter > 1
                ):
                    verse_start = chapter
                    chapter = 1
                    state = _State.EXPECT_VERSE_END
                    idx += 1
                    continue

                compound = _try_conjunctionless_compound(tokens, idx, guard_article_um=True)
                if compound is not None:
                    verse_start, idx = compound
                    state = _State.AFTER_VERSE_START
                    continue

                if tok.number is not None:
                    verse_start = tok.number
                    state = _State.AFTER_VERSE_START
                    idx += 1
                    continue
                break

            elif state == _State.AFTER_VERSE_START:
                if text in FILLER_PREPOSITIONS:
                    idx += 1
                    continue
                if text in RANGE_CONNECTORS:
                    state = _State.EXPECT_VERSE_END
                    idx += 1
                    continue
                break

            elif state == _State.EXPECT_VERSE_END:
                if (
                    text in FILLER_PREPOSITIONS
                    or text in VERSE_KEYWORDS
                    or text in RANGE_END_ARTICLES
                ):
                    idx += 1
                    continue

                compound = _try_conjunctionless_compound(tokens, idx, guard_article_um=True)
                if compound is not None:
                    verse_end, _ = compound
                    break

                if tok.number is not None:
                    verse_end = tok.number
                break

        # Regra para livros de capitulo unico ditos como "Filemom 6" apenas quando nao homonimos
        if (
            book.is_single_chapter
            and chapter is not None
            and verse_start is None
            and not saw_chapter_keyword
            and not saw_verse_keyword
            and not book.requires_context_without_verse
            and chapter > 1
        ):
            verse_start = chapter
            chapter = 1

        # Fail-closed: exige livro + capitulo + versiculo inicial
        if chapter is None or verse_start is None:
            return ParseResult(
                reject_reason=RejectReason.MISSING_CHAPTER_OR_VERSE,
                detail=f"Referencia incompleta apos '{book.name}'.",
            )

        # Fail-closed para livros homonimos cotidianos (ex.: "Numeros") sem contexto explicito
        if book.requires_explicit_context and not (
            saw_chapter_keyword or saw_verse_keyword or saw_colon
        ):
            return ParseResult(
                reject_reason=RejectReason.MISSING_CHAPTER_OR_VERSE,
                detail=f"'{book.name}' exige contexto explicito de capitulo ou versiculo.",
            )

        return self._catalog.build_validated_reference(
            book_id=book.book_id,
            chapter=chapter,
            verse_start=verse_start,
            verse_end=verse_end,
        )
