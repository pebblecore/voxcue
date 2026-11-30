# src/domain/parser/state_machine.py
from __future__ import annotations

from enum import StrEnum

from src.domain.bible.catalog import BibleCatalog, BookEntry
from src.domain.bible.models import ParseResult, RejectReason
from src.domain.parser.book_matcher import BookMatcher
from src.domain.parser.command_detector import detect_voice_command
from src.domain.parser.normalizer import tokenize_clean
from src.domain.parser.number_words_pt import convert_spoken_numbers

CHAPTER_KEYWORDS = frozenset({"capitulo", "cap"})
VERSE_KEYWORDS = frozenset({"versiculo", "versiculos", "verso", "versos", "v"})
RANGE_CONNECTORS = frozenset({"a", "ao", "ate", "-"})
FILLER_PREPOSITIONS = frozenset({"de", "do", "da", "dos", "das", "no", "na", "em", ":"})


class _State(StrEnum):
    AFTER_BOOK = "AFTER_BOOK"
    AFTER_CHAPTER = "AFTER_CHAPTER"
    AFTER_VERSE_START = "AFTER_VERSE_START"
    EXPECT_VERSE_END = "EXPECT_VERSE_END"


class TranscriptParser:
    def __init__(self, catalog: BibleCatalog) -> None:
        self._catalog = catalog
        self._matcher = BookMatcher(catalog)

    def parse(self, raw_text: str) -> ParseResult:
        tokens = convert_spoken_numbers(tokenize_clean(raw_text))
        if not tokens:
            return ParseResult(reject_reason=RejectReason.NO_MATCH)

        # 1. Tenta extrair referencia biblica pela FSM
        best_rejection: ParseResult | None = None
        i = 0
        while i < len(tokens):
            match = self._matcher.match_at(tokens, i)
            if match is None:
                i += 1
                continue

            if match.is_ambiguous_tie:
                best_rejection = ParseResult(
                    reject_reason=RejectReason.AMBIGUOUS_BOOK,
                    detail=f"Empate fuzzy no token '{tokens[i]}'",
                )
                i += 1
                continue

            attempt = self._consume_reference(match.book, tokens, match.end_idx)
            if attempt.reference is not None:
                return attempt
            if attempt.reject_reason not in (None, RejectReason.NO_MATCH):
                best_rejection = attempt
            i = match.end_idx

        # 2. Se nao ha referencia valida, verifica comando declarativo de navegacao
        cmd = detect_voice_command(tokens)
        if cmd is not None:
            return ParseResult(command=cmd)

        return best_rejection or ParseResult(reject_reason=RejectReason.NO_MATCH)

    def _consume_reference(
        self, book: BookEntry, tokens: list[str], start_pos: int
    ) -> ParseResult:
        state = _State.AFTER_BOOK
        chapter: int | None = None
        verse_start: int | None = None
        verse_end: int | None = None
        saw_verse_keyword = False

        idx = start_pos
        while idx < len(tokens):
            tok = tokens[idx]

            if state == _State.AFTER_BOOK:
                if tok in FILLER_PREPOSITIONS or tok in CHAPTER_KEYWORDS:
                    idx += 1
                    continue
                if tok in VERSE_KEYWORDS and book.is_single_chapter:
                    chapter = 1
                    saw_verse_keyword = True
                    state = _State.AFTER_CHAPTER
                    idx += 1
                    continue
                if tok.isdigit():
                    chapter = int(tok)
                    state = _State.AFTER_CHAPTER
                    idx += 1
                    continue
                break

            elif state == _State.AFTER_CHAPTER:
                if tok in FILLER_PREPOSITIONS:
                    idx += 1
                    continue
                if tok in VERSE_KEYWORDS:
                    saw_verse_keyword = True
                    idx += 1
                    continue
                if tok.isdigit():
                    verse_start = int(tok)
                    state = _State.AFTER_VERSE_START
                    idx += 1
                    continue
                break

            elif state == _State.AFTER_VERSE_START:
                if tok in FILLER_PREPOSITIONS:
                    idx += 1
                    continue
                if tok in RANGE_CONNECTORS:
                    state = _State.EXPECT_VERSE_END
                    idx += 1
                    continue
                break

            elif state == _State.EXPECT_VERSE_END:
                if tok in FILLER_PREPOSITIONS or tok in VERSE_KEYWORDS:
                    idx += 1
                    continue
                if tok.isdigit():
                    verse_end = int(tok)
                break

        # Regra para livros de capitulo unico ditos como "Filemom 6" apenas quando nao homonimos
        if (
            book.is_single_chapter
            and chapter is not None
            and verse_start is None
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

        return self._catalog.build_validated_reference(
            book_id=book.book_id,
            chapter=chapter,
            verse_start=verse_start,
            verse_end=verse_end,
        )
