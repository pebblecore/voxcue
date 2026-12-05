# src/domain/bible/models.py
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class VoiceCommand(StrEnum):
    NEXT = "NEXT"
    PREVIOUS = "PREVIOUS"
    CLEAR = "CLEAR"


class RejectReason(StrEnum):
    NO_MATCH = "NO_MATCH"
    AMBIGUOUS_BOOK = "AMBIGUOUS_BOOK"
    MISSING_CHAPTER_OR_VERSE = "MISSING_CHAPTER_OR_VERSE"
    INVALID_BOOK = "INVALID_BOOK"
    OUT_OF_BOUNDS_CHAPTER = "OUT_OF_BOUNDS_CHAPTER"
    OUT_OF_BOUNDS_VERSE = "OUT_OF_BOUNDS_VERSE"
    INVERTED_RANGE = "INVERTED_RANGE"


@dataclass(frozen=True, slots=True)
class BibleReference:
    book_id: int  # 1..66
    book_name: str
    chapter: int
    verse_start: int
    verse_end: int

    @property
    def canonical_key(self) -> str:
        return f"{self.book_id:02d}:{self.chapter:03d}:{self.verse_start:03d}:{self.verse_end:03d}"

    @property
    def verse_count(self) -> int:
        return (self.verse_end - self.verse_start) + 1

    def format_display(self) -> str:
        if self.verse_start == self.verse_end:
            return f"{self.book_name} {self.chapter}:{self.verse_start}"
        return f"{self.book_name} {self.chapter}:{self.verse_start}-{self.verse_end}"

    def to_holyrics_ids(self, max_verses: int = 100) -> list[str]:
        if self.verse_count > max_verses:
            raise ValueError(
                f"Intervalo excede o limite permitido de {max_verses} versiculos: "
                f"{self.verse_count}"
            )
        return [
            f"{self.book_id:02d}{self.chapter:03d}{verse:03d}"
            for verse in range(self.verse_start, self.verse_end + 1)
        ]


@dataclass(frozen=True, slots=True)
class ParseResult:
    reference: BibleReference | None = None
    command: VoiceCommand | None = None
    reject_reason: RejectReason | None = None
    detail: str | None = None
