# src/domain/bible/catalog.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.domain.bible.models import BibleReference, ParseResult, RejectReason


@dataclass(frozen=True, slots=True)
class BookEntry:
    book_id: int
    name: str
    aliases: tuple[str, ...]
    chapter_verses: tuple[int, ...]  # indice 0 = capitulo 1
    requires_context_without_verse: bool = False
    requires_explicit_context: bool = False

    def __post_init__(self) -> None:
        if self.book_id < 1:
            raise ValueError(f"book_id deve ser positivo, recebido {self.book_id}.")
        if not self.name.strip():
            raise ValueError("BookEntry.name nao pode ser vazio.")
        if not self.chapter_verses or any(v < 1 for v in self.chapter_verses):
            raise ValueError(
                f"BookEntry.chapter_verses invalido para '{self.name}': {self.chapter_verses}"
            )

    @property
    def total_chapters(self) -> int:
        return len(self.chapter_verses)

    @property
    def is_single_chapter(self) -> bool:
        return len(self.chapter_verses) == 1


class BibleCatalog:
    def __init__(self, books: list[BookEntry]) -> None:
        self._by_id: dict[int, BookEntry] = {}
        for book in books:
            if book.book_id in self._by_id:
                raise ValueError(f"book_id duplicado no catalogo: {book.book_id}.")
            self._by_id[book.book_id] = book
        if not self._by_id:
            raise ValueError("Catalogo biblico nao pode estar vazio.")

    @classmethod
    def from_json_file(cls, path: Path) -> BibleCatalog:
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries = [
            BookEntry(
                book_id=int(item["book_id"]),
                name=str(item["name"]),
                aliases=tuple(item["aliases"]),
                chapter_verses=tuple(int(v) for v in item["chapter_verses"]),
                requires_context_without_verse=bool(
                    item.get("requires_context_without_verse", False)
                ),
                requires_explicit_context=bool(item.get("requires_explicit_context", False)),
            )
            for item in raw["books"]
        ]
        return cls(entries)

    @property
    def books(self) -> tuple[BookEntry, ...]:
        return tuple(self._by_id.values())

    def get_book(self, book_id: int) -> BookEntry | None:
        return self._by_id.get(book_id)

    def build_validated_reference(
        self,
        book_id: int,
        chapter: int,
        verse_start: int,
        verse_end: int | None = None,
    ) -> ParseResult:
        book = self._by_id.get(book_id)
        if book is None:
            return ParseResult(reject_reason=RejectReason.INVALID_BOOK, detail=f"book_id={book_id}")

        if chapter < 1 or chapter > book.total_chapters:
            return ParseResult(
                reject_reason=RejectReason.OUT_OF_BOUNDS_CHAPTER,
                detail=f"{book.name} possui {book.total_chapters} capitulos (recebido {chapter}).",
            )

        end = verse_start if verse_end is None else verse_end
        if verse_start > end:
            return ParseResult(
                reject_reason=RejectReason.INVERTED_RANGE,
                detail=f"verse_start ({verse_start}) maior que verse_end ({end}).",
            )

        max_verse = book.chapter_verses[chapter - 1]
        if verse_start < 1 or end > max_verse:
            return ParseResult(
                reject_reason=RejectReason.OUT_OF_BOUNDS_VERSE,
                detail=(
                    f"{book.name} {chapter} possui {max_verse} versiculos "
                    f"(recebido {verse_start}-{end})."
                ),
            )

        return ParseResult(
            reference=BibleReference(
                book_id=book.book_id,
                book_name=book.name,
                chapter=chapter,
                verse_start=verse_start,
                verse_end=end,
            )
        )
