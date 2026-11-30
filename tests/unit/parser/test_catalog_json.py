# tests/unit/parser/test_catalog_json.py
from __future__ import annotations

from pathlib import Path

import pytest

from src.domain.bible.catalog import BibleCatalog
from src.domain.bible.models import RejectReason
from src.domain.parser.normalizer import tokenize_clean
from src.domain.parser.number_words_pt import convert_spoken_numbers
from src.domain.parser.state_machine import TranscriptParser

CATALOG_JSON_PATH = (
    Path(__file__).resolve().parents[3] / "src" / "domain" / "bible" / "catalog.json"
)


@pytest.fixture(scope="module")
def full_catalog() -> BibleCatalog:
    return BibleCatalog.from_json_file(CATALOG_JSON_PATH)


def test_canonical_66_books_and_1189_chapters(full_catalog: BibleCatalog) -> None:
    books = full_catalog.books
    assert len(books) == 66
    assert [b.book_id for b in books] == list(range(1, 67))

    old_testament_chapters = sum(b.total_chapters for b in books[:39])
    new_testament_chapters = sum(b.total_chapters for b in books[39:])
    assert old_testament_chapters == 929
    assert new_testament_chapters == 260
    assert old_testament_chapters + new_testament_chapters == 1189

    for book in books:
        assert book.total_chapters >= 1
        assert all(v >= 1 for v in book.chapter_verses), f"Capitulo vazio em {book.name}"


def test_known_canonical_boundaries(full_catalog: BibleCatalog) -> None:
    psalms = full_catalog.get_book(19)
    assert psalms is not None
    assert psalms.total_chapters == 150
    assert psalms.chapter_verses[116] == 2  # Salmo 117 (menor capitulo)
    assert psalms.chapter_verses[118] == 176  # Salmo 119 (maior capitulo)

    single_chapter_ids = [b.book_id for b in full_catalog.books if b.is_single_chapter]
    assert single_chapter_ids == [31, 57, 63, 64, 65]  # Obadias, Filemom, 2Jo, 3Jo, Judas


def test_no_normalized_alias_collisions_across_books(full_catalog: BibleCatalog) -> None:
    seen: dict[tuple[str, ...], int] = {}
    for book in full_catalog.books:
        for raw_alias in (book.name, *book.aliases):
            key = tuple(convert_spoken_numbers(tokenize_clean(raw_alias)))
            assert key, f"Alias vazio apos normalizacao em {book.name}"
            owner_id = seen.get(key)
            assert owner_id in (None, book.book_id), (
                f"Colisao de alias {key}: livro {owner_id} vs {book.book_id} ({book.name})"
            )
            seen[key] = book.book_id


def test_all_66_books_parse_cleanly_by_canonical_name(full_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(full_catalog)
    for book in full_catalog.books:
        phrase = f"Vamos abrir em {book.name} capítulo um versículo um"
        result = parser.parse(phrase)
        assert result.reference is not None, f"Falha ao extrair {book.name}: {result}"
        assert result.reference.book_id == book.book_id
        assert result.reference.to_holyrics_ids() == [f"{book.book_id:02d}001001"]


@pytest.mark.parametrize(
    ("utterance", "expected_key"),
    [
        ("primeiro livro dos Reis capítulo dezoito versículo vinte e um", "11:018:021:021"),
        ("segunda Crônicas capítulo sete versículo quatorze", "14:007:014:014"),
        ("Cântico dos Cânticos capítulo dois do um ao três", "22:002:001:003"),
        ("profeta Habacuque capítulo três versículo dezessete", "35:003:017:017"),
        (
            "Atos dos Apóstolos capítulo dois do quarenta e dois ao quarenta e sete",
            "44:002:042:047",
        ),
        ("segunda carta aos Tessalonicenses capítulo três versículo três", "53:003:003:003"),
        ("terceira epístola de João versículo onze", "64:001:011:011"),
        ("Apocalipse capítulo vinte e dois versículo vinte e um", "66:022:021:021"),
    ],
)
def test_spoken_portuguese_aliases_and_ranges(
    full_catalog: BibleCatalog,
    utterance: str,
    expected_key: str,
) -> None:
    parser = TranscriptParser(full_catalog)
    parsed = parser.parse(utterance)
    assert parsed.reference is not None
    assert parsed.reference.canonical_key == expected_key


def test_canonical_bounds_fail_closed_on_full_catalog(full_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(full_catalog)

    bad_chapter = parser.parse("Salmo cento e cinquenta e um versículo um")
    assert bad_chapter.reference is None
    assert bad_chapter.reject_reason == RejectReason.OUT_OF_BOUNDS_CHAPTER

    bad_verse = parser.parse("Salmo cento e dezenove versículo cento e setenta e sete")
    assert bad_verse.reference is None
    assert bad_verse.reject_reason == RejectReason.OUT_OF_BOUNDS_VERSE
