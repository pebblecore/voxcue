# tests/unit/parser/test_parser_pt.py
from __future__ import annotations

import pytest

from src.domain.bible.catalog import BibleCatalog, BookEntry
from src.domain.bible.models import RejectReason, VoiceCommand
from src.domain.parser.state_machine import TranscriptParser


@pytest.fixture
def sample_catalog() -> BibleCatalog:
    return BibleCatalog(
        books=[
            BookEntry(19, "Salmos", ("salmo", "salmos"), tuple([6] * 22 + [6] + [10] * 95 + [176] + [10] * 31)),
            BookEntry(43, "João", ("joao", "evangelho de joao"), (51, 25, 36, 54), requires_context_without_verse=True),
            BookEntry(46, "1 Coríntios", ("1 corintios", "1a corintios"), tuple([31] * 12 + [13] + [40, 58, 24])),
            BookEntry(57, "Filemom", ("filemom",), (25,)),
            BookEntry(65, "Judas", ("judas",), (25,), requires_context_without_verse=True),
        ]
    )


def test_spoken_ordinal_and_range(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)
    res = parser.parse("Abra sua Bíblia em primeira Coríntios capítulo treze do quatro ao sete")
    assert res.reference is not None
    assert (res.reference.book_id, res.reference.chapter, res.reference.verse_start, res.reference.verse_end) == (
        46, 13, 4, 7
    )
    assert res.reference.to_holyrics_ids() == ["46013004", "46013005", "46013006", "46013007"]


def test_compound_psalm_119(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)
    res = parser.parse("Vamos ler o Salmo cento e dezenove versículo cento e cinco")
    assert res.reference is not None
    assert res.reference.canonical_key == "19:119:105:105"


def test_everyday_false_positive_discarded(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)
    res = parser.parse("O irmão João falou três vezes sobre paciência hoje")
    assert res.reference is None
    assert res.reject_reason == RejectReason.MISSING_CHAPTER_OR_VERSE


def test_out_of_bounds_verse_fails_closed(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)
    res = parser.parse("João capítulo três versículo noventa")
    assert res.reference is None
    assert res.reject_reason == RejectReason.OUT_OF_BOUNDS_VERSE


def test_single_chapter_book_handling(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)
    assert parser.parse("Judas versículo três").reference is not None
    # "Judas três" sem palavra "versículo" falha fechado por ser nome próprio homônimo
    assert parser.parse("Judas três").reference is None
    # "Filemom seis" funciona direto por não ser nome cotidiano ambíguo
    assert parser.parse("Filemom seis").reference is not None


def test_voice_commands(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)
    assert parser.parse("pode passar para o próximo versículo").command == VoiceCommand.NEXT
    assert parser.parse("por favor limpar tela agora").command == VoiceCommand.CLEAR
