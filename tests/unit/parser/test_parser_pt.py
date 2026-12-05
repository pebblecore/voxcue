# tests/unit/parser/test_parser_pt.py
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.domain.bible.catalog import BibleCatalog, BookEntry
from src.domain.bible.models import RejectReason, VoiceCommand
from src.domain.parser.state_machine import TranscriptParser


@pytest.fixture
def sample_catalog() -> BibleCatalog:
    psalms_verses = [6] * 22 + [6] + [10] * 95 + [176] + [10] * 31
    psalms_verses[120] = 8  # Salmo 121
    return BibleCatalog(
        books=[
            BookEntry(1, "Gênesis", ("genesis",), tuple([31] * 50)),
            BookEntry(
                4,
                "Números",
                ("numeros",),
                tuple([54] * 36),
                requires_context_without_verse=True,
                requires_explicit_context=True,
            ),
            BookEntry(19, "Salmos", ("salmo", "salmos"), tuple(psalms_verses)),
            BookEntry(
                43,
                "João",
                ("joao", "evangelho de joao"),
                (51, 25, 36, 54),
                requires_context_without_verse=True,
            ),
            BookEntry(
                45,
                "Romanos",
                ("romanos",),
                (32, 29, 31, 25, 21, 23, 25, 39),
                requires_context_without_verse=True,
            ),
            BookEntry(
                46,
                "1 Coríntios",
                ("1 corintios", "1a corintios"),
                tuple([31] * 12 + [13] + [40, 58, 24]),
            ),
            BookEntry(57, "Filemom", ("filemom",), (25,)),
            BookEntry(65, "Judas", ("judas",), (25,), requires_context_without_verse=True),
        ]
    )


def test_spoken_ordinal_and_range_with_article(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)
    res = parser.parse("Abra sua Bíblia em primeira Coríntios capítulo treze do quatro até o sete")
    assert res.reference is not None
    assert (
        res.reference.book_id,
        res.reference.chapter,
        res.reference.verse_start,
        res.reference.verse_end,
    ) == (46, 13, 4, 7)
    assert res.reference.to_holyrics_ids() == ["46013004", "46013005", "46013006", "46013007"]


def test_approved_spoken_examples_and_completed_compound_boundary(
    sample_catalog: BibleCatalog,
) -> None:
    parser = TranscriptParser(sample_catalog)

    joao = parser.parse("João três dezesseis")
    assert joao.reference is not None
    assert joao.reference.canonical_key == "43:003:016:016"

    rom = parser.parse("Romanos oito vinte e oito")
    assert rom.reference is not None
    assert rom.reference.canonical_key == "45:008:028:028"

    # Composto completo ("vinte e oito") nunca absorve "um" seguinte
    rom_followed = parser.parse("Romanos oito vinte e oito um texto muito conhecido")
    assert rom_followed.reference is not None
    assert rom_followed.reference.canonical_key == "45:008:028:028"

    # Composto sem 'e' em posicao de versiculo sem artigo ambiguo
    rom_conj = parser.parse("Romanos oito vinte oito")
    assert rom_conj.reference is not None
    assert rom_conj.reference.canonical_key == "45:008:028:028"

    # "um" seguido de palavra cotidiana nao e absorvido em "vinte um texto"
    rom_art = parser.parse("Romanos oito vinte um texto lindo")
    assert rom_art.reference is not None
    assert rom_art.reference.canonical_key == "45:008:020:020"


def test_conjunctionless_chapter_ambiguity_fails_closed_unless_explicit_boundary(
    sample_catalog: BibleCatalog,
) -> None:
    parser = TranscriptParser(sample_catalog)

    # Sem marcador de versiculo: ambiguo -> fail-closed (nao vira Genesis 20:1)
    ambig_plain = parser.parse("Gênesis vinte um")
    assert ambig_plain.reference is None
    assert ambig_plain.reject_reason == RejectReason.MISSING_CHAPTER_OR_VERSE

    ambig_cap = parser.parse("Gênesis capítulo vinte um")
    assert ambig_cap.reference is None
    assert ambig_cap.reject_reason == RejectReason.MISSING_CHAPTER_OR_VERSE

    ambig_psalm = parser.parse("Salmos cento vinte")
    assert ambig_psalm.reference is None
    assert ambig_psalm.reject_reason == RejectReason.MISSING_CHAPTER_OR_VERSE

    ambig_psalm_open = parser.parse("Salmos cento e vinte cinco")
    assert ambig_psalm_open.reference is None
    assert ambig_psalm_open.reject_reason == RejectReason.MISSING_CHAPTER_OR_VERSE

    # Com "e" completo ou marcador explicito de versiculo: resolve corretamente
    gen_e = parser.parse("Gênesis vinte e um cinco")
    assert gen_e.reference is not None
    assert gen_e.reference.canonical_key == "01:021:005:005"

    gen_cap_v = parser.parse("Gênesis capítulo vinte um versículo cinco")
    assert gen_cap_v.reference is not None
    assert gen_cap_v.reference.canonical_key == "01:021:005:005"

    gen_v = parser.parse("Gênesis vinte um versículo cinco")
    assert gen_v.reference is not None
    assert gen_v.reference.canonical_key == "01:021:005:005"

    psalm_121 = parser.parse("Salmos cento vinte um versículo dois")
    assert psalm_121.reference is not None
    assert psalm_121.reference.canonical_key == "19:121:002:002"

    psalm_119 = parser.parse("Salmos cento dezenove versículo cento cinco")
    assert psalm_119.reference is not None
    assert psalm_119.reference.canonical_key == "19:119:105:105"


def test_compound_psalm_119(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)
    res = parser.parse("Vamos ler o Salmo cento e dezenove versículo cento e cinco")
    assert res.reference is not None
    assert res.reference.canonical_key == "19:119:105:105"


def test_homonyms_and_numeros_explicit_context(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)

    res_joao = parser.parse("O irmão João falou três vezes sobre paciência hoje")
    assert res_joao.reference is None
    assert res_joao.reject_reason == RejectReason.MISSING_CHAPTER_OR_VERSE

    res_num_plain = parser.parse("Os números três cinco mostram o total")
    assert res_num_plain.reference is None
    assert res_num_plain.reject_reason == RejectReason.MISSING_CHAPTER_OR_VERSE

    res_num_explicit = parser.parse("Abram em Números capítulo seis versículo vinte e quatro")
    assert res_num_explicit.reference is not None
    assert res_num_explicit.reference.canonical_key == "04:006:024:024"

    res_num_colon = parser.parse("Números 6:24")
    assert res_num_colon.reference is not None
    assert res_num_colon.reference.canonical_key == "04:006:024:024"


def test_bounds_inverted_range_and_hyphen_fail_closed(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)

    bad_verse = parser.parse("João capítulo três versículo noventa")
    assert bad_verse.reference is None
    assert bad_verse.reject_reason == RejectReason.OUT_OF_BOUNDS_VERSE

    inverted = parser.parse("João capítulo três do dez até o cinco")
    assert inverted.reference is None
    assert inverted.reject_reason == RejectReason.INVERTED_RANGE

    hyphen = parser.parse("Salmos 119-176")
    assert hyphen.reference is None
    assert hyphen.reject_reason == RejectReason.MISSING_CHAPTER_OR_VERSE


def test_single_chapter_book_handling(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)
    assert parser.parse("Judas versículo três").reference is not None
    # "Judas três" sem palavra "versículo" falha fechado por ser nome próprio homônimo
    assert parser.parse("Judas três").reference is None
    # "Filemom seis" funciona direto por não ser nome cotidiano ambíguo
    assert parser.parse("Filemom seis").reference is not None

    fm_range = parser.parse("Filemom seis ao oito")
    assert fm_range.reference is not None
    assert fm_range.reference.canonical_key == "57:001:006:008"

    # "Filemom capítulo seis" falha fechado por pedir capítulo inválido para livro único
    fm_bad_cap = parser.parse("Filemom capítulo seis")
    assert fm_bad_cap.reference is None
    assert fm_bad_cap.reject_reason == RejectReason.MISSING_CHAPTER_OR_VERSE


def test_fuzzy_restrictions_and_ambiguous_tie() -> None:
    catalog = BibleCatalog(
        books=[
            BookEntry(101, "Abcdefgh", ("abcdefgh",), (10,)),
            BookEntry(102, "Abcdefgi", ("abcdefgi",), (10,)),
            BookEntry(57, "Filemom", ("filemom",), (25,)),
        ]
    )
    parser = TranscriptParser(catalog)

    # Palavra curta (< 6 chars) nao faz fuzzy
    short = parser.parse("filem 1:1")
    assert short.reference is None

    # Disfluencia >= 6 chars sem empate resolve (1 - 1/8 = 0.875 >= 0.86)
    fuzzy_ok = parser.parse("filemomm versículo 2")
    assert fuzzy_ok.reference is not None
    assert fuzzy_ok.reference.book_id == 57

    # Empate fuzzy falha fechado com AMBIGUOUS_BOOK (1 - 1/8 = 0.875 >= 0.86)
    tie = parser.parse("abcdefgx capítulo um versículo um")
    assert tie.reference is None
    assert tie.reject_reason == RejectReason.AMBIGUOUS_BOOK


def test_voice_commands(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)
    assert parser.parse("pode passar para o próximo versículo").command == VoiceCommand.NEXT
    assert parser.parse("pode passar para o próximo verso").command == VoiceCommand.NEXT
    assert parser.parse("volta um versículo").command == VoiceCommand.PREVIOUS
    assert parser.parse("volta o slide por favor").command == VoiceCommand.PREVIOUS
    assert parser.parse("por favor limpar tela agora").command == VoiceCommand.CLEAR
    assert parser.parse("pode limpar a tela").command == VoiceCommand.CLEAR
    assert parser.parse("tira da tela agora").command == VoiceCommand.CLEAR


def test_live_sermon_phrasings_and_roman_numeral_books(sample_catalog: BibleCatalog) -> None:
    parser = TranscriptParser(sample_catalog)

    p1 = parser.parse("Abra em João capítulo 3, a partir do versículo 16")
    assert p1.reference is not None
    assert p1.reference.canonical_key == "43:003:016:016"

    p2 = parser.parse("João capítulo 3 a partir do 16 até o 18")
    assert p2.reference is not None
    assert p2.reference.canonical_key == "43:003:016:018"

    p3 = parser.parse("João capítulo 3, o versículo 16")
    assert p3.reference is not None
    assert p3.reference.canonical_key == "43:003:016:016"

    full_catalog_path = (
        Path(__file__).resolve().parents[3] / "src" / "domain" / "bible" / "catalog.json"
    )
    full_parser = TranscriptParser(BibleCatalog.from_json_file(full_catalog_path))
    assert full_parser.parse("I Coríntios 13:4").reference is not None
    assert full_parser.parse("II Timóteo 3:16").reference is not None
    assert full_parser.parse("III João versículo 2").reference is not None


def test_no_regex_used_in_parser_package() -> None:
    parser_dir = Path(__file__).resolve().parents[3] / "src" / "domain" / "parser"
    for py_file in sorted(parser_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "re" for alias in node.names), f"Regex in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "re", f"Regex in {py_file}"
