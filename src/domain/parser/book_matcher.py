# src/domain/parser/book_matcher.py
from __future__ import annotations

from dataclasses import dataclass

from src.domain.bible.catalog import BibleCatalog, BookEntry
from src.domain.parser.normalizer import tokenize_clean
from src.domain.parser.number_words_pt import convert_spoken_numbers


def _levenshtein_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return 1.0 - (prev[-1] / max_len)


@dataclass(frozen=True, slots=True)
class BookMatch:
    book: BookEntry
    start_idx: int
    end_idx: int       # exclusivo
    is_ambiguous_tie: bool = False


class BookMatcher:
    def __init__(self, catalog: BibleCatalog, fuzzy_threshold: float = 0.86) -> None:
        self._catalog = catalog
        self._fuzzy_threshold = fuzzy_threshold
        self._exact_ngrams: dict[tuple[str, ...], BookEntry] = {}
        self._max_ngram = 1

        for book in catalog.books:
            raw_names = (book.name, *book.aliases)
            for raw in raw_names:
                key = tuple(convert_spoken_numbers(tokenize_clean(raw)))
                if key:
                    self._exact_ngrams[key] = book
                    self._max_ngram = max(self._max_ngram, len(key))

    def match_at(self, tokens: list[str], pos: int) -> BookMatch | None:
        max_len = min(self._max_ngram, len(tokens) - pos)
        for length in range(max_len, 0, -1):
            window = tuple(tokens[pos : pos + length])
            exact = self._exact_ngrams.get(window)
            if exact is not None:
                return BookMatch(book=exact, start_idx=pos, end_idx=pos + length)

        # Fuzzy restrito apenas em palavras longas (>= 6 chars) para cobrir disfluencias do STT
        candidate_tok = tokens[pos]
        if len(candidate_tok) < 6 or candidate_tok.isdigit():
            return None

        best_score = 0.0
        best_books: set[int] = set()
        best_entry: BookEntry | None = None

        for key, book in self._exact_ngrams.items():
            if len(key) != 1 or len(key[0]) < 6:
                continue
            score = _levenshtein_similarity(candidate_tok, key[0])
            if score >= self._fuzzy_threshold:
                if score > best_score + 1e-6:
                    best_score = score
                    best_books = {book.book_id}
                    best_entry = book
                elif abs(score - best_score) <= 1e-6:
                    best_books.add(book.book_id)

        if best_entry is None:
            return None
        if len(best_books) > 1:
            return BookMatch(book=best_entry, start_idx=pos, end_idx=pos + 1, is_ambiguous_tie=True)
        return BookMatch(book=best_entry, start_idx=pos, end_idx=pos + 1)
