"""Text analysis: tokenization, normalization, stopwords and stemming.

The analyzer turns raw text into index terms. It is designed for mixed-script
corpora such as Moroccan web text, which mixes Arabic, French and English, and
for Chinese:

* Tokenization runs on the original string, so every token keeps its
  character offsets (used for highlighting).
* Latin diacritics and Arabic short vowels (tashkeel) are folded away, hamza
  forms are unified (أ إ آ → ا) and tatweel is removed. This happens *before*
  stemming, so "université" and "universite" always produce the same term.
  Alef maksura and teh marbuta (ى → ي, ة → ه) are unified *after* stemming,
  because the Arabic Snowball stemmer handles those letters itself.
* Stemming is script-aware: Arabic-script tokens use the Arabic Snowball
  stemmer, every other token uses the stemmer of the configured language.
* Chinese and Japanese are written without spaces, so runs of those scripts
  are indexed as overlapping character bigrams, as Lucene's CJKAnalyzer does:
  "北京大学" → 北京, 京大, 大学.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from dataclasses import dataclass
from typing import Any

import snowballstemmer

from medina.stopwords import stopwords_for

#: ISO 639-1 code → Snowball stemmer name.
LANGUAGES: dict[str, str] = {
    "en": "english",
    "fr": "french",
    "es": "spanish",
    "de": "german",
    "it": "italian",
    "pt": "portuguese",
    "nl": "dutch",
    "ru": "russian",
    "tr": "turkish",
    "id": "indonesian",
    "ar": "arabic",
}

_CACHE_LIMIT = 200_000


def _mark_ranges() -> list[tuple[int, int]]:
    """Code point ranges of every combining mark (category M*) in the BMP."""
    ranges: list[tuple[int, int]] = []
    start = -1
    for cp in range(0x0300, 0x10000):
        if unicodedata.category(chr(cp))[0] == "M":
            if start < 0:
                start = cp
        elif start >= 0:
            ranges.append((start, cp - 1))
            start = -1
    if start >= 0:
        ranges.append((start, 0xFFFF))
    return ranges


_MARKS = "".join(f"\\u{a:04x}" if a == b else f"\\u{a:04x}-\\u{b:04x}" for a, b in _mark_ranges())
# A token is a run of letters, digits and combining marks. Marks must be
# included explicitly, otherwise vowelled Arabic (كَتَبَ) or Devanagari would be
# cut into single letters.
_TOKEN_RE = re.compile(f"(?:[^\\W_]|[{_MARKS}])+")

# Han ideographs, kana and their extensions: scripts written without spaces.
_CJK_RE = re.compile(
    "[\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\U00020000-\U0002ebef\U00030000-\U0003134f]+"
)

# Diacritics that are folded away: Latin/Greek/Cyrillic combining accents and
# Arabic harakat, hamza marks, superscript alef and Quranic annotation signs.
# Marks of other scripts (Indic vowel signs, kana voicing marks) carry meaning
# and are kept.
_FOLDED_MARKS_RE = re.compile("[\u0300-\u036f\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_TATWEEL = str.maketrans({"\u0640": None})
# Alef maksura → yeh and teh marbuta → heh. Applied *after* stemming: the Arabic
# Snowball stemmer handles these letters itself and turns inconsistent if they are
# folded first (it stems المدينة and مدينة alike, but not المدينه).
_ARABIC_LETTERS = str.maketrans({"\u0649": "\u064a", "\u0629": "\u0647"})


def _fold(text: str) -> str:
    """NFKC, case folding, diacritics and tatweel removed: the form the stemmers see."""
    text = unicodedata.normalize("NFKC", text).casefold()
    if text.isascii():
        return text
    text = _FOLDED_MARKS_RE.sub("", unicodedata.normalize("NFD", text))
    return unicodedata.normalize("NFC", text).translate(_TATWEEL)


def normalize(text: str) -> str:
    """Fully normalized form of an unstemmed term: folded, Arabic letter variants unified."""
    return _fold(text).translate(_ARABIC_LETTERS)


def _is_arabic(ch: str) -> bool:
    cp = ord(ch)
    return 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF


@dataclass(frozen=True, slots=True)
class Token:
    """An index term and the span ``text[start:end]`` it came from."""

    term: str
    start: int
    end: int


class Analyzer:
    """Turns text into index terms. Documents and queries must use the same analyzer.

    Args:
        language: ISO 639-1 code that picks the stemmer and stopword list for
            non-Arabic tokens (see :data:`LANGUAGES`). With ``"ar"``, Latin-script
            tokens are stemmed as English.
        stem: Apply Snowball stemming.
        remove_stopwords: Drop stopwords.
        cjk_bigrams: Index Chinese/Japanese runs as overlapping bigrams.

    Instances are safe to share between threads.
    """

    def __init__(
        self,
        language: str = "en",
        *,
        stem: bool = True,
        remove_stopwords: bool = True,
        cjk_bigrams: bool = True,
    ) -> None:
        if language not in LANGUAGES:
            raise ValueError(f"unsupported language {language!r}; choose from {sorted(LANGUAGES)}")
        self.language = language
        self.stem = stem
        self.remove_stopwords = remove_stopwords
        self.cjk_bigrams = cjk_bigrams
        latin = "english" if language == "ar" else LANGUAGES[language]
        self._latin_stemmer = snowballstemmer.stemmer(latin) if stem else None
        self._arabic_stemmer = snowballstemmer.stemmer("arabic") if stem else None
        # Snowball stemmers keep per-call state, so concurrent calls must not overlap.
        self._stem_lock = threading.Lock()
        raw_stopwords = stopwords_for(language) if remove_stopwords else frozenset()
        self._stopwords = frozenset(
            form for word in raw_stopwords for form in (_fold(word), normalize(word))
        )
        self._cache: dict[str, str] = {}

    # -- public API ---------------------------------------------------------

    def analyze(self, text: str) -> list[str]:
        """Index terms of ``text``, in order (stopwords removed)."""
        terms: list[str] = []
        for match in _TOKEN_RE.finditer(text):
            run = match.group()
            if self.cjk_bigrams and _CJK_RE.search(run):
                terms.extend(token.term for token in self._split_cjk(run, match.start()))
            else:
                term = self._term(run)
                if term:
                    terms.append(term)
        return terms

    def tokens(self, text: str) -> list[Token]:
        """Like :meth:`analyze`, but keeps each term's character span."""
        out: list[Token] = []
        for match in _TOKEN_RE.finditer(text):
            run = match.group()
            if self.cjk_bigrams and _CJK_RE.search(run):
                out.extend(self._split_cjk(run, match.start()))
            else:
                term = self._term(run)
                if term:
                    out.append(Token(term, match.start(), match.end()))
        return out

    def highlight_spans(self, text: str, query: str) -> list[tuple[int, int]]:
        """Merged ``(start, end)`` spans of ``text`` whose terms also occur in ``query``."""
        wanted = set(self.analyze(query))
        if not wanted:
            return []
        spans = sorted((t.start, t.end) for t in self.tokens(text) if t.term in wanted)
        merged: list[tuple[int, int]] = []
        for start, end in spans:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    def config(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "stem": self.stem,
            "remove_stopwords": self.remove_stopwords,
            "cjk_bigrams": self.cjk_bigrams,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Analyzer:
        return cls(
            config.get("language", "en"),
            stem=config.get("stem", True),
            remove_stopwords=config.get("remove_stopwords", True),
            cjk_bigrams=config.get("cjk_bigrams", True),
        )

    def __repr__(self) -> str:
        return f"Analyzer({self.language!r}, stem={self.stem}, stopwords={self.remove_stopwords})"

    # -- internals ----------------------------------------------------------

    def _term(self, raw: str) -> str:
        """Term for one word token, or ``""`` if it is dropped. Memoized."""
        cached = self._cache.get(raw)
        if cached is not None:
            return cached
        folded = _fold(raw)
        if folded in self._stopwords:
            term = ""
        elif folded and self._latin_stemmer is not None and self._arabic_stemmer is not None:
            stemmer = self._arabic_stemmer if _is_arabic(folded[0]) else self._latin_stemmer
            with self._stem_lock:
                stemmed: str = stemmer.stemWord(folded)
            term = (stemmed or folded).translate(_ARABIC_LETTERS)
        else:
            term = folded.translate(_ARABIC_LETTERS)
        if len(self._cache) >= _CACHE_LIMIT:
            self._cache.clear()
        self._cache[raw] = term
        return term

    def _split_cjk(self, run: str, offset: int) -> list[Token]:
        """Split a run containing CJK characters into word tokens and CJK bigrams."""
        out: list[Token] = []
        pos = 0
        for match in _CJK_RE.finditer(run):
            if match.start() > pos:
                term = self._term(run[pos : match.start()])
                if term:
                    out.append(Token(term, offset + pos, offset + match.start()))
            segment, base = match.group(), offset + match.start()
            if len(segment) == 1:
                out.append(Token(normalize(segment), base, base + 1))
            else:
                out.extend(
                    Token(normalize(segment[i : i + 2]), base + i, base + i + 2)
                    for i in range(len(segment) - 1)
                )
            pos = match.end()
        if pos < len(run):
            term = self._term(run[pos:])
            if term:
                out.append(Token(term, offset + pos, offset + len(run)))
        return out
