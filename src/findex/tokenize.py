"""Streaming tokenizer.

Pipeline for one text: NFC-normalize -> casefold -> NFC again -> unify
apostrophes -> ``re.finditer`` over the word pattern. Tokens are yielded one
by one; no list of matches is ever built.

Tokenization policy (documented, tested in tests/test_tokenize.py):

* **Letters and digits** of any script (``\\w`` is Unicode-aware): Latin,
  Cyrillic, Greek, CJK ... Combining marks (U+0300-U+036F) are part of a word,
  so an accent that has no precomposed form does not split the word.
* **Case**: ``str.casefold()`` (``"Straße"`` -> ``"strasse"``), not ``lower()``.
* **Unicode**: NFC, so ``"café"`` typed as ``e + U+0301`` equals ``"café"``.
* **Apostrophes** inside a word keep the word whole: ``don't``, ``п'ять``.
  The typographic variants ``’`` (U+2019) and ``ʼ`` (U+02BC, the Ukrainian
  apostrophe) are first mapped to the ASCII ``'``, so all spellings match.
  A leading/trailing apostrophe (quotes) is not part of the token.
* **Hyphens split**: ``event-loop`` -> ``event``, ``loop``. A query for
  ``loop`` should find it; the exact pair is recovered by phrase search.
* **Digits are tokens**: ``3.13`` -> ``3``, ``13``; ``utf8`` stays ``utf8``.
* **Underscores are word characters**, because the corpus is Python docs:
  ``__init__`` and ``async_generator`` are single tokens. A run made only of
  underscores (an rst decoration such as ``____``) is not a token.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator

_APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'"})
_W = r"[\ẁ-ͯ]"
WORD_RE = re.compile(rf"{_W}+(?:'{_W}+)*")


def normalize(text: str) -> str:
    """NFC + casefold (+ NFC again: casefold can produce decomposed text)."""
    text = unicodedata.normalize("NFC", text)
    text = unicodedata.normalize("NFC", text.casefold())
    return text.translate(_APOSTROPHES)


def tokenize(text: str) -> Iterator[str]:
    """Yield the normalized tokens of *text*, lazily."""
    for match in WORD_RE.finditer(normalize(text)):
        token = match.group()
        if token.strip("_"):
            yield token


def tokenize_with_offsets(text: str) -> Iterator[tuple[int, str]]:
    """Like :func:`tokenize` but also yields the character offset of each token.

    Offsets refer to the *normalized* text (casefold can change lengths).
    """
    for match in WORD_RE.finditer(normalize(text)):
        token = match.group()
        if token.strip("_"):
            yield match.start(), token
