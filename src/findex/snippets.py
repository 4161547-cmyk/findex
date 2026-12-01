"""Snippets: a ±80-character window around the best match, terms highlighted."""

from __future__ import annotations

import functools
import re
import unicodedata
from collections import Counter
from collections.abc import Collection

from findex.tokenize import WORD_RE, normalize

_WS = re.compile(r"\s+")
_RULE = re.compile(r"([=\-~^*#+`'_])\1{3,}")  # rst underlines such as "======"
_APOS = str.maketrans({"’": "'", "ʼ": "'"})
MAX_HITS = 5000


def make_snippet(text: str, terms: Collection[str], *, width: int = 80, mark: tuple[str, str] = ("**", "**")) -> str:
    """Return the window of ±*width* characters that contains the most distinct
    query terms, with every query term wrapped in *mark*.

    Matching works on the NFC text so offsets point into displayable text; each
    word is normalized on its own exactly like the tokenizer does.
    """
    if not terms:
        return ""
    text = unicodedata.normalize("NFC", text)
    hits = find_hits(text, terms, MAX_HITS)
    if not hits:
        return ""

    # sliding window over hits: maximise distinct terms within 2*width characters
    best_i, best_score = 0, 0
    window: Counter[str] = Counter()
    j = 0
    for i, (start, _, _) in enumerate(hits):
        while j < len(hits) and hits[j][0] < start + 2 * width:
            window[hits[j][2]] += 1
            j += 1
        if len(window) > best_score:
            best_i, best_score = i, len(window)
        window[hits[i][2]] -= 1
        if not window[hits[i][2]]:
            del window[hits[i][2]]

    center = hits[best_i][0]
    lo = max(0, center - width // 2)
    hi = min(len(text), lo + 2 * width)
    # widen to word boundaries
    while lo > 0 and not text[lo - 1].isspace():
        lo -= 1
    while hi < len(text) and not text[hi].isspace():
        hi += 1

    parts: list[str] = []
    cursor = lo
    for start, end, _ in hits:
        if start < lo or end > hi:
            continue
        parts.append(text[cursor:start])
        parts.append(f"{mark[0]}{text[start:end]}{mark[1]}")
        cursor = end
    parts.append(text[cursor:hi])
    body = _WS.sub(" ", _RULE.sub(" ", "".join(parts))).strip()
    return f"{'…' if lo > 0 else ''}{body}{'…' if hi < len(text) else ''}"


def highlight(text: str, terms: Collection[str], mark: tuple[str, str] = ("**", "**")) -> str:
    """The whole *text* (NFC) with every occurrence of a query term wrapped in *mark*."""
    text = unicodedata.normalize("NFC", text)
    if not terms:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end, _ in find_hits(text, terms, None):
        parts.append(text[cursor:start])
        parts.append(f"{mark[0]}{text[start:end]}{mark[1]}")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


_WORD_CHAR = re.compile(r"[\w\u0300-\u036f]")


@functools.lru_cache(maxsize=256)
def _terms_regex(terms: frozenset[str]) -> re.Pattern[str]:
    """One alternation of the (normalized) terms, longest first."""
    return re.compile("|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)))


def find_hits(text: str, terms: Collection[str], limit: int | None) -> list[tuple[int, int, str]]:
    """(start, end, term) of every whole-token occurrence of a query term in the NFC *text*.

    Lab 8 fast path (the profile's #1 hotspot was normalizing every word of the
    document separately): normalize the whole text once - NFC, casefold and the
    apostrophe mapping run as C loops over the string - and, where that keeps the
    length (almost always; ``ß`` -> ``ss`` does not), let one regex alternation of
    the terms find candidates in C. Each candidate is accepted only if the
    tokenizer would produce exactly that token there. A text whose length changes
    is processed line by line, so only the few lines with ``ß`` take the slow path.
    """
    wanted = frozenset(terms)
    hits: list[tuple[int, int, str]] = []
    folded = normalize(text)
    if len(folded) == len(text):
        _fast_hits(folded, 0, wanted, hits, limit)
        return hits
    lines = text.splitlines(keepends=True)  # NFC and casefold never cross a line break
    offset = 0
    for b in range(0, len(lines), 64):  # blocks of 64 lines; only blocks that change length go line by line
        block = "".join(lines[b : b + 64])
        folded_block = normalize(block)
        if len(folded_block) == len(block):
            _fast_hits(folded_block, offset, wanted, hits, limit)
            offset += len(block)
        else:
            for line in lines[b : b + 64]:
                folded_line = normalize(line)
                if len(folded_line) == len(line):
                    _fast_hits(folded_line, offset, wanted, hits, limit)
                else:
                    for m in WORD_RE.finditer(line.translate(_APOS)):  # slow path: word by word
                        tok = normalize(m.group())
                        if tok in wanted:
                            hits.append((offset + m.start(), offset + m.end(), tok))
                offset += len(line)
        if limit is not None and len(hits) >= limit:
            return hits[:limit]
    return hits


def _fast_hits(
    folded: str, offset: int, wanted: frozenset[str], hits: list[tuple[int, int, str]], limit: int | None
) -> None:
    for m in _terms_regex(wanted).finditer(folded):
        start = m.start()
        if start > 0 and (
            _WORD_CHAR.match(folded, start - 1)
            or (folded[start - 1] == "'" and start > 1 and _WORD_CHAR.match(folded, start - 2))
        ):
            continue  # in the middle of a word
        tok = WORD_RE.match(folded, start)
        if tok is None or tok.group() not in wanted:
            continue  # a longer token, e.g. "don't" for "don"
        hits.append((offset + start, offset + tok.end(), tok.group()))
        if limit is not None and len(hits) >= limit:
            return
