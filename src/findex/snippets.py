"""Snippets: a ±80-character window around the best match, terms highlighted."""

from __future__ import annotations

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
    hits: list[tuple[int, int, str]] = []
    for m in WORD_RE.finditer(text.translate(_APOS)):  # translate keeps offsets (1 char -> 1 char)
        tok = normalize(m.group())
        if tok in terms:
            hits.append((m.start(), m.end(), tok))
            if len(hits) >= MAX_HITS:
                break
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
    for m in WORD_RE.finditer(text.translate(_APOS)):
        if normalize(m.group()) in terms:
            parts.append(text[cursor : m.start()])
            parts.append(f"{mark[0]}{text[m.start() : m.end()]}{mark[1]}")
            cursor = m.end()
    parts.append(text[cursor:])
    return "".join(parts)
