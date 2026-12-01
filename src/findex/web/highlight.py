"""Turn the Searcher's sentinel-marked snippets into plain text or safe HTML."""

from __future__ import annotations

from markupsafe import Markup, escape

OPEN, CLOSE = "\x00", "\x01"  # never occur in documents; survive HTML escaping untouched
MARK = (OPEN, CLOSE)


def plain(marked: str) -> str:
    return marked.replace(OPEN, "").replace(CLOSE, "")


def to_html(marked: str) -> Markup:
    """Escape the text first, *then* insert <mark>: document text can never inject HTML."""
    return Markup(str(escape(marked)).replace(OPEN, "<mark>").replace(CLOSE, "</mark>"))
