"""URL canonicalization: one spelling per page, so the ``seen`` set works."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_DEFAULT_PORTS = {"http": 80, "https": 443}
_SLASHES = re.compile(r"/{2,}")


def canonicalize(url: str) -> str | None:
    """Return the canonical form of an absolute http(s) URL, or None to skip it.

    * scheme and host lower-case; the default port dropped
    * fragment (``#...``) removed - it is the same document
    * empty path -> ``/``; repeated slashes collapsed; a trailing ``/index.html``
      becomes ``/``; a trailing slash on a non-root path is removed
    * query parameters sorted (``?b=2&a=1`` == ``?a=1&b=2``)
    """
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        return None
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORTS or not parts.hostname:
        return None
    host = parts.hostname.lower()
    netloc = host if port in (None, _DEFAULT_PORTS[scheme]) else f"{host}:{port}"
    path = _SLASHES.sub("/", parts.path or "/")
    if path.endswith("/index.html"):
        path = path[: -len("index.html")]
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/") or "/"
    query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    return urlunsplit((scheme, netloc, path, query, ""))


def host_of(url: str) -> str:
    return urlsplit(url).netloc
