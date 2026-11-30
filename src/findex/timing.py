"""The ``@timed`` decorator: log how long a call took."""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable

log = logging.getLogger("findex.timing")


def timed[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """``@timed`` above ``def f`` is exactly ``f = timed(f)``.

    ``functools.wraps`` copies ``__name__``, ``__qualname__``, ``__doc__`` and
    ``__wrapped__`` onto the wrapper; without it every timed function would be
    called "wrapper" in logs, tracebacks and ``help()``.
    """

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            log.debug("%s took %.1f ms", fn.__qualname__, (time.perf_counter() - t0) * 1000)

    return wrapper
