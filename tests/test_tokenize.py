"""Tokenizer: the documented policy as a parametrized table."""

import inspect

import pytest

from findex.corpus import iter_documents
from findex.tokenize import tokenize, tokenize_with_offsets


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("Python PYTHON python", ["python"] * 3, id="mixed-case"),
        pytest.param("Straße STRASSE", ["strasse", "strasse"], id="casefold-not-lower"),
        pytest.param("Привіт, Світе! Їжак і ґанок.", ["привіт", "світе", "їжак", "і", "ґанок"], id="cyrillic"),
        pytest.param("café", ["café"], id="combining-accent"),
        pytest.param("café", ["café"], id="precomposed-accent"),
        pytest.param("Hello, world! (yes); no?", ["hello", "world", "yes", "no"], id="punctuation"),
        pytest.param("", [], id="empty"),
        pytest.param("   \n\t ", [], id="whitespace"),
        pytest.param("Don't stop", ["don't", "stop"], id="apostrophe"),
        pytest.param("п'ять п’ять пʼять", ["п'ять"] * 3, id="ukrainian-apostrophes"),
        pytest.param("'quoted'", ["quoted"], id="quotes-are-not-apostrophes"),
        pytest.param("event-loop", ["event", "loop"], id="hyphen-splits"),
        pytest.param("Python 3.13 utf8", ["python", "3", "13", "utf8"], id="digits"),
        pytest.param("__init__ async_generator ____", ["__init__", "async_generator"], id="underscores"),
        pytest.param("東京 タワー", ["東京", "タワー"], id="cjk"),
    ],
)
def test_tokenize(text: str, expected: list[str]) -> None:
    assert list(tokenize(text)) == expected


def test_offsets_point_into_normalized_text() -> None:
    assert list(tokenize_with_offsets("ab Cd")) == [(0, "ab"), (3, "cd")]


def test_generators_are_lazy() -> None:
    assert inspect.isgeneratorfunction(tokenize)
    assert inspect.isgeneratorfunction(iter_documents)
