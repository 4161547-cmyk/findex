"""Tokenizer checks. Plain asserts for Lab 1 (pytest also collects them)."""

import inspect

from findex.corpus import iter_documents
from findex.tokenize import tokenize


def toks(text: str) -> list[str]:
    return list(tokenize(text))


def test_mixed_case():
    assert toks("Python PYTHON python") == ["python", "python", "python"]


def test_casefold_not_lower():
    assert toks("Straße STRASSE") == ["strasse", "strasse"]


def test_cyrillic():
    assert toks("Привіт, Світе! Їжак і ґанок.") == ["привіт", "світе", "їжак", "і", "ґанок"]


def test_combining_accent_equals_precomposed():
    assert toks("café") == toks("café") == ["café"]


def test_punctuation_is_dropped():
    assert toks("Hello, world! (yes); no?") == ["hello", "world", "yes", "no"]


def test_empty_and_whitespace():
    assert toks("") == []
    assert toks("   \n\t ") == []


def test_apostrophes():
    assert toks("Don't stop") == ["don't", "stop"]
    # Ukrainian apostrophe variants all become the same token
    assert toks("п'ять п’ять пʼять") == ["п'ять", "п'ять", "п'ять"]
    # quotes around a word are not part of it
    assert toks("'quoted'") == ["quoted"]


def test_hyphens_split():
    assert toks("event-loop") == ["event", "loop"]


def test_digits_and_underscores():
    assert toks("Python 3.13 utf8") == ["python", "3", "13", "utf8"]
    assert toks("__init__ async_generator ____") == ["__init__", "async_generator"]


def test_generators_are_lazy():
    assert inspect.isgeneratorfunction(tokenize)
    assert inspect.isgeneratorfunction(iter_documents)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all tokenizer checks passed")
