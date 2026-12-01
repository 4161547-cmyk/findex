"""Query language: a recursive-descent parser producing a tree of nodes.

Grammar (``AND`` is optional between operands; ``OR`` binds weakest)::

    or_expr  := and_expr ('OR' and_expr)*
    and_expr := not_expr (['AND'] not_expr)*
    not_expr := 'NOT' not_expr | atom
    atom     := WORD | '"' PHRASE '"' | '(' or_expr ')'

Example: ``python AND (async OR await) NOT java "event loop"`` parses to
``And(And(And(Term('python'), Or(Term('async'), Term('await'))), Not(Term('java'))),
Phrase(('event', 'loop')))``.

Nodes overload ``&``, ``|`` and ``~``, so the same tree can be built in code:
``Term("python") & (Term("async") | Term("await")) & ~Term("java")``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from findex.index import Index, IntArray
from findex.search import ENGINES, Engine
from findex.tokenize import tokenize


class QuerySyntaxError(ValueError):
    """The query string cannot be parsed."""


class PositionsRequiredError(ValueError):
    """A phrase query was run against an index built without --positions."""


class Node:
    """Base class of query nodes: operator overloading + the evaluation interface."""

    def __and__(self, other: Node) -> And:
        return And(self, other)

    def __or__(self, other: Node) -> Or:
        return Or(self, other)

    def __invert__(self) -> Not:
        return Not(self)

    def evaluate(self, index: Index, engine: Engine = "merge") -> list[int]:
        """Sorted doc_ids matching this node (Lab 2-3: Python merges or sets)."""
        raise NotImplementedError

    def evaluate_array(self, index: Index) -> IntArray:
        """The same, as a sorted ``int32`` array, with NumPy set operations (Lab 8)."""
        raise NotImplementedError

    def terms(self) -> Iterator[str]:
        """Positive terms (not under NOT) - the ones that contribute to the score."""
        raise NotImplementedError


@dataclass(frozen=True)
class Term(Node):
    term: str

    def evaluate(self, index: Index, engine: Engine = "merge") -> list[int]:
        return index.doc_ids(self.term)

    def evaluate_array(self, index: Index) -> IntArray:
        return index.doc_id_array(self.term)

    def terms(self) -> Iterator[str]:
        yield self.term


@dataclass(frozen=True)
class Phrase(Node):
    words: tuple[str, ...]

    def evaluate(self, index: Index, engine: Engine = "merge") -> list[int]:
        if not index.has_positions:
            raise PositionsRequiredError("phrase queries need an index built with --positions")
        candidates = index.doc_ids(self.words[0])
        for word in self.words[1:]:
            candidates = ENGINES[engine]["AND"](candidates, index.doc_ids(word))
        if not candidates:
            return []
        wanted = set(candidates)
        positions = [
            {p.doc_id: p.positions for p in index[word] if p.doc_id in wanted} for word in dict.fromkeys(self.words)
        ]
        by_word = dict(zip(dict.fromkeys(self.words), positions, strict=True))
        out: list[int] = []
        for doc_id in candidates:
            first = by_word[self.words[0]][doc_id]
            rest = [(i, set(by_word[w][doc_id])) for i, w in enumerate(self.words[1:], start=1)]
            # phrase at p: word i occurs at position p + i, for every i
            if any(all(p + i in pos for i, pos in rest) for p in first):
                out.append(doc_id)
        return out

    def evaluate_array(self, index: Index) -> IntArray:
        if not index.has_positions:
            raise PositionsRequiredError("phrase queries need an index built with --positions")
        postings = [index.arrays(w) for w in self.words]
        if any(tp is None for tp in postings):
            return np.empty(0, dtype=np.int32)
        tps = [tp for tp in postings if tp is not None]
        candidates = tps[0].doc_ids
        for tp in tps[1:]:
            candidates = np.intersect1d(candidates, tp.doc_ids, assume_unique=True)
        if not len(candidates):
            return candidates.astype(np.int32)
        # where each posting's positions start, per word
        starts = [np.concatenate(([0], np.cumsum(tp.tfs, dtype=np.int64))) for tp in tps]
        keep: list[int] = []
        for doc in candidates.tolist():
            shifted: IntArray | None = None
            for i, (tp, st) in enumerate(zip(tps, starts, strict=True)):
                j = int(np.searchsorted(tp.doc_ids, doc))
                assert tp.positions is not None
                pos = tp.positions[int(st[j]) : int(st[j + 1])] - i  # word i at p + i  ->  p
                shifted = pos if shifted is None else np.intersect1d(shifted, pos, assume_unique=True)
                if not len(shifted):
                    break
            if shifted is not None and len(shifted):
                keep.append(doc)
        return np.array(keep, dtype=np.int32)

    def terms(self) -> Iterator[str]:
        yield from self.words


@dataclass(frozen=True)
class And(Node):
    left: Node
    right: Node

    def evaluate(self, index: Index, engine: Engine = "merge") -> list[int]:
        ops = ENGINES[engine]
        if isinstance(self.right, Not):  # a AND NOT b -> difference, no "all documents" list
            return ops["NOT"](self.left.evaluate(index, engine), self.right.child.evaluate(index, engine))
        if isinstance(self.left, Not):
            return ops["NOT"](self.right.evaluate(index, engine), self.left.child.evaluate(index, engine))
        return ops["AND"](self.left.evaluate(index, engine), self.right.evaluate(index, engine))

    def evaluate_array(self, index: Index) -> IntArray:
        if isinstance(self.right, Not):
            return np.setdiff1d(self.left.evaluate_array(index), self.right.child.evaluate_array(index), True)
        if isinstance(self.left, Not):
            return np.setdiff1d(self.right.evaluate_array(index), self.left.child.evaluate_array(index), True)
        return np.intersect1d(self.left.evaluate_array(index), self.right.evaluate_array(index), assume_unique=True)

    def terms(self) -> Iterator[str]:
        yield from self.left.terms()
        yield from self.right.terms()


@dataclass(frozen=True)
class Or(Node):
    left: Node
    right: Node

    def evaluate(self, index: Index, engine: Engine = "merge") -> list[int]:
        return ENGINES[engine]["OR"](self.left.evaluate(index, engine), self.right.evaluate(index, engine))

    def evaluate_array(self, index: Index) -> IntArray:
        return np.union1d(self.left.evaluate_array(index), self.right.evaluate_array(index)).astype(np.int32)

    def terms(self) -> Iterator[str]:
        yield from self.left.terms()
        yield from self.right.terms()


@dataclass(frozen=True)
class Not(Node):
    child: Node

    def evaluate(self, index: Index, engine: Engine = "merge") -> list[int]:
        return ENGINES[engine]["NOT"](index.all_doc_ids(), self.child.evaluate(index, engine))

    def evaluate_array(self, index: Index) -> IntArray:
        return np.setdiff1d(index.all_doc_id_array, self.child.evaluate_array(index), assume_unique=True)

    def terms(self) -> Iterator[str]:
        return iter(())


# ---------------------------------------------------------------- lexer

_LEX = re.compile(r'\s*(?:(?P<lp>\()|(?P<rp>\))|"(?P<phrase>[^"]*)"|(?P<quote>")|(?P<word>[^\s()"]+))')
_KEYWORDS = frozenset({"AND", "OR", "NOT"})

Tok = tuple[str, Node | None]  # (kind, node for WORD/PHRASE atoms)


def _atom(words: list[str]) -> Node | None:
    if not words:
        return None  # pure punctuation, e.g. "--"
    if len(words) == 1:
        return Term(words[0])
    return Phrase(tuple(words))  # "event-loop" or a quoted phrase


def lex(query: str) -> list[Tok]:
    toks: list[Tok] = []
    pos = 0
    query = query.rstrip()
    while pos < len(query):
        m = _LEX.match(query, pos)
        if m is None:  # pragma: no cover - the regex matches any non-empty remainder
            raise QuerySyntaxError(f"cannot read query at position {pos}")
        pos = m.end()
        if m["lp"]:
            toks.append(("(", None))
        elif m["rp"]:
            toks.append((")", None))
        elif m["quote"]:
            raise QuerySyntaxError('unterminated "quote"')
        elif m["phrase"] is not None:
            node = _atom(list(tokenize(m["phrase"])))
            if node is not None:
                toks.append(("ATOM", node))
        elif m["word"] in _KEYWORDS:
            toks.append((m["word"], None))
        else:
            node = _atom(list(tokenize(m["word"])))
            if node is not None:
                toks.append(("ATOM", node))
    return toks


# ---------------------------------------------------------------- parser


class _Parser:
    def __init__(self, toks: list[Tok]) -> None:
        self.toks = toks
        self.i = 0

    def peek(self) -> str | None:
        return self.toks[self.i][0] if self.i < len(self.toks) else None

    def take(self) -> Tok:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def or_expr(self) -> Node:
        node = self.and_expr()
        while self.peek() == "OR":
            self.take()
            node = Or(node, self.and_expr())
        return node

    def and_expr(self) -> Node:
        node = self.not_expr()
        while self.peek() in ("AND", "NOT", "ATOM", "("):
            if self.peek() == "AND":
                self.take()
            node = And(node, self.not_expr())
        return node

    def not_expr(self) -> Node:
        if self.peek() == "NOT":
            self.take()
            return Not(self.not_expr())
        return self.atom()

    def atom(self) -> Node:
        kind = self.peek()
        if kind is None:
            raise QuerySyntaxError("query ends where a term was expected")
        if kind == "(":
            self.take()
            node = self.or_expr()
            if self.peek() != ")":
                raise QuerySyntaxError("missing ')'")
            self.take()
            return node
        if kind == "ATOM":
            node = self.take()[1]
            assert node is not None
            return node
        raise QuerySyntaxError(f"unexpected {kind!r}")


def parse(query: str) -> Node:
    """Parse *query* into a node tree. Raises :class:`QuerySyntaxError`."""
    toks = lex(query)
    if not toks:
        raise QuerySyntaxError("empty query")
    parser = _Parser(toks)
    node = parser.or_expr()
    if parser.peek() is not None:
        raise QuerySyntaxError(f"unexpected {parser.peek()!r}")
    return node
