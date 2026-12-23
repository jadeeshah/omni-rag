"""Token counting and token boundaries.

The tokenizer is part of the chunker config (and so of the config hash):
`cl100k_base` is tiktoken's vocabulary, `approx` is a deterministic regex
approximation that needs no download. There is no silent fallback between
them, because chunk boundaries differ and indexes would stop being comparable.
"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any

_active: ContextVar[str] = ContextVar("tokenizer", default="cl100k_base")


@contextmanager
def use_tokenizer(name: str) -> Iterator[None]:
    token = _active.set(name)
    try:
        yield
    finally:
        _active.reset(token)


# Roughly BPE-sized pieces: optional leading whitespace plus a short run of
# letters, up to three digits, or one symbol. Trailing whitespace is one token.
_FALLBACK = re.compile(r"\s*(?:[^\W\d_]{1,6}|\d{1,3}|[^\w\s]|_)|\s+")


@lru_cache(maxsize=1)
def _encoding() -> Any:
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception as exc:
        raise RuntimeError(
            "tokenizer 'cl100k_base' could not be loaded (tiktoken downloads its vocabulary on"
            " first use). Allow that download, or set chunker.tokenizer to 'approx' in the config."
        ) from exc


def _enc() -> Any | None:
    name = _active.get()
    if name == "approx":
        return None
    if name == "cl100k_base":
        return _encoding()
    raise ValueError(f"unknown tokenizer {name!r}")


def count_tokens(text: str) -> int:
    enc = _enc()
    if enc is None:
        return sum(1 for _ in _FALLBACK.finditer(text))
    return len(enc.encode(text, disallowed_special=()))


def token_boundaries(text: str) -> list[int]:
    """Increasing char offsets from 0 to len(text); each step is at least one token."""
    if not text:
        return [0]
    enc = _enc()
    ends: list[int] | None = None
    if enc is not None:
        decoded, starts = enc.decode_with_offsets(enc.encode(text, disallowed_special=()))
        # Tokens that split one character share an offset; duplicates drop out below.
        # Input tiktoken cannot round-trip (lone surrogates) uses the regex boundaries.
        ends = sorted(set(starts)) if decoded == text else None
    if ends is None:
        ends = [m.end() for m in _FALLBACK.finditer(text)]
    bounds = [0]
    for e in ends:
        if e > bounds[-1]:
            bounds.append(e)
    if bounds[-1] != len(text):
        bounds.append(len(text))
    return bounds
