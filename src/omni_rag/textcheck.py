"""Checks for text that arrives from outside (requests, model replies).

Postgres `text` cannot hold a NUL, and a lone surrogate cannot be encoded as
UTF-8 at all, so either one would fail at the first insert, after the request
had already been paid for. They are rejected (or stripped, for model output)
before that.
"""

import re
import unicodedata

_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")
# Whitespace (Z*), control and format characters (Cc, Cf: zero-width space,
# joiners, direction marks...) are invisible; anything else can be read.
_INVISIBLE_CATEGORIES = {"Zs", "Zl", "Zp", "Cc", "Cf", "Cs", "Cn"}


def unstorable_reason(text: str) -> str | None:
    """Why this text cannot be stored, or None when it can."""
    match = _UNSTORABLE.search(text)
    if match is None:
        return None
    return "a NUL character" if match.group() == "\x00" else "an invalid Unicode surrogate"


def strip_unstorable(text: str) -> str:
    return _UNSTORABLE.sub("", text)


def has_visible_text(text: str) -> bool:
    return any(unicodedata.category(c) not in _INVISIBLE_CATEGORIES for c in text)


def checked_text(value: str, what: str) -> str:
    """`value` unchanged, or ValueError naming the field. For request validators."""
    reason = unstorable_reason(value)
    if reason is not None:
        raise ValueError(f"{what} contains {reason}")
    return value
