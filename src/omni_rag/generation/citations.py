"""Read citations and refusals out of a generated answer."""

import re

from omni_rag.generation.prompts import NOT_IN_DOCUMENTS

_BRACKET = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_EDGES = " \t\n\r\"'`“”‘’.!*_"
_REFUSAL = NOT_IN_DOCUMENTS.lower().strip(_EDGES)


def parse_citations(text: str, n_sources: int) -> list[int]:
    """Valid source numbers cited in `text`: de-duplicated, in order of first appearance."""
    seen: list[int] = []
    for group in _BRACKET.findall(text):
        for raw in re.split(r"[,;]", group):
            n = int(raw)
            if 1 <= n <= n_sources and n not in seen:
                seen.append(n)
    return seen


def is_refusal(text: str) -> bool:
    """True only when the whole answer is the refusal sentence.

    Surrounding quotes, whitespace and closing punctuation are tolerated. A
    refusal followed by other content is not a refusal: that content is uncited.
    """
    return " ".join(text.lower().split()).strip(_EDGES) == _REFUSAL
