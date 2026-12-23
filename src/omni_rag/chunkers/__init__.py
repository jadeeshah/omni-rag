"""Chunkers split a ParsedDoc into chunks that are exact slices of its text."""

from omni_rag.chunkers.strategies import FixedChunker, RecursiveChunker, StructureChunker
from omni_rag.chunkers.tokens import count_tokens
from omni_rag.config_spec import ChunkerSpec
from omni_rag.types import Chunker


def get_chunker(spec: ChunkerSpec) -> Chunker:
    if spec.name == "fixed":
        return FixedChunker(spec.size, spec.overlap, spec.tokenizer)
    if spec.name == "structure":
        return StructureChunker(spec.size, spec.overlap, spec.tokenizer)
    return RecursiveChunker(spec.size, spec.overlap, spec.tokenizer)


__all__ = ["count_tokens", "get_chunker"]
