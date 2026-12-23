"""Turn a PipelineSpec into concrete stage objects. Imports are lazy so heavy
optional dependencies load only when a config asks for them."""

from dataclasses import dataclass

from omni_rag.config_spec import PipelineSpec
from omni_rag.rerank.base import Reranker
from omni_rag.types import LLM, Chunker, Embedder, Parser


@dataclass(frozen=True)
class IndexStages:
    parser: Parser
    chunker: Chunker
    embedder: Embedder


def resolve_index_stages(spec: PipelineSpec) -> IndexStages:
    from omni_rag.chunkers import get_chunker
    from omni_rag.embedders import get_embedder
    from omni_rag.parsers import get_parser

    return IndexStages(
        parser=get_parser(spec.parser),
        chunker=get_chunker(spec.chunker),
        embedder=get_embedder(spec.embedder),
    )


def resolve_embedder(spec: PipelineSpec) -> Embedder:
    from omni_rag.embedders import get_embedder

    return get_embedder(spec.embedder)


def resolve_llm(spec: PipelineSpec) -> LLM:
    from omni_rag.generation import get_llm

    return get_llm(spec.generator)


def resolve_reranker(spec: PipelineSpec) -> Reranker | None:
    if spec.reranker is None:
        return None
    from omni_rag.rerank import get_reranker

    return get_reranker(spec.reranker)
