"""Rerankers: an optional stage that re-scores retrieved chunks against the question."""

from omni_rag.config_spec import RerankerSpec
from omni_rag.generation.errors import ProviderNotConfigured
from omni_rag.rerank.base import Reranker, RerankResult
from omni_rag.rerank.cohere import CohereReranker
from omni_rag.rerank.fake import FakeReranker
from omni_rag.settings import get_settings

__all__ = ["CohereReranker", "FakeReranker", "RerankResult", "Reranker", "get_reranker"]


def get_reranker(spec: RerankerSpec) -> Reranker:
    settings = get_settings()
    if spec.provider == "fake":
        if not settings.enable_fake_providers:
            raise ProviderNotConfigured(
                "fake", "fake providers are disabled (ENABLE_FAKE_PROVIDERS is false)"
            )
        return FakeReranker(spec.model)
    if spec.provider == "cohere":
        if not settings.cohere_api_key:
            raise ProviderNotConfigured("cohere", "COHERE_API_KEY is not set")
        return CohereReranker(
            spec.model, api_key=settings.cohere_api_key, base_url=settings.cohere_base_url
        )
    from omni_rag.rerank.local import CrossEncoderReranker

    try:
        return CrossEncoderReranker(spec.model)
    except RuntimeError as exc:  # the optional package is missing
        raise ProviderNotConfigured("sentence-transformers", str(exc)) from exc
