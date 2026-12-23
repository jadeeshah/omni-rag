"""Embedding models behind one interface (`omni_rag.types.Embedder`)."""

from omni_rag.config_spec import EmbedderSpec
from omni_rag.embedders.fake import FakeEmbedder
from omni_rag.embedders.local import SentenceTransformerEmbedder
from omni_rag.embedders.openai import OpenAIEmbedder
from omni_rag.settings import get_settings
from omni_rag.types import Embedder

__all__ = [
    "FakeEmbedder",
    "OpenAIEmbedder",
    "SentenceTransformerEmbedder",
    "get_embedder",
    "registry_key",
]


def registry_key(spec: EmbedderSpec) -> str:
    """`"<provider>:<model>"`: the key of the model's embeddings table in the registry."""
    return spec.registry_key


def get_embedder(spec: EmbedderSpec) -> Embedder:
    settings = get_settings()
    if spec.provider == "fake":
        if not settings.enable_fake_providers:
            raise RuntimeError(
                "the fake embedder is disabled (ENABLE_FAKE_PROVIDERS=false); use a real provider"
            )
        return FakeEmbedder(spec.model)
    if spec.provider == "sentence-transformers":
        return SentenceTransformerEmbedder(spec.model)
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; it is required for the openai embedder")
    return OpenAIEmbedder(
        spec.model, api_key=settings.openai_api_key, base_url=settings.openai_base_url
    )
