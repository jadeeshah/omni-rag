"""Answer generation: model clients, prompts and citation handling."""

from omni_rag.config_spec import GeneratorSpec
from omni_rag.generation.citations import is_refusal, parse_citations
from omni_rag.generation.clients import AnthropicChat, FakeLLM, OpenAIChat
from omni_rag.generation.errors import ProviderNotConfigured
from omni_rag.generation.prompts import (
    NOT_IN_DOCUMENTS,
    build_question_prompt,
    build_user_prompt,
    get_system_prompt,
    get_transform_system_prompt,
    new_nonce,
)
from omni_rag.settings import get_settings
from omni_rag.types import LLM

__all__ = [
    "NOT_IN_DOCUMENTS",
    "AnthropicChat",
    "FakeLLM",
    "OpenAIChat",
    "ProviderNotConfigured",
    "build_question_prompt",
    "build_user_prompt",
    "get_llm",
    "get_system_prompt",
    "get_transform_system_prompt",
    "is_refusal",
    "new_nonce",
    "parse_citations",
]


def get_llm(spec: GeneratorSpec) -> LLM:
    settings = get_settings()
    if spec.provider == "fake":
        # The fake model is for tests and offline demos; servers turn it off.
        if not getattr(settings, "enable_fake_providers", True):
            raise ProviderNotConfigured(
                "fake", "fake providers are disabled (ENABLE_FAKE_PROVIDERS is false)"
            )
        return FakeLLM(spec.model)
    if spec.provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ProviderNotConfigured("anthropic", "ANTHROPIC_API_KEY is not set")
        return AnthropicChat(spec.model, api_key=settings.anthropic_api_key)
    if not settings.openai_api_key:
        raise ProviderNotConfigured("openai", "OPENAI_API_KEY is not set")
    return OpenAIChat(
        spec.model, api_key=settings.openai_api_key, base_url=settings.openai_base_url
    )
