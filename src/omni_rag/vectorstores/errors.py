from omni_rag.generation.errors import ProviderNotConfigured


class VectorStoreNotConfigured(ProviderNotConfigured):
    """The config names a vector store this server cannot reach (no URL, or the
    optional client package is missing). Mapped to HTTP 503 like a missing key."""
