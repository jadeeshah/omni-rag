from omni_rag.generation.errors import ProviderNotConfigured


class VectorStoreNotConfigured(ProviderNotConfigured):
    """The config names a vector store this server cannot reach (no URL, or the
    optional client package is missing). Mapped to HTTP 503 like a missing key."""


class VectorStoreUnavailable(RuntimeError):
    """The store is configured but did not answer (connection refused, timeout,
    unexpected response). Mapped to HTTP 503; in the worker it is an ordinary
    failed attempt, so the job is retried."""

    def __init__(self, store: str, operation: str) -> None:
        super().__init__(f"vector store {store!r} is unavailable (during {operation})")
        self.provider = store
        self.operation = operation
