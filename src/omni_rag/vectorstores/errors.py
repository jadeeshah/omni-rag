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


class VectorStoreMisconfigured(VectorStoreNotConfigured):
    """The store is configured wrongly: an unusable URL, or credentials the
    server refuses (HTTP 401/403). Trying again cannot help, so it is reported
    like a store that is not configured, not as an outage."""


class VectorStoreRequestError(RuntimeError):
    """The store rejected a request as invalid (another 4xx). That is a bug in
    what this code sent, not an outage: it is logged and surfaces as a 500
    rather than inviting a retry."""

    def __init__(self, store: str, operation: str, status_code: int) -> None:
        super().__init__(f"vector store {store!r} rejected {operation} (HTTP {status_code})")
        self.provider = store
        self.operation = operation
        self.status_code = status_code
