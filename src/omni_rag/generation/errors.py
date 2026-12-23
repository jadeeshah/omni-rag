"""Errors the API maps to a status code without leaking provider detail."""


class ProviderNotConfigured(RuntimeError):
    """The config names a provider this server cannot use (missing key, disabled)."""

    def __init__(self, provider: str, reason: str) -> None:
        super().__init__(f"provider {provider!r} is not configured: {reason}")
        self.provider = provider
        self.reason = reason
