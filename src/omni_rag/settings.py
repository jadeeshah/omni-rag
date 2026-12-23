from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag_app:rag_app@localhost:5432/omni_rag"
    admin_database_url: str = "postgresql://postgres:postgres@localhost:5432/omni_rag"
    app_db_password: str = "rag_app"  # noqa: S105 - local default, override in prod
    redis_url: str = "redis://localhost:6379"

    storage_backend: str = "local"  # local | supabase
    storage_dir: str = "./var/storage"
    supabase_url: str | None = None
    supabase_service_key: str | None = None
    supabase_bucket: str = "documents"

    max_upload_bytes: int = 50 * 1024 * 1024

    # Offline stand-ins for the embedder and LLM. Turn off in production.
    enable_fake_providers: bool = False
    # sentence-transformers models a config may name (each gets its own table).
    allowed_local_embedding_models: list[str] = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "BAAI/bge-small-en-v1.5",
    ]

    # Cross-encoder models a config may name for local reranking.
    allowed_reranker_models: list[str] = [
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "BAAI/bge-reranker-base",
    ]

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str | None = None
    cohere_api_key: str | None = None
    cohere_base_url: str = "https://api.cohere.com"

    # Qdrant, for configs with vector_store "qdrant". `qdrant_location` selects the
    # client's embedded mode (":memory:" or a local path): one process only, so
    # it suits tests and single-process demos, not an API plus a worker.
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_location: str | None = None
    qdrant_timeout_seconds: float = 10.0

    # Eval runs cover a whole eval set, so they get a longer job timeout than ingestion.
    eval_run_timeout_seconds: int = 7200

    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"


@lru_cache
def get_settings() -> Settings:
    return Settings()
