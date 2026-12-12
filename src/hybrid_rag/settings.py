import json
import os
from typing import Annotated

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


def _default_onnx_threads() -> int:
    explicit = os.getenv("OMP_NUM_THREADS") or os.getenv("ONNXRUNTIME_INTRA_OP_THREAD_NUM")
    if explicit:
        try:
            return max(1, int(explicit))
        except ValueError:
            pass
    cpu_limit_raw = os.getenv("CONTAINER_CPU_LIMIT")
    if cpu_limit_raw:
        try:
            return max(1, min(4, int(float(cpu_limit_raw))))
        except ValueError:
            pass
    return max(1, min(4, os.cpu_count() or 1))


_DEFAULT_ONNX_THREADS = _default_onnx_threads()
os.environ.setdefault("OMP_NUM_THREADS", str(_DEFAULT_ONNX_THREADS))
os.environ.setdefault("ONNXRUNTIME_INTRA_OP_THREAD_NUM", str(_DEFAULT_ONNX_THREADS))

_DEFAULT_DEV_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://localhost:8080",
    "http://localhost:7860",
]


def _parse_origins(value: object) -> list[str]:
    """Parse a comma-separated string, JSON list string, or list of CORS origins."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(origin).strip() for origin in value if str(origin).strip()]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(origin).strip() for origin in parsed if str(origin).strip()]
            except json.JSONDecodeError:
                pass
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return []


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = Field(
        default="postgresql+psycopg://localhost/hybrid_rag",
        description="SQLAlchemy connection string (pooled endpoint for app)",
    )
    database_url_direct: str | None = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL_DIRECT", os.getenv("DATABASE_URL_UNPOOLED")
        ),
        description="Direct (non-pooler) endpoint for Alembic migrations",
    )
    db_pool_pre_ping: bool = True
    db_pool_recycle: int = 180
    db_pool_size: int = 10
    db_max_overflow: int = 10
    db_pool_timeout: int = 10
    onnx_threads: int = Field(default_factory=_default_onnx_threads)
    reranker_max_chars: int = 0

    @field_validator("database_url", "database_url_direct", mode="before")
    @classmethod
    def normalize_postgres_url(cls, v: str | None) -> str | None:
        if not v:
            return v
        # Normalize driver prefix
        if v.startswith("postgres://"):
            v = "postgresql+psycopg://" + v[len("postgres://") :]
        elif v.startswith("postgresql://"):
            v = "postgresql+psycopg://" + v[len("postgresql://") :]

        # Robustly encode password if it contains '@' or special characters
        if "://" in v:
            import urllib.parse

            scheme, remainder = v.split("://", 1)
            if "@" in remainder:
                userinfo, host_path = remainder.rsplit("@", 1)
                if ":" in userinfo:
                    user, pw = userinfo.split(":", 1)
                    pw = urllib.parse.quote_plus(urllib.parse.unquote_plus(pw))
                    return f"{scheme}://{user}:{pw}@{host_path}"
        return v

    # Storage (S3-compatible)
    aws_endpoint_url_s3: str | None = None
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_region: str = "ap-southeast-1"
    s3_bucket: str = "uploads"

    # Gemini
    gemini_api_key: str | None = None
    gemini_api_keys: Annotated[list[str], NoDecode] = Field(default_factory=list)
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_verifier_model: str = "gemini-3.5-flash"

    # Additional Providers (Groq & Local Ollama)
    groq_api_key: str | None = None
    groq_fast_model: str = "openai/gpt-oss-20b"
    auxiliary_llm_provider: str = "auto"
    ollama_host: str = "http://localhost:11434"

    # Embedding & reranking
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"

    # Cache paths
    hf_home: str = Field(
        default_factory=lambda: os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
        alias="HF_HOME",
    )
    fastembed_cache_path: str = Field(
        default_factory=lambda: os.getenv(
            "FASTEMBED_CACHE_PATH", os.path.expanduser("~/.cache/fastembed")
        ),
        alias="FASTEMBED_CACHE_PATH",
    )

    # Application
    app_env: str = "development"
    log_level: str = "INFO"
    uvicorn_workers: int = 1
    uvicorn_host: str = "0.0.0.0"
    uvicorn_port: int = 7860

    # Security
    frontend_url: str | None = None
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    request_timeout_seconds: int = 120
    max_pdf_pages: int = 500

    @field_validator("cors_origins", "gemini_api_keys", mode="before")
    @classmethod
    def parse_string_lists(cls, v: object) -> list[str]:
        return _parse_origins(v)

    @model_validator(mode="after")
    def resolve_cors_and_keys(self) -> "Settings":
        if not self.cors_origins:
            if self.frontend_url:
                self.cors_origins = _parse_origins(self.frontend_url)
            elif not self.is_production:
                self.cors_origins = list(_DEFAULT_DEV_CORS_ORIGINS)

        if not self.gemini_api_keys:
            env_keys = os.getenv("GEMINI_API_KEYS")
            if env_keys:
                self.gemini_api_keys = _parse_origins(env_keys)
            elif self.gemini_api_key:
                self.gemini_api_keys = [self.gemini_api_key]
        elif self.gemini_api_key and self.gemini_api_key not in self.gemini_api_keys:
            self.gemini_api_keys.insert(0, self.gemini_api_key)

        return self

    # Rate limits & Retention
    rate_limit_per_minute: int = 20
    rate_limit_per_day: int = 100
    upload_rate_limit_per_minute: int = 5
    document_retention_hours: int = 24

    # Storage quotas (overridable via environment variables e.g. for Azure PostgreSQL 32 GB)
    max_upload_size_mb: int = 50
    max_documents_count: int = 50
    max_storage_mb: int = 200
    max_chunks_count: int = 35000

    # BM25 snapshot persistence (Azure Blob / S3)
    bm25_use_blob: bool = False
    bm25_blob_prefix: str = "bm25-indices"

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    def apply_cache_env(self) -> None:
        """Set cache environment variables to protect C: drive."""
        os.environ.setdefault("HF_HOME", self.hf_home)
        os.environ.setdefault("FASTEMBED_CACHE_PATH", self.fastembed_cache_path)


settings = Settings()
