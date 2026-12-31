"""Runtime settings read from the environment (and `.env` via the CLI).

One frozen dataclass instead of a settings framework: the project has ~20 knobs,
all strings or numbers, and tests build a `Settings` directly with overrides.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(
        default_factory=lambda: Path(_env("PROVDESK_DATA_DIR", str(ROOT / "data")))
    )
    state_dir: Path = field(
        default_factory=lambda: Path(_env("PROVDESK_STATE_DIR", str(ROOT / ".provdesk")))
    )
    # "hash" runs fully offline; "ollama" calls a local Ollama server for embeddings.
    embedder: str = field(default_factory=lambda: _env("PROVDESK_EMBEDDER", "hash"))
    ollama_url: str = field(default_factory=lambda: _env("OLLAMA_URL", "http://localhost:11434"))
    ollama_embed_model: str = field(
        default_factory=lambda: _env("OLLAMA_EMBED_MODEL", "embeddinggemma")
    )
    # "scripted" replays a deterministic plan (no API key needed); "claude" calls the API.
    llm: str = field(default_factory=lambda: _env("PROVDESK_LLM", "scripted"))
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY", ""))
    model_worker: str = field(
        default_factory=lambda: _env("PROVDESK_MODEL_WORKER", "claude-haiku-5-5")
    )
    model_lead: str = field(
        default_factory=lambda: _env("PROVDESK_MODEL_LEAD", "claude-sonnet-5-5")
    )
    model_vision: str = field(
        default_factory=lambda: _env("PROVDESK_MODEL_VISION", "claude-haiku-5-5")
    )
    budget_usd: float = field(default_factory=lambda: float(_env("PROVDESK_BUDGET_USD", "0.50")))
    opensanctions_api_key: str = field(default_factory=lambda: _env("OPENSANCTIONS_API_KEY", ""))
    census_api_key: str = field(default_factory=lambda: _env("CENSUS_API_KEY", ""))
    screening_threshold: float = field(
        default_factory=lambda: float(_env("PROVDESK_SCREEN_THRESHOLD", "0.90"))
    )
    # Signing keys: HMAC for ACS envelopes, signed file URLs and person pseudonyms.
    acs_secret: str = field(default_factory=lambda: _env("PROVDESK_ACS_SECRET", "dev-acs-secret"))
    url_secret: str = field(default_factory=lambda: _env("PROVDESK_URL_SECRET", "dev-url-secret"))
    pseudonym_secret: str = field(
        default_factory=lambda: _env("PROVDESK_PSEUDONYM_SECRET", "dev-pseudonym-secret")
    )
    api_token: str = field(default_factory=lambda: _env("PROVDESK_API_TOKEN", "dev-token"))
    compliance_token: str = field(
        default_factory=lambda: _env("PROVDESK_COMPLIANCE_TOKEN", "dev-compliance-token")
    )
    public_base_url: str = field(
        default_factory=lambda: _env("PROVDESK_PUBLIC_URL", "http://localhost:8000")
    )
    upload_retention_days: int = field(
        default_factory=lambda: int(_env("PROVDESK_UPLOAD_RETENTION_DAYS", "30"))
    )
    max_upload_bytes: int = field(
        default_factory=lambda: int(_env("PROVDESK_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    )
    otlp_endpoint: str = field(default_factory=lambda: _env("OTEL_EXPORTER_OTLP_ENDPOINT", ""))

    @property
    def chroma_dir(self) -> Path:
        return self.state_dir / "chroma"

    @property
    def uploads_dir(self) -> Path:
        return self.state_dir / "uploads"

    @property
    def chunks_path(self) -> Path:
        return self.state_dir / "chunks.jsonl"

    def with_overrides(self, **kwargs: object) -> Settings:
        return replace(self, **kwargs)  # type: ignore[arg-type]

    def is_dev_secret(self) -> bool:
        return any(
            s.startswith("dev-")
            for s in (
                self.acs_secret,
                self.url_secret,
                self.pseudonym_secret,
                self.api_token,
                self.compliance_token,
            )
        )


def get_settings() -> Settings:
    return Settings()
