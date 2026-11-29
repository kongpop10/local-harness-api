from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment and optional local .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Upstream Ignis (:8080) — empty upstream_model & 0 lanes auto-discover from /v1/models
    upstream_base_url: str = "http://127.0.0.1:8080/v1"
    upstream_model: str = ""
    max_upstream_lanes: int = 0
    upstream_model_cache_ttl_sec: float = 15.0

    # Decision Plane (Ignis native /v1/systemone, OpenAI chat fallback, + Jev overflow)
    decision_backend: Literal["cascade", "ignis_only", "jev_only", "openai_chat"] = "cascade"
    decision_disable_thinking: bool = True
    jev_base_url: str = "https://api.typesafe.ai/v1"
    jev_model: str = "jev-1.14"
    jev_api_token: SecretStr | None = None
    jev_env_file: Path | None = Path("~/.jive/.env")
    privacy_local_only: bool = False
    noul_pass_threshold: float = 0.85
    noul_fail_threshold: float = 0.30
    choice_confidence_threshold: float = 0.80

    # Gateway listener (defaults to 127.0.0.1:8092 + optional Tailscale interface)
    gateway_host: str = "127.0.0.1"
    gateway_port: int = 8092
    gateway_bind_tailscale: bool = True
    gateway_api_key: SecretStr | None = None
    default_reasoning_mode: Literal["hybrid", "telemetry_only", "verbose"] = "hybrid"

    # Sandbox & Workspace
    sandbox_bwrap_bin: Path = Path("/usr/bin/bwrap")
    sandbox_timeout_sec: int = 30
    sandbox_cpu_sec: int = 20
    sandbox_max_mem_mb: int = 2048
    data_dir: Path = Path("./data")
    max_run_history: int = 200

    # Retrieval
    vision_pdf_fallback: bool = True
    web_search_provider: Literal["none", "tavily", "brave", "searxng"] = "none"
    web_search_api_key: SecretStr | None = None
    searxng_url: str | None = None
