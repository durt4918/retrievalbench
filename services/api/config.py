"""Environment-driven configuration for the RetrievalBench FastAPI service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from packages.contracts.schemas import RuntimeMode

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(raw: str | None, default_rel: str) -> Path:
    value = (raw or "").strip() or default_rel
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate.resolve()
    return (REPO_ROOT / candidate).resolve()


def parse_runtime_mode(raw_mode: str | None) -> RuntimeMode:
    """Parse RETRIEVALBENCH_MODE into RuntimeMode, defaulting to REPLAY."""
    normalized = (raw_mode or "replay").strip().lower() or "replay"
    if normalized == RuntimeMode.REPLAY.value:
        return RuntimeMode.REPLAY
    if normalized == RuntimeMode.LIVE.value:
        return RuntimeMode.LIVE
    raise ValueError(
        f"Invalid RETRIEVALBENCH_MODE={raw_mode!r}; expected 'replay' or 'live'"
    )


@dataclass(frozen=True, slots=True)
class Settings:
    """Resolved runtime configuration for RetrievalBench API."""

    mode: RuntimeMode
    gemini_api_key: str | None
    gemini_model: str
    port: int
    artifacts_dir: Path
    web_dist_dir: Path

    @property
    def gemini_configured(self) -> bool:
        return bool(self.gemini_api_key)


def load_settings() -> Settings:
    """Load Settings from environment variables."""
    mode = parse_runtime_mode(os.getenv("RETRIEVALBENCH_MODE"))
    raw_key = os.getenv("GEMINI_API_KEY")
    gemini_api_key = raw_key.strip() if raw_key and raw_key.strip() else None
    gemini_model = (os.getenv("GEMINI_MODEL") or "").strip() or "gemini-2.0-flash"

    raw_port = (os.getenv("PORT") or "8000").strip() or "8000"
    port = int(raw_port)

    artifacts_dir = _resolve_path(os.getenv("ARTIFACTS_DIR"), "evals/artifacts")
    web_dist_dir = _resolve_path(os.getenv("WEB_DIST_DIR"), "apps/web/dist")

    return Settings(
        mode=mode,
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        port=port,
        artifacts_dir=artifacts_dir,
        web_dist_dir=web_dist_dir,
    )
