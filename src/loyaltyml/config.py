"""Runtime settings, all overridable from LML_* environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: _env("LML_DATABASE_URL", "postgresql://lml:lml@localhost:5612/lml"))
    world: str = field(default_factory=lambda: _env("LML_WORLD", "full"))
    token_secret: str = field(default_factory=lambda: _env("LML_TOKEN_SECRET", "dev-token-secret-change-me"))
    copy_provider: str = field(default_factory=lambda: _env("LML_COPY_PROVIDER", "fake"))
    judge_provider: str = field(default_factory=lambda: _env("LML_JUDGE_PROVIDER", "fake"))
    copy_model: str = field(default_factory=lambda: _env("LML_COPY_MODEL", "claude-opus-5-5"))
    judge_model: str = field(default_factory=lambda: _env("LML_JUDGE_MODEL", "claude-sonnet-5-5"))
    prompt_version: str = field(default_factory=lambda: _env("LML_PROMPT_VERSION", "copy-v3"))
    export_dir: str = field(default_factory=lambda: _env("LML_EXPORT_DIR", "exports"))
    lgbm_threads: int = field(default_factory=lambda: int(_env("LML_LGBM_THREADS", "4")))
    cost_budget_per_draft: float = field(default_factory=lambda: float(_env("LML_COST_BUDGET_PER_DRAFT", "0.04")))


def settings() -> Settings:
    return Settings()
