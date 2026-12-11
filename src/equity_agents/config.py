"""Runtime configuration.

Every knob mirrors an entry in ``.env.example``. Values here are the defaults
used for the $0 local deployment; budget defaults are design TARGETS from
docs/evaluation-plan.md, not measured optima.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- SEC fair access -------------------------------------------------
    # EDGAR rejects missing/generic User-Agent strings; include contact info.
    sec_user_agent: str = Field(
        default="equity-research-agents (contact: you@example.com)"
    )
    sec_data_base_url: str = "https://data.sec.gov"
    sec_rate_per_second: float = 8.0  # stay under the ~10 req/s policy

    # --- Model serving (local only; never on the cloud bill) --------------
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen2.5:7b-instruct"
    judge_model: str = "qwen2.5:7b-instruct"
    embed_model: str = "BAAI/bge-small-en-v1.5"

    # --- Cost control (hard ceilings, enforced by BudgetGuard) -----------
    max_run_tokens: int = 150_000
    max_step_tokens: int = 30_000
    max_agent_tokens: int = 60_000
    # Shadow pricing: local tokens are $0; these annotate "hosted-equivalent".
    shadow_prompt_price_per_1k: float = 0.002
    shadow_completion_price_per_1k: float = 0.006

    # --- Orchestration ----------------------------------------------------
    max_debate_rounds: int = 3
    retry_max_attempts: int = 3
    retry_base_delay_s: float = 2.0
    approval_timeout_s: int = 86_400

    # --- Storage ----------------------------------------------------------
    data_dir: Path = Path("data")
    db_path: Path = Path("data/memory.sqlite")
    trace_dir: Path = Path("data/traces")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (reads .env once)."""
    return Settings()
