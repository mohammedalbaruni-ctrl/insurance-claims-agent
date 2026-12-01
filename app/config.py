"""Settings, read from environment variables or a .env file.

Secrets (the API key) never live in code. See .env.example.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="ICA_", extra="ignore")

    # LLM served by a local Ollama instance (no paid API needed)
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen3.5:4b"
    embedding_model: str = "nomic-embed-text"

    # "bm25" works fully offline; "embeddings" uses the Ollama embedding model
    retriever: str = "bm25"
    top_k: int = 3

    db_path: Path = ROOT / "data" / "insurance.db"
    policies_dir: Path = ROOT / "data" / "policies"

    # If empty, the API runs without auth (local dev only; a warning is logged)
    api_key: SecretStr = SecretStr("")

    max_agent_steps: int = 8
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
