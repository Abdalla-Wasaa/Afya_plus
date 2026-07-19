"""Centralized runtime configuration.

Every tunable that varies between a laptop run (local Ollama daemon) and a
graded run (Ollama Cloud) lives here. Import `get_settings()` instead of
calling `os.getenv` directly elsewhere in the codebase.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    ollama_api_key: str
    ollama_base_url: str
    ollama_chat_model: str
    embed_model_name: str
    knowledge_base_dir: Path
    chroma_persist_dir: Path
    chroma_collection_name: str
    chunk_size: int
    chunk_overlap: int
    retrieval_top_k: int
    agent_temperature: float
    max_output_tokens: int

    @property
    def is_cloud_endpoint(self) -> bool:
        return "ollama.com" in self.ollama_base_url

    @property
    def client_kwargs(self) -> dict:
        """Extra kwargs for the underlying ollama.Client (auth header for cloud)."""
        if self.is_cloud_endpoint:
            return {"headers": {"Authorization": f"Bearer {self.ollama_api_key}"}}
        return {}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load, validate, and cache settings for the lifetime of the process."""
    load_dotenv(PROJECT_ROOT / ".env")

    base_url = os.getenv("OLLAMA_BASE_URL", "https://ollama.com")
    api_key = os.getenv("OLLAMA_API_KEY", "")
    if "ollama.com" in base_url and (not api_key or api_key == "REPLACE_ME"):
        raise RuntimeError(
            "OLLAMA_API_KEY is required when OLLAMA_BASE_URL points at Ollama "
            "Cloud. Set a real key in .env (see .env.example), or point "
            "OLLAMA_BASE_URL at a local daemon, e.g. http://localhost:11434."
        )

    return Settings(
        ollama_api_key=api_key,
        ollama_base_url=base_url,
        ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "qwen3:32b-cloud"),
        embed_model_name=os.getenv(
            "EMBED_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        knowledge_base_dir=PROJECT_ROOT / os.getenv(
            "KNOWLEDGE_BASE_DIR", "data/knowledge_base"
        ),
        chroma_persist_dir=PROJECT_ROOT / os.getenv(
            "CHROMA_PERSIST_DIR", "data/chroma_db"
        ),
        chroma_collection_name=os.getenv(
            "CHROMA_COLLECTION_NAME", "afyaplus_compliance"
        ),
        chunk_size=int(os.getenv("CHUNK_SIZE", "512")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "64")),
        retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "3")),
        agent_temperature=float(os.getenv("AGENT_TEMPERATURE", "0.0")),
        max_output_tokens=int(os.getenv("MAX_OUTPUT_TOKENS", "512")),
    )
