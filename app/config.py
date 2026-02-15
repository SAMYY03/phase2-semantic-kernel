"""App config"""

from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    """Holds application settings."""

    ollama_endpoint: str
    ollama_model: str
    database_path: str
    mcp_endpoint: str

    @staticmethod
    def from_env() -> "Settings":
        """Loads settings from environment variables."""
        return Settings(
            ollama_endpoint=os.getenv("OLLAMA_ENDPOINT", "http://localhost:11434"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            database_path=os.getenv("DATABASE_PATH", "./tasks.db"),
            mcp_endpoint=os.getenv("MCP_ENDPOINT", "http://localhost:3333"),
        )
