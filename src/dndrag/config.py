import functools

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Singleton extending BaseSettings by the .env
    variables with sanity check"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(..., min_length=10)
    embedding_model: str = "gemini-embedding-2"  # Could use also huggingface models
    generation_model: str = "gemini-3.8-flash"
    chroma_host: str = "localhost"
    chroma_port: int = Field(default=8080, ge=1, le=65535)
    chroma_collection: str = "dnd_lore"


@functools.lru_cache
def get_settings() -> Settings:
    """Returns settings and caches them"""
    return Settings()
