"""
ingestion/embedder.py — OpenAI embedding wrapper
"""
from typing import Optional

from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr
from config import settings

_runtime_openai_api_key: Optional[str] = None


def set_runtime_openai_api_key(api_key: Optional[str]) -> None:
    """Set API key used by embeddings for the current app runtime/session."""
    global _runtime_openai_api_key
    _runtime_openai_api_key = api_key.strip() if api_key else None


def get_active_openai_api_key() -> str:
    return _runtime_openai_api_key or settings.OPENAI_API_KEY


def get_embeddings() -> OpenAIEmbeddings:
    """Return a cached OpenAIEmbeddings instance."""
    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        api_key=SecretStr(get_active_openai_api_key()),
    )
