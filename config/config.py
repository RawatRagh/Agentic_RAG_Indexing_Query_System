"""
config/config.py — Centralised settings loaded from .env
"""
from functools import lru_cache
import os
from typing import Optional
import certifi
import certifi
import truststore
from pydantic_settings import BaseSettings, SettingsConfigDict
truststore.inject_into_ssl()
os.environ['SSL_CERT_FILE'] = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # ── OpenAI ────────────────────────────────────────────────────────────────
    OPENAI_API_KEY: str = ""

    # ── LLM ───────────────────────────────────────────────────────────────────
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 2048

    # ── Embeddings ────────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "text-embedding-3-small"

    # ── FAISS Index Paths ─────────────────────────────────────────────────────
    VPROCESS_INDEX_PATH: str = "indexes/vprocess"   # stable / versioned index
    AGILE_INDEX_PATH: str = "indexes/agile"          # fast-update agile index

    # ── Chunking ──────────────────────────────────────────────────────────────
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200

    # ── Retriever ─────────────────────────────────────────────────────────────
    RETRIEVER_K: int = 5                 # documents returned per query
    RETRIEVER_SCORE_THRESHOLD: float = 0.3

    # ── AWS / S3  (optional) ──────────────────────────────────────────────────
    AWS_ACCESS_KEY_ID: Optional[str] = None
    AWS_SECRET_ACCESS_KEY: Optional[str] = None
    AWS_REGION: str = "us-east-1"
    S3_BUCKET_NAME: Optional[str] = None
    S3_PREFIX: str = ""

    # ── Agent ─────────────────────────────────────────────────────────────────
    AGENT_MAX_ITERATIONS: int = 10
    AGENT_VERBOSE: bool = True

    # ── Streamlit ─────────────────────────────────────────────────────────────
    APP_TITLE: str = "Agentic RAG Assistant"
    APP_ICON: str = "🤖"
    



@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
