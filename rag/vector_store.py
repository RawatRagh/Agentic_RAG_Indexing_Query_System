"""
rag/vector_store.py — FAISS vector store wrapper with persistence.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from ingestion.embedder import get_embeddings


class FAISSVectorStore:
    """
    Thin wrapper around LangChain FAISS with load/save/add_documents helpers.
    """

    def __init__(self, index_path: str):
        self.index_path = index_path
        self.embeddings = get_embeddings()
        self._store: Optional[FAISS] = None
        self._load_if_exists()

    # ── Store lifecycle ────────────────────────────────────────────────────

    def _load_if_exists(self) -> None:
        if Path(self.index_path).exists():
            try:
                self._store = FAISS.load_local(
                    self.index_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
                print(f"[vector_store] Loaded existing index from '{self.index_path}'")
            except Exception as exc:
                print(f"[vector_store] Could not load index: {exc}")
                self._store = None

    def save(self) -> None:
        if self._store:
            Path(self.index_path).mkdir(parents=True, exist_ok=True)
            self._store.save_local(self.index_path)
            print(f"[vector_store] Index saved to '{self.index_path}'")

    # ── Document management ────────────────────────────────────────────────

    def add_documents(self, documents: List[Document]) -> None:
        if not documents:
            return
        if self._store is None:
            self._store = FAISS.from_documents(documents, self.embeddings)
        else:
            self._store.add_documents(documents)
        self.save()

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        if self._store is None:
            return []
        return self._store.similarity_search(query, k=k)

    def similarity_search_with_score(self, query: str, k: int = 5):
        if self._store is None:
            return []
        return self._store.similarity_search_with_score(query, k=k)

    def as_retriever(self, k: int = 5, score_threshold: float = 0.3):
        if self._store is None:
            raise RuntimeError("Vector store is empty. Run ingestion pipeline first.")
        return self._store.as_retriever(
            search_type="similarity_score_threshold",
            search_kwargs={"k": k, "score_threshold": score_threshold},
        )

    @property
    def is_empty(self) -> bool:
        return self._store is None
