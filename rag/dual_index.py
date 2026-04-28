"""
rag/dual_index.py — Manages the two FAISS indexes (V-process + Agile).

V-Process index: stable, validated knowledge (e.g. policies, manuals)
Agile index    : fast-updating knowledge (e.g. recent reports, news)
"""
from __future__ import annotations
from typing import List, Optional, Tuple
from langchain_core.documents import Document
from rag.vector_store import FAISSVectorStore
from config import settings


class DualIndexRAG:
    """
    Unified retriever that queries BOTH indexes and merges results.
    """

    def __init__(self):
        self.vprocess_store = FAISSVectorStore(index_path=settings.VPROCESS_INDEX_PATH)
        self.agile_store = FAISSVectorStore(index_path=settings.AGILE_INDEX_PATH)

    # ── Retrieval ──────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        index: str = "both",
    ) -> List[Document]:
        """
        Retrieve relevant documents.

        Parameters
        ----------
        query : str
            The search query.
        k : int
            Number of results per index (defaults to settings.RETRIEVER_K).
        index : "both" | "vprocess" | "agile"
            Which index(es) to query.

        Returns
        -------
        List[Document] — deduplicated, merged results.
        """
        k = k or settings.RETRIEVER_K
        results: List[Document] = []

        if index in ("both", "vprocess") and not self.vprocess_store.is_empty:
            results += self.vprocess_store.similarity_search(query, k=k)

        if index in ("both", "agile") and not self.agile_store.is_empty:
            results += self.agile_store.similarity_search(query, k=k)

        return self._deduplicate(results)

    def retrieve_with_scores(
        self,
        query: str,
        k: Optional[int] = None,
        index: str = "both",
    ) -> List[Tuple[Document, float]]:
        """Same as retrieve() but returns (document, score) tuples."""
        k = k or settings.RETRIEVER_K
        results: List[Tuple[Document, float]] = []

        if index in ("both", "vprocess") and not self.vprocess_store.is_empty:
            results += self.vprocess_store.similarity_search_with_score(query, k=k)

        if index in ("both", "agile") and not self.agile_store.is_empty:
            results += self.agile_store.similarity_search_with_score(query, k=k)

        # Sort by score ascending (FAISS: lower = more similar)
        results.sort(key=lambda x: x[1])
        return results[:k * 2]

    def get_vprocess_retriever(self):
        return self.vprocess_store.as_retriever(
            k=settings.RETRIEVER_K,
            score_threshold=settings.RETRIEVER_SCORE_THRESHOLD,
        )

    def get_agile_retriever(self):
        return self.agile_store.as_retriever(
            k=settings.RETRIEVER_K,
            score_threshold=settings.RETRIEVER_SCORE_THRESHOLD,
        )

    # ── Helpers ────────────────────────────────────────────────────────────

    @staticmethod
    def _deduplicate(docs: List[Document]) -> List[Document]:
        seen: set[str] = set()
        unique: List[Document] = []
        for doc in docs:
            key = doc.page_content[:200]
            if key not in seen:
                seen.add(key)
                unique.append(doc)
        return unique

    @property
    def status(self) -> dict:
        return {
            "vprocess_empty": self.vprocess_store.is_empty,
            "agile_empty": self.agile_store.is_empty,
        }
