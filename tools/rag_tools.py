"""
tools/rag_tools.py — LangChain tools that expose the dual-index RAG to the agent.
"""
from __future__ import annotations
from typing import Optional
from langchain.tools import tool
from rag.dual_index import DualIndexRAG

# Shared instance (lazy-loaded once)
_dual_rag: Optional[DualIndexRAG] = None

def get_dual_rag() -> DualIndexRAG:
    global _dual_rag
    if _dual_rag is None:
        _dual_rag = DualIndexRAG()
    return _dual_rag


def reset_dual_rag() -> None:
    """Drop cached DualIndexRAG so fresh indexes are loaded on next search."""
    global _dual_rag
    _dual_rag = None


@tool
def search_vprocess_index(query: str) -> str:
    """
    Search the V-Process (stable/validated) knowledge index.
    Use for queries about established policies, procedures, manuals, or
    any well-validated reference content.
    """
    rag = get_dual_rag()
    if rag.vprocess_store.is_empty:
        return "V-Process index is empty. Please ingest documents first."
    docs = rag.retrieve(query, index="vprocess")
    if not docs:
        return "No relevant documents found in the V-Process index."
    return _format_results(docs, label="V-Process")


@tool
def search_agile_index(query: str) -> str:
    """
    Search the Agile (fast-updating) knowledge index.
    Use for queries about recent updates, news, sprint reports, or
    any frequently-changing content.
    """
    rag = get_dual_rag()
    if rag.agile_store.is_empty:
        return "Agile index is empty. Please ingest documents first."
    docs = rag.retrieve(query, index="agile")
    if not docs:
        return "No relevant documents found in the Agile index."
    return _format_results(docs, label="Agile")


@tool
def search_all_indexes(query: str) -> str:
    """
    Search BOTH the V-Process and Agile indexes simultaneously.
    Use when you are unsure which index holds the relevant information,
    or when you need a comprehensive answer spanning both knowledge bases.
    """
    rag = get_dual_rag()
    if rag.vprocess_store.is_empty and rag.agile_store.is_empty:
        return "Both indexes are empty. Please ingest documents first."
    docs = rag.retrieve(query, index="both")
    if not docs:
        return "No relevant documents found in either index."
    return _format_results(docs, label="All Indexes")


def _format_results(docs, label: str) -> str:
    parts = [f"[{label}] Found {len(docs)} relevant document(s):\n"]
    for i, doc in enumerate(docs, 1):
        src = doc.metadata.get("source", "unknown")
        idx_type = doc.metadata.get("index_type", "unknown")
        parts.append(
            f"--- Result {i} (source: {src}, index: {idx_type}) ---\n"
            f"{doc.page_content}\n"
        )
    return "\n".join(parts)


# Exported list of all RAG tools
RAG_TOOLS = [search_vprocess_index, search_agile_index, search_all_indexes]
