"""
utils/metrics.py — Lightweight retrieval & generation quality metrics.
"""
from __future__ import annotations
from typing import List, Tuple, Optional
from langchain_core.documents import Document


def context_relevance(query: str, docs: List[Document]) -> float:
    """
    Naive keyword-overlap relevance score between query and retrieved docs.
    Returns a value between 0.0 and 1.0.
    """
    if not docs:
        return 0.0
    query_terms = set(query.lower().split())
    scores = []
    for doc in docs:
        doc_terms = set(doc.page_content.lower().split())
        if not doc_terms:
            scores.append(0.0)
            continue
        overlap = query_terms.intersection(doc_terms)
        scores.append(len(overlap) / len(query_terms))
    return round(sum(scores) / len(scores), 4)


def answer_groundedness(answer: str, docs: List[Document]) -> float:
    """
    Check what fraction of answer sentences are grounded in retrieved docs.
    Rough proxy — for production, use a dedicated NLI model.
    """
    if not answer or not docs:
        return 0.0
    combined_context = " ".join(d.page_content.lower() for d in docs)
    context_words = set(combined_context.split())
    sentences = [s.strip() for s in answer.split(".") if s.strip()]
    if not sentences:
        return 0.0
    grounded = 0
    for sentence in sentences:
        words = set(sentence.lower().split())
        if len(words) == 0:
            continue
        overlap = words.intersection(context_words)
        if len(overlap) / len(words) >= 0.5:
            grounded += 1
    return round(grounded / len(sentences), 4)


def retrieval_summary(
    query: str,
    docs: List[Document],
    scores: Optional[List[float]] = None,
) -> dict:
    """Return a metrics summary dict for display in the UI."""
    return {
        "query": query,
        "num_docs_retrieved": len(docs),
        "context_relevance": context_relevance(query, docs),
        "avg_faiss_score": round(sum(scores) / len(scores), 4) if scores else None,
        "sources": list({d.metadata.get("source", "unknown") for d in docs}),
    }
