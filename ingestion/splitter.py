"""
ingestion/splitter.py — Chunk documents into smaller pieces for embedding.
"""
from __future__ import annotations
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownTextSplitter
from config import settings


def get_text_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def get_markdown_splitter() -> MarkdownTextSplitter:
    return MarkdownTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )


def split_documents(
    documents: List[Document],
    use_markdown_splitter: bool = False,
) -> List[Document]:
    """Split documents into chunks and enrich metadata."""
    splitter = get_markdown_splitter() if use_markdown_splitter else get_text_splitter()
    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx
    print(f"[splitter] {len(documents)} docs -> {len(chunks)} chunks")
    return chunks
