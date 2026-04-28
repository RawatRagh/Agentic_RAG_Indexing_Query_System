"""
ingestion/pipeline.py — Orchestrates the full ingestion pipeline.

Flow: Load -> (md convert) -> Split -> Embed -> Store in FAISS index
"""
from __future__ import annotations
from enum import Enum
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from ingestion.doc_loader import load_local_documents, load_s3_documents
from ingestion.splitter import split_documents
from rag.vector_store import FAISSVectorStore
from config import settings


class IndexType(str, Enum):
    VPROCESS = "vprocess"   # stable / validated knowledge
    AGILE = "agile"          # fast-updating knowledge


class IngestionPipeline:
    """
    End-to-end ingestion pipeline that populates a FAISS index.

    Usage
    -----
    pipeline = IngestionPipeline(index_type=IndexType.VPROCESS)
    pipeline.run_from_local("data/docs/stable/")
    """

    def __init__(self, index_type: IndexType = IndexType.VPROCESS):
        self.index_type = index_type
        index_path = (
            settings.VPROCESS_INDEX_PATH
            if index_type == IndexType.VPROCESS
            else settings.AGILE_INDEX_PATH
        )
        self.vector_store = FAISSVectorStore(index_path=index_path)

    # ── Public entry points ────────────────────────────────────────────────

    def run_from_local(
        self,
        directory: str,
        convert_to_md: bool = False,
        use_markdown_splitter: bool = False,
    ) -> int:
        """Ingest all documents in a local directory. Returns chunk count."""
        print(f"[pipeline] Starting LOCAL ingestion into [{self.index_type}] index...")
        raw_docs = load_local_documents(directory, convert_to_md=convert_to_md)
        return self._process(raw_docs, use_markdown_splitter=use_markdown_splitter)

    def run_from_s3(
        self,
        bucket_name: Optional[str] = None,
        prefix: Optional[str] = None,
        convert_to_md: bool = False,
        use_markdown_splitter: bool = False,
    ) -> int:
        """Ingest all documents from an S3 bucket. Returns chunk count."""
        print(f"[pipeline] Starting S3 ingestion into [{self.index_type}] index...")
        raw_docs = load_s3_documents(bucket_name=bucket_name, prefix=prefix, convert_to_md=convert_to_md)
        return self._process(raw_docs, use_markdown_splitter=use_markdown_splitter)

    def run_from_documents(
        self,
        documents: List[Document],
        use_markdown_splitter: bool = False,
    ) -> int:
        """Ingest pre-loaded Document objects directly."""
        return self._process(documents, use_markdown_splitter=use_markdown_splitter)

    # ── Internal ───────────────────────────────────────────────────────────

    def _process(self, raw_docs: List[Document], use_markdown_splitter: bool = False) -> int:
        if not raw_docs:
            print("[pipeline] No documents to ingest.")
            return 0
        chunks = split_documents(raw_docs, use_markdown_splitter=use_markdown_splitter)
        # tag with index type
        for chunk in chunks:
            chunk.metadata["index_type"] = self.index_type.value
        self.vector_store.add_documents(chunks)
        print(f"[pipeline] Ingestion complete. {len(chunks)} chunks added to [{self.index_type}] index.")
        return len(chunks)
