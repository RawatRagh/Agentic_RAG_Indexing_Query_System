"""
ingestion/doc_loader.py — Load documents from local filesystem or AWS S3.
Supports: .pdf, .docx, .txt, .html, .md
"""
from __future__ import annotations
import os, tempfile
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader, Docx2txtLoader, TextLoader, BSHTMLLoader, UnstructuredMarkdownLoader,
)
from config import settings
from ingestion.md_converter import convert_to_markdown

LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
    ".html": BSHTMLLoader,
    ".htm": BSHTMLLoader,
    ".md": UnstructuredMarkdownLoader,
}

def load_local_documents(directory: str, convert_to_md: bool = False, recursive: bool = True) -> List[Document]:
    """Walk directory and load every supported document."""
    base = Path(directory)
    pattern = "**/*" if recursive else "*"
    all_docs: List[Document] = []
    for file_path in base.glob(pattern):
        if not file_path.is_file():
            continue
        docs = _load_single_file(file_path, convert_to_md=convert_to_md)
        all_docs.extend(docs)
    print(f"[doc_loader] Loaded {len(all_docs)} documents from '{directory}'")
    return all_docs

def _load_single_file(file_path: Path, convert_to_md: bool = False) -> List[Document]:
    suffix = file_path.suffix.lower()
    if convert_to_md and suffix not in (".md", ".txt"):
        md_text = convert_to_markdown(file_path)
        if md_text:
            return [Document(
                page_content=md_text,
                metadata={"source": str(file_path), "file_name": file_path.name, "converted_to_md": True},
            )]
    loader_cls = LOADER_MAP.get(suffix)
    if loader_cls is None:
        print(f"[doc_loader] Skipping unsupported file: {file_path.name}")
        return []
    try:
        loader = loader_cls(str(file_path))
        docs = loader.load()
        for doc in docs:
            doc.metadata.setdefault("source", str(file_path))
            doc.metadata["file_name"] = file_path.name
        return docs
    except Exception as exc:
        print(f"[doc_loader] Error loading {file_path.name}: {exc}")
        return []

def load_s3_documents(bucket_name: Optional[str] = None, prefix: Optional[str] = None, convert_to_md: bool = False) -> List[Document]:
    """Download and load documents from an S3 bucket."""
    try:
        import boto3
    except ImportError:
        raise ImportError("boto3 is required for S3 loading. Run: pip install boto3")
    bucket = bucket_name or settings.S3_BUCKET_NAME
    key_prefix = prefix or settings.S3_PREFIX
    if not bucket:
        raise ValueError("S3_BUCKET_NAME must be set in settings or passed explicitly.")
    s3 = boto3.client("s3", region_name=settings.AWS_REGION,
        aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
        aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY)
    paginator = s3.get_paginator("list_objects_v2")
    all_docs: List[Document] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for page in paginator.paginate(Bucket=bucket, Prefix=key_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                file_name = Path(key).name
                suffix = Path(key).suffix.lower()
                if suffix not in LOADER_MAP:
                    continue
                local_path = Path(tmp_dir) / file_name
                s3.download_file(bucket, key, str(local_path))
                docs = _load_single_file(local_path, convert_to_md=convert_to_md)
                for doc in docs:
                    doc.metadata["s3_key"] = key
                    doc.metadata["s3_bucket"] = bucket
                all_docs.extend(docs)
    print(f"[doc_loader] Loaded {len(all_docs)} documents from s3://{bucket}/{key_prefix}")
    return all_docs
