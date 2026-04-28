# Agentic Dual-Index RAG System

> **Stack:** Python · LangChain · OpenAI GPT-4o-mini · FAISS · Streamlit

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Streamlit UI  (app.py)                       │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ HTTP / in-process
┌───────────────────────────────▼─────────────────────────────────────┐
│                     RAGAgent  (agents/rag_agent.py)                 │
│   GPT-4o-mini + LangChain ReAct loop + ConversationBufferMemory     │
└──────────┬──────────────────────────────┬───────────────────────────┘
           │ search_vprocess_index        │ search_agile_index
           │ search_all_indexes           │
┌──────────▼──────────┐        ┌──────────▼──────────┐
│  RAG Index 1        │        │  RAG Index 2         │
│  V-Process (FAISS)  │        │  Agile (FAISS)       │
│  Stable knowledge   │        │  Fast-update content │
└──────────┬──────────┘        └──────────┬───────────┘
           └─────────────┬────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────────────┐
│              Ingestion Pipeline  (ingestion/pipeline.py)            │
│  Doc Loader → md_converter (add-on) → Splitter → Embedder → FAISS  │
│  Sources: Local files  |  AWS S3                                    │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```text
agentic_rag/
|-- app.py                      <- Streamlit entry point
|-- config/
|   |-- __init__.py             <- Exports settings
|   `-- config.py               <- Pydantic settings (reads .env)
|-- requirements.txt
|-- .env.example                <- Copy to .env and fill in
|
|-- agents/
|   `-- rag_agent.py            <- LangChain ReAct agent + GPT-4o-mini
|
|-- rag/
|   |-- dual_index.py           <- Unified retriever (V-Process + Agile)
|   `-- vector_store.py         <- FAISS wrapper (load/save/add/search)
|
|-- ingestion/
|   |-- pipeline.py             <- Orchestrates Load->Split->Embed->Store
|   |-- doc_loader.py           <- Local + S3 document loaders
|   |-- splitter.py             <- Recursive + Markdown-aware splitters
|   |-- embedder.py             <- OpenAI text-embedding-3-small
|   `-- md_converter.py         <- PDF/DOCX/HTML -> Markdown add-on
|
|-- tools/
|   `-- rag_tools.py            <- LangChain @tool definitions for agent
|
`-- utils/
    `-- metrics.py              <- Retrieval quality metrics
```
---

## Quick Start

### 1. Clone & install

```bash
git clone <repo>
cd agentic_rag

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY (required)
# Optionally set AWS_* variables for S3 ingestion
```

### 3. Run the app

```bash
streamlit run app.py
```

---

## Programmatic Ingestion (CLI / Scripts)

### Ingest local documents into V-Process index

```python
from ingestion.pipeline import IngestionPipeline, IndexType

pipeline = IngestionPipeline(index_type=IndexType.VPROCESS)
pipeline.run_from_local("data/docs/stable/", convert_to_md=True)
```

### Ingest from S3 into Agile index

```python
from ingestion.pipeline import IngestionPipeline, IndexType

pipeline = IngestionPipeline(index_type=IndexType.AGILE)
pipeline.run_from_s3(bucket_name="my-bucket", prefix="recent-reports/")
```

### Query the agent directly

```python
from agents.rag_agent import RAGAgent

agent = RAGAgent()
result = agent.chat("What does the Q3 report say about revenue?")
print(result["answer"])
print("Sources:", result["sources"])
```

---

## Dual Index Design

| Index | Purpose | Update Frequency | Example Content |
|-------|---------|-----------------|-----------------|
| **V-Process** | Stable, validated knowledge | Low (manual) | Policies, manuals, compliance docs |
| **Agile** | Fast-updating knowledge | High (automated) | Sprint reports, news, recent uploads |

The agent picks the right index automatically via its tool descriptions.
Use `search_all_indexes` when the agent is unsure — it queries both and deduplicates.

---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | ✅ | — | OpenAI API key |
| `LLM_MODEL` | ❌ | `gpt-4o-mini` | OpenAI chat model |
| `EMBEDDING_MODEL` | ❌ | `text-embedding-3-small` | Embedding model |
| `VPROCESS_INDEX_PATH` | ❌ | `indexes/vprocess` | FAISS index path |
| `AGILE_INDEX_PATH` | ❌ | `indexes/agile` | FAISS index path |
| `CHUNK_SIZE` | ❌ | `1000` | Token chunk size |
| `CHUNK_OVERLAP` | ❌ | `200` | Chunk overlap |
| `RETRIEVER_K` | ❌ | `5` | Docs returned per query |
| `AWS_ACCESS_KEY_ID` | ❌ | — | For S3 ingestion |
| `AWS_SECRET_ACCESS_KEY` | ❌ | — | For S3 ingestion |
| `S3_BUCKET_NAME` | ❌ | — | S3 bucket for ingestion |


