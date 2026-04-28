# Agentic RAG Project Architecture

```mermaid
flowchart TD
  User["User"] --> UI["Streamlit UI<br/>app.py"]
  UI --> Agent["RAG Agent<br/>agents/rag_agent.py"]
  UI --> Ingest["Ingestion Pipeline<br/>ingestion/pipeline.py"]

  subgraph AgentRuntime["Agent Runtime Path"]
    Agent --> LLM["ChatOpenAI LLM<br/>langchain_openai"]
    Agent --> Tools["RAG Tools<br/>tools/rag_tools.py"]
    Tools --> Dual["DualIndexRAG<br/>rag/dual_index.py"]
    Dual --> VStore["FAISS V-Process<br/>indexes/vprocess"]
    Dual --> AStore["FAISS Agile<br/>indexes/agile"]
  end

  subgraph IngestionPath["Ingestion Path"]
    Ingest --> Loader["Document Loader<br/>ingestion/doc_loader.py"]
    Loader --> Converter["Markdown Converter (optional)<br/>ingestion/md_converter.py"]
    Converter --> Splitter["Text Splitter<br/>ingestion/splitter.py"]
    Splitter --> Embed["OpenAI Embeddings<br/>ingestion/embedder.py"]
    Embed --> WriteV["Write V-Process Index"]
    Embed --> WriteA["Write Agile Index"]
    WriteV --> VStore
    WriteA --> AStore
  end

  LocalFiles["Local Files (.pdf/.docx/.txt/.html/.md)"] --> Loader
  S3["AWS S3 (optional)"] --> Loader
  Env["Settings / .env<br/>config/config.py"] --> UI
  Env --> Agent
  Env --> Ingest
```

## Notes

- `app.py` is the main entrypoint for chat and ingestion.
- Agent responses are tool-driven through `search_vprocess_index`, `search_agile_index`, and `search_all_indexes`.
- Both ingestion and retrieval share the same FAISS index directories under `indexes/`.
