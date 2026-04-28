"""
app.py — Streamlit UI for the Agentic Dual-Index RAG system.

Run:
    streamlit run app.py
"""
from __future__ import annotations

import os
import re
import shutil
import time
import html as html_lib
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import streamlit as st
from cryptography.fernet import Fernet, InvalidToken
from dotenv import load_dotenv

load_dotenv()

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Agentic RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main layout */
    .main .block-container { padding: 1.5rem 2rem; }
    section[data-testid="stSidebar"] hr { margin: 0.4rem 0 !important; }

    /* Header */
    .rag-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #0f6cbd 100%);
        color: white;
        padding: 1.2rem 1.8rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .rag-header h1 { margin: 0; font-size: 1.6rem; }
    .rag-header p  { margin: 0; opacity: 0.85; font-size: 0.9rem; }

    /* Chat bubbles */
    .chat-user {
        background: #e8f4fd;
        border-left: 4px solid #0f6cbd;
        color: #102a43;
        padding: 0.8rem 1rem;
        border-radius: 0 10px 10px 0;
        margin: 0.5rem 0;
    }
    .chat-assistant {
        background: #f0faf0;
        border-left: 4px solid #28a745;
        color: #1b4332;
        padding: 0.8rem 1rem;
        border-radius: 0 10px 10px 0;
        margin: 0.5rem 0;
    }
    .chat-user b, .chat-assistant b { color: inherit; }
    .chat-user a, .chat-assistant a { color: #0b5ed7; }

    /* Index status badges */
    .badge-green { color: #28a745; font-weight: bold; }
    .badge-red   { color: #dc3545; font-weight: bold; }

    /* Sources panel */
    .sources-panel {
        background: #eef6ff;
        border: 1px solid #b6d4fe;
        border-left: 4px solid #0b5ed7;
        border-radius: 8px;
        padding: 0.55rem 0.75rem;
        margin-top: 0.45rem;
        color: #102a43 !important;
    }
    .sources-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.35rem;
        font-size: 0.85rem;
        font-weight: 700;
    }
    .sources-count {
        background: #0b5ed7;
        color: #ffffff;
        border-radius: 999px;
        padding: 0 8px;
        font-size: 0.72rem;
        line-height: 1.4;
    }
    .sources-list {
        margin: 0;
        padding-left: 1.1rem;
        color: #102a43 !important;
        font-size: 0.82rem;
    }
    .sources-list li { margin: 0.1rem 0; }
    .sources-empty {
        margin: 0;
        color: #4b5563 !important;
        font-size: 0.8rem;
    }
    .retrieval-badge {
        display: inline-block;
        margin-top: 0.35rem;
        background: #e8f7ec;
        border: 1px solid #9ed8aa;
        color: #1f5130;
        border-radius: 999px;
        padding: 0.16rem 0.62rem;
        font-size: 0.76rem;
        font-weight: 600;
    }

    /* Steps expander */
    .step-box {
        background: #fffbf0;
        border: 1px solid #ffc107;
        border-radius: 8px;
        padding: 0.6rem 0.9rem;
        margin: 4px 0;
        font-size: 0.85rem;
        color: #1f2937 !important;
    }
    .step-box b { color: #111827 !important; }

    /* Responsive process flow */
    .process-flow-wrap {
        display: flex;
        align-items: stretch;
        justify-content: flex-start;
        gap: 0.4rem;
        flex-wrap: wrap;
        padding: 0.35rem 0.1rem;
    }
    .process-flow-node {
        background: #eaf4ff;
        border: 1px solid #9ec5fe;
        border-left: 4px solid #0b5ed7;
        border-radius: 8px;
        color: #102a43;
        padding: 0.45rem 0.55rem;
        min-width: 220px;
        max-width: 320px;
        font-size: 0.8rem;
        line-height: 1.3;
        box-shadow: 0 1px 2px rgba(11, 94, 215, 0.12);
    }
    .process-flow-title {
        font-weight: 700;
        color: #0b3d91;
        margin-bottom: 0.25rem;
    }
    .process-flow-children {
        margin: 0;
        padding-left: 1rem;
        color: #1f2937;
        font-size: 0.76rem;
    }
    .process-flow-children li {
        margin: 0.08rem 0;
    }
    .process-flow-arrow {
        display: flex;
        align-items: center;
        justify-content: center;
        color: #0b5ed7;
        font-weight: 700;
        font-size: 1.05rem;
        min-width: 28px;
        padding: 0 0.15rem;
    }
    .process-flow-arrow::before {
        content: "➜";
    }
    @media (max-width: 768px) {
        .process-flow-wrap {
            flex-direction: column;
            gap: 0.3rem;
            overflow-x: hidden;
        }
        .process-flow-node {
            max-width: 100%;
            min-width: 0;
        }
        .process-flow-arrow {
            justify-content: center;
            transform: none;
            padding: 0.1rem 0;
        }
        .process-flow-arrow::before { content: "↓"; }
        .process-flow-arrow {
            font-size: 1.1rem;
            color: #0b5ed7;
        }
    }
</style>
""", unsafe_allow_html=True)


# ── Session state initialisation ──────────────────────────────────────────────

def _init_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []          # [{role, content, sources, steps}]
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "ingestion_log" not in st.session_state:
        st.session_state.ingestion_log = []
    if "upload_widget_key" not in st.session_state:
        st.session_state.upload_widget_key = 0
    if "encrypted_api_key" not in st.session_state:
        st.session_state.encrypted_api_key = None
    if "api_key_cipher_key" not in st.session_state:
        st.session_state.api_key_cipher_key = Fernet.generate_key().decode("utf-8")


def _encrypt_api_key(api_key: str) -> str:
    cipher = Fernet(st.session_state.api_key_cipher_key.encode("utf-8"))
    return cipher.encrypt(api_key.encode("utf-8")).decode("utf-8")


def _decrypt_api_key(token: Optional[str]) -> Optional[str]:
    if not token:
        return None
    try:
        cipher = Fernet(st.session_state.api_key_cipher_key.encode("utf-8"))
        return cipher.decrypt(token.encode("utf-8")).decode("utf-8")
    except (InvalidToken, ValueError, TypeError):
        return None


def _get_active_api_key() -> str:
    session_key = _decrypt_api_key(st.session_state.get("encrypted_api_key"))
    if session_key:
        return session_key
    return os.getenv("OPENAI_API_KEY", "")


def _query_requests_graphic(query: str) -> bool:
    q = query.lower()
    triggers = [
        "graphical representation",
        "flow chart",
        "flowchart",
        "process flow",
        "workflow",
        "diagram",
        "visualize",
        "visualise",
        "process",
        "steps",
        "step by step",
        "lifecycle",
    ]
    return any(t in q for t in triggers)


def _extract_process_steps(answer: str, max_steps: int = 6, max_len: int = 120) -> list[str]:
    lines = [ln.strip() for ln in answer.splitlines() if ln.strip()]
    step_candidates: list[str] = []

    for ln in lines:
        clean = re.sub(r"^[\-\*\u2022]\s+", "", ln)
        clean = re.sub(r"^\d+[\.\)]\s+", "", clean)
        clean = re.sub(r"\*\*(.*?)\*\*", r"\1", clean).strip()
        if (clean and clean != ln) or re.match(r"^[\-\*\u2022]\s+|^\d+[\.\)]\s+", ln):
            step_candidates.append(clean)

    if len(step_candidates) < 2:
        chunks = re.split(r"(?<=[\.\!\?])\s+", answer.strip())
        step_candidates = [c.strip() for c in chunks if len(c.strip()) > 12]

    steps: list[str] = []
    seen: set[str] = set()
    for s in step_candidates:
        text = re.sub(r"\s+", " ", s).strip(" -:.")
        if not text:
            continue
        if len(text) > max_len:
            text = text[: max_len - 3].rstrip() + "..."
        if text.lower() in seen:
            continue
        seen.add(text.lower())
        steps.append(text)
        if len(steps) >= max_steps:
            break
    return steps


def _build_process_graph_from_answer(answer: str) -> Optional[str]:
    steps = _extract_process_steps(answer, max_steps=6, max_len=120)

    if len(steps) < 2:
        return None

    def esc(label: str) -> str:
        return label.replace('"', '\\"')

    def wrap_words(text: str, width: int = 28) -> str:
        words = text.split()
        if not words:
            return text
        lines: list[str] = []
        current = words[0]
        for word in words[1:]:
            if len(current) + 1 + len(word) <= width:
                current += f" {word}"
            else:
                lines.append(current)
                current = word
        lines.append(current)
        return "\\n".join(lines)

    dot_lines = [
        "digraph ProcessFlow {",
        "rankdir=LR;",
        "nodesep=0.5;",
        "ranksep=0.7;",
        'graph [bgcolor="transparent", pad=0.2];',
        'edge [color="#4F87D9", penwidth=1.8, arrowsize=0.8];',
        'node [shape=box, style="rounded,filled", fillcolor="#EAF4FF", color="#0B5ED7", penwidth=1.6, fontname="Helvetica", fontsize=12, margin="0.18,0.14"];',
        'start [label="Start", shape=oval, fillcolor="#D6F5E8", color="#1F9D67"];',
        'end [label="End", shape=oval, fillcolor="#FDE2E2", color="#D64545"];',
    ]
    for i, step in enumerate(steps):
        wrapped = wrap_words(step, width=30)
        dot_lines.append(f'n{i} [label="{i+1}. {esc(wrapped)}"];')
    dot_lines.append("start -> n0;")
    for i in range(len(steps) - 1):
        dot_lines.append(f"n{i} -> n{i+1};")
    dot_lines.append(f"n{len(steps)-1} -> end;")
    dot_lines.append("}")
    return "\n".join(dot_lines)


def _build_process_mermaid_from_answer(answer: str) -> Optional[str]:
    """Fallback diagram format for environments where Graphviz rendering is unavailable."""
    steps = _extract_process_steps(answer, max_steps=6, max_len=60)
    if len(steps) < 2:
        return None
    parts = ["flowchart LR", "    s((Start))", "    e((End))"]
    for i, step in enumerate(steps):
        text = step.replace('"', "'")
        parts.append(f'    n{i}["{i+1}. {text}"]')
    parts.append("    s --> n0")
    for i in range(len(steps) - 1):
        parts.append(f"    n{i} --> n{i+1}")
    parts.append(f"    n{len(steps)-1} --> e")
    return "\n".join(parts)


def _render_responsive_process_flow(steps: list[str]) -> str:
    if not steps:
        return ""

    def split_step(step_text: str) -> tuple[str, list[str]]:
        # Try to infer parent and child nodes from "Title: details".
        if ":" in step_text:
            parent, detail = step_text.split(":", 1)
            parent = parent.strip(" -:.")
            raw_children = re.split(r";|,| and ", detail)
            children = [c.strip(" -:.") for c in raw_children if c.strip(" -:.")]
            return parent or step_text, children[:3]
        return step_text, []

    parts = ["<div class='process-flow-wrap'>"]
    for i, step in enumerate(steps):
        parent, children = split_step(step)
        safe_parent = html_lib.escape(f"{i+1}. {parent}")
        node = [f"<div class='process-flow-node'><div class='process-flow-title'>{safe_parent}</div>"]
        if children:
            node.append("<ul class='process-flow-children'>")
            for child in children:
                node.append(f"<li>{html_lib.escape(child)}</li>")
            node.append("</ul>")
        node.append("</div>")
        parts.append("".join(node))
        if i < len(steps) - 1:
            parts.append("<div class='process-flow-arrow'></div>")
    parts.append("</div>")
    return "".join(parts)


def _extract_sources_from_steps(step_items: list) -> list[str]:
    sources: list[str] = []
    for item in step_items:
        if not isinstance(item, tuple) or len(item) != 2:
            continue
        observation = str(item[1])
        matches = re.findall(
            r"source:\s*(.+?)(?:,\s*index:|\n|\)|$)",
            observation,
            flags=re.IGNORECASE,
        )
        for m in matches:
            cleaned = m.strip().strip("'\"")
            if cleaned:
                sources.append(cleaned)

    deduped: list[str] = []
    seen: set[str] = set()
    for src in sources:
        key = src.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(src)
    return deduped


def _dedupe_text(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        clean = item.strip()
        if not clean:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(clean)
    return out


def _prefetch_rag_context(query: str, mode: str) -> tuple[str, list[str], tuple, str, int]:
    from config import settings
    from tools.rag_tools import get_dual_rag

    target = mode if mode in ("vprocess", "agile") else "both"
    tool_name = {"vprocess": "search_vprocess_index", "agile": "search_agile_index", "both": "search_all_indexes"}[target]

    try:
        docs = get_dual_rag().retrieve(query=query, index=target, k=settings.RETRIEVER_K)
    except Exception as exc:
        observation = f"Prefetch failed for target index '{target}': {exc}"
        step = (SimpleNamespace(tool=tool_name, tool_input=query), observation)
        return query, [], step, target, 0

    sources = _dedupe_text([str(doc.metadata.get("source", "")).strip() for doc in docs if doc.metadata.get("source")])
    observation = f"Prefetched {len(docs)} document(s) from target index: {target}."
    step = (SimpleNamespace(tool=tool_name, tool_input=query), observation)

    if not docs:
        return query, sources, step, target, 0

    snippets: list[str] = []
    for i, doc in enumerate(docs[:5], 1):
        src = str(doc.metadata.get("source", "unknown"))
        content = re.sub(r"\s+", " ", str(doc.page_content)).strip()
        if len(content) > 360:
            content = content[:357].rstrip() + "..."
        snippets.append(f"{i}. [source: {src}] {content}")

    context_blob = "\n".join(snippets)
    enriched_query = (
        f"{query}\n\n"
        f"Retrieved context from {target} index:\n"
        f"{context_blob}\n\n"
        "Answer from this retrieved context and cite sources."
    )
    return enriched_query, sources, step, target, len(docs)


_init_session()


# ── Agent loader (cached) ──────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading RAG Agent …")
def load_agent(api_key: str):
    from agents.rag_agent import RAGAgent
    return RAGAgent(api_key=api_key)


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.divider()

    # ── Index status ──────────────────────────────────────────────────────
    st.markdown("### 📊 Index Status")

    def _index_badge(path: str, label: str):
        exists = Path(path).exists() and any(Path(path).iterdir()) if Path(path).exists() else False
        if exists:
            st.markdown(f"**{label}:** <span class='badge-green'>✅ Ready</span>", unsafe_allow_html=True)
        else:
            st.markdown(f"**{label}:** <span class='badge-red'>⚪ Empty</span>", unsafe_allow_html=True)

    _index_badge("indexes/vprocess", "V-Process Index")
    _index_badge("indexes/agile",    "Agile Index")
    #st.caption("Reset removes all vectors from the selected index.")

    def _reset_indexes(target: str) -> None:
        index_paths = {
            "vprocess": Path("indexes/vprocess"),
            "agile": Path("indexes/agile"),
        }
        targets = list(index_paths.keys()) if target == "both" else [target]

        for name in targets:
            path = index_paths[name]
            path.mkdir(parents=True, exist_ok=True)
            for child in path.iterdir():
                if child.is_file() or child.is_symlink():
                    child.unlink()
                else:
                    shutil.rmtree(child)

        from tools.rag_tools import reset_dual_rag

        reset_dual_rag()
        load_agent.clear()
        st.session_state.agent = None
        st.session_state.messages = []

    reset_target = st.selectbox(
        "Target Index",
        options=["", "vprocess", "agile", "both"],
        format_func=lambda x: {
            "": "Select target",
            "vprocess": "V-Process only",
            "agile": "Agile only",
            "both": "Both indexes",
        }[x],
    )

    confirm_reset = st.checkbox(
        "I confirm reset of selected index",
        value=False,
        disabled=not reset_target,
    )

    if st.button(
        "Reset Selected",
        use_container_width=True,
        disabled=(not reset_target or not confirm_reset),
    ):
        try:
            _reset_indexes(reset_target)
            done_label = {
                "vprocess": "V-Process index",
                "agile": "Agile index",
                "both": "Both indexes",
            }[reset_target]
            st.success(f"{done_label} reset complete.")
            st.rerun()
        except Exception as exc:
            st.error(f"Failed to reset selected index target: {exc}")

    st.divider()

    # ── Document ingestion ────────────────────────────────────────────────
    st.markdown("### 📥 Ingest Documents")

    index_choice = st.selectbox(
        "Target Index",
        options=["", "vprocess", "agile"],
        format_func=lambda x: {
            "": "Select target",
            "vprocess": "V-Process (Stable)",
            "agile": "Agile (Fast-update)",
        }[x],
    )
    convert_md = st.checkbox("Convert to Markdown first", value=False)
    use_md_splitter = st.checkbox("Use Markdown-aware splitter", value=False)

    uploaded_files = st.file_uploader(
        "Upload documents",
        accept_multiple_files=True,
        type=["pdf", "txt", "md", "docx", "html"],
        help="Supports PDF, TXT, MD, DOCX, HTML",
        key=f"upload_docs_{st.session_state.upload_widget_key}",
    )

    confirm_ingest = st.checkbox(
        "I confirm ingestion to selected index",
        value=False,
        disabled=not index_choice,
    )

    if st.button(
        "🚀 Run Ingestion",
        use_container_width=True,
        disabled=(not index_choice or not uploaded_files or not confirm_ingest),
    ):
        from ingestion.pipeline import IngestionPipeline, IndexType
        from ingestion.embedder import set_runtime_openai_api_key

        active_api_key = _get_active_api_key()
        if not active_api_key:
            st.error("⚠️ Please enter your OpenAI API key in the sidebar.")
            st.stop()
        set_runtime_openai_api_key(active_api_key)

        pipeline = IngestionPipeline(
            index_type=IndexType.VPROCESS if index_choice == "vprocess" else IndexType.AGILE
        )

        with st.spinner(f"Ingesting {len(uploaded_files)} file(s)…"):
            import tempfile, shutil
            with tempfile.TemporaryDirectory() as tmp:
                for uf in uploaded_files:
                    dest = Path(tmp) / uf.name
                    dest.write_bytes(uf.read())
                count = pipeline.run_from_local(tmp, convert_to_md=convert_md, use_markdown_splitter=use_md_splitter)
            log = f"✅ {count} chunks ingested into [{index_choice}] index"
            st.session_state.ingestion_log.append(log)
            # Rotate uploader widget key to clear selected files after successful ingestion.
            st.session_state.upload_widget_key += 1
            st.success(log)
            st.rerun()

    if st.session_state.ingestion_log:
        with st.expander("📋 Ingestion Log", expanded=False):
            for entry in st.session_state.ingestion_log[-10:]:
                st.text(entry)

    st.divider()

    # ── Conversation controls ─────────────────────────────────────────────
    st.markdown("### 💬 Conversation")

    search_mode = st.radio(
        "Default search mode",
        options=["both", "vprocess", "agile"],
        format_func=lambda x: {"both": "🔍 Both Indexes", "vprocess": "📘 V-Process only", "agile": "⚡ Agile only"}[x],
        horizontal=False,
    )
    st.session_state["search_mode"] = search_mode

    show_steps = st.toggle("Show agent reasoning steps", value=False)
    show_sources = st.toggle("Show retrieved sources", value=False)

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        if st.session_state.agent:
            st.session_state.agent.reset_memory()
        st.rerun()

    st.divider()
    #st.markdown("### Optional Activity")
    with st.expander("Change API Key", expanded=False):
        with st.form("api_key_form", clear_on_submit=True):
            api_key_input = st.text_input(
                "OpenAI API Key",
                value="",
                type="password",
                placeholder="Enter new key only when rotating",
                help="For security, existing keys are never displayed here.",
            )
            save_api_key = st.form_submit_button("Save API Key", use_container_width=True)

        if save_api_key:
            if api_key_input.strip():
                st.session_state.encrypted_api_key = _encrypt_api_key(api_key_input.strip())
                load_agent.clear()
                st.session_state.agent = None
                st.success("API key updated for this session (encrypted in session state).")
            else:
                st.warning("Please enter a non-empty API key.")

        if _get_active_api_key():
            st.caption("API key is configured.")
        else:
            st.caption("API key is not configured.")


# ── Main area ──────────────────────────────────────────────────────────────────

st.markdown("""
<div class='rag-header'>
  <div style='font-size:2.2rem'>🤖</div>
  <div>
    <h1>Agentic RAG Assistant</h1>
    <p>GPT-4o-mini · Dual FAISS Index (V-Process + Agile) · LangChain ReAct Agent</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Chat history ──────────────────────────────────────────────────────────────

chat_container = st.container()

with chat_container:
    if not st.session_state.messages:
        st.info(
            "👋 **Welcome!** Upload documents via the sidebar and start asking questions. "
            "The agent will automatically search the right knowledge index."
        )

    for idx, msg in enumerate(st.session_state.messages):
        if msg["role"] == "user":
            st.markdown(
                f"<div class='chat-user'>🧑 <b>You:</b> {msg['content']}</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"<div class='chat-assistant'>🤖 <b>Assistant:</b><br>{msg['content']}</div>",
                unsafe_allow_html=True,
            )
            if msg.get("retrieval_target"):
                target_label = {
                    "vprocess": "V-Process",
                    "agile": "Agile",
                    "both": "Both Indexes",
                }.get(str(msg.get("retrieval_target")), "Indexes")
                count_label = int(msg.get("retrieval_count", 0))
                st.markdown(
                    f"<span class='retrieval-badge'>Retrieved from: {target_label} ({count_label} docs)</span>",
                    unsafe_allow_html=True,
                )

            # Sources
            if show_sources:
                effective_sources = msg.get("sources") or _extract_sources_from_steps(msg.get("steps", []))
                if effective_sources:
                    source_names = sorted({Path(s).name for s in effective_sources})
                    source_items = "".join(f"<li>{name}</li>" for name in source_names)
                    st.markdown(
                        f"<div class='sources-panel'>"
                        f"<div class='sources-header'>"
                        f"<span>📚 Retrieved Sources</span>"
                        f"<span class='sources-count'>{len(source_names)}</span>"
                        f"</div>"
                        f"<ul class='sources-list'>{source_items}</ul>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        "<div class='sources-panel'>"
                        "<div class='sources-header'>"
                        "<span>📚 Retrieved Sources</span>"
                        "<span class='sources-count'>0</span>"
                        "</div>"
                        "<p class='sources-empty'>No sources were captured for this response.</p>"
                        "</div>",
                        unsafe_allow_html=True,
                    )

            # Reasoning steps
            if show_steps:
                with st.expander("🔍 Agent Reasoning Steps"):
                    if msg.get("steps"):
                        for step in msg["steps"]:
                            action, observation = step
                            st.markdown(
                                f"<div class='step-box'>"
                                f"<b>🔧 Tool:</b> {action.tool}<br>"
                                f"<b>📥 Input:</b> {action.tool_input}<br>"
                                f"<b>📤 Observation:</b> {str(observation)[:400]}…"
                                f"</div>",
                                unsafe_allow_html=True,
                            )
                    else:
                        st.caption("No reasoning steps captured for this response.")

            if msg.get("process_graph_dot") or msg.get("process_graph_mermaid"):
                with st.expander("📈 Process Flow (click to view)", expanded=False):
                    if msg.get("process_steps"):
                        st.markdown(
                            _render_responsive_process_flow(msg["process_steps"]),
                            unsafe_allow_html=True,
                        )
                    elif msg.get("process_graph_mermaid"):
                        st.code(msg["process_graph_mermaid"], language="mermaid")


# ── Input area ────────────────────────────────────────────────────────────────

st.divider()

col_input, col_send = st.columns([8, 1])

with col_input:
    user_input = st.chat_input("Ask question about your documents")

if user_input:
    active_api_key = _get_active_api_key()

    # Validate API key
    if not active_api_key:
        st.error("⚠️ Please enter your OpenAI API key in the sidebar.")
        st.stop()

    # Append user message
    st.session_state.messages.append({"role": "user", "content": user_input})

    from ingestion.embedder import set_runtime_openai_api_key
    set_runtime_openai_api_key(active_api_key)

    # Load agent (cached)
    agent = load_agent(active_api_key)
    st.session_state.agent = agent

    # Search mode selection
    mode = st.session_state.get("search_mode", "both")

    # Deterministic prefetch from selected index before the agent reply.
    query, prefetch_sources, prefetch_step, prefetch_target, prefetch_count = _prefetch_rag_context(user_input, mode)

    with st.spinner("🤔 Agent is thinking…"):
        try:
            result = agent.chat(query)
            answer = result["answer"].strip()
            sources = _dedupe_text([*prefetch_sources, *result["sources"]])
            steps = [prefetch_step, *result["intermediate_steps"]]
        except Exception as exc:
            answer = f"❌ Error: {exc}"
            sources = prefetch_sources
            steps = [prefetch_step]

    if not answer:
        answer = "I could not generate a response for that query. Please try rephrasing your question."

    process_graph_dot = None
    process_graph_mermaid = None
    process_steps: list[str] = []
    if _query_requests_graphic(user_input):
        process_steps = _extract_process_steps(answer, max_steps=6, max_len=120)
        process_graph_dot = _build_process_graph_from_answer(answer)
        if process_graph_dot is None:
            process_graph_mermaid = _build_process_mermaid_from_answer(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "steps": steps,
        "retrieval_target": prefetch_target,
        "retrieval_count": prefetch_count,
        "process_steps": process_steps,
        "process_graph_dot": process_graph_dot,
        "process_graph_mermaid": process_graph_mermaid,
    })
    st.rerun()
