"""
agents/rag_agent.py - LangChain agent wired to GPT-4o-mini + RAG tools.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List, cast

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from config import settings
from tools.rag_tools import RAG_TOOLS, get_dual_rag

SYSTEM_PROMPT = """You are an intelligent RAG Assistant with access to two knowledge indexes.

1. V-Process Index: stable, validated knowledge (policies, manuals, reference docs).
2. Agile Index: fast-updating knowledge (recent reports, updates, sprint content).

- Always search the relevant index before answering factual questions.
- Use `search_all_indexes` when unsure which index applies.
- Cite the source documents in your answers.
- If no relevant information is found, say so clearly and do not hallucinate.
- Keep answers concise and well-structured.
"""


@dataclass
class AgentAction:
    tool: str
    tool_input: str


class RAGAgent:
    """Conversational RAG agent using GPT-4o-mini and dual FAISS indexes."""

    def __init__(self, api_key: str | None = None):
        resolved_api_key = (api_key or settings.OPENAI_API_KEY).strip()
        self.llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            api_key=SecretStr(resolved_api_key),
        )
        self.tools = RAG_TOOLS
        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT,
        )
        self.history: List[dict[str, str]] = []

    def chat(self, user_message: str) -> Dict[str, Any]:
        """Send a message and return answer, intermediate tool steps, and sources."""
        clean_query, target_index = self._parse_query_target(user_message)
        prefetched_docs = self._prefetch_docs(clean_query, target_index)

        messages = list(self.history)
        messages.append({"role": "user", "content": self._augment_query_with_context(clean_query, target_index, prefetched_docs)})

        result = self.agent.invoke(cast(Any, {"messages": messages}))
        result_messages = result.get("messages", [])

        answer = self._extract_answer(result_messages)
        steps = self._extract_intermediate_steps(result_messages)
        steps = self._prepend_prefetch_step(steps, target_index, len(prefetched_docs))
        sources = self._merge_sources(
            [str(doc.metadata.get("source", "")) for doc in prefetched_docs if doc.metadata.get("source")],
            self._extract_sources_from_messages(result_messages),
        )

        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": answer})
        if len(self.history) > 20:
            self.history = self.history[-20:]

        return {
            "answer": answer,
            "intermediate_steps": steps,
            "sources": sources,
        }

    def reset_memory(self) -> None:
        """Clear conversation history."""
        self.history = []

    @staticmethod
    def _parse_query_target(user_message: str) -> tuple[str, str]:
        if user_message.startswith("[Search V-Process index only]"):
            return user_message.replace("[Search V-Process index only]", "", 1).strip(), "vprocess"
        if user_message.startswith("[Search Agile index only]"):
            return user_message.replace("[Search Agile index only]", "", 1).strip(), "agile"
        return user_message.strip(), "both"

    @staticmethod
    def _merge_sources(primary: List[str], secondary: List[str]) -> List[str]:
        merged: List[str] = []
        seen: set[str] = set()
        for src in [*primary, *secondary]:
            cleaned = src.strip()
            if not cleaned:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            merged.append(cleaned)
        return merged

    @staticmethod
    def _prefetch_docs(query: str, index: str):
        if not query:
            return []
        try:
            rag = get_dual_rag()
            return rag.retrieve(query=query, index=index, k=settings.RETRIEVER_K)
        except Exception:
            return []

    @staticmethod
    def _augment_query_with_context(query: str, index: str, docs: List[Any]) -> str:
        if not docs:
            return query

        index_label = {"vprocess": "V-Process", "agile": "Agile", "both": "Both"}.get(index, "Both")
        snippets: List[str] = []
        for i, doc in enumerate(docs[:5], 1):
            src = str(doc.metadata.get("source", "unknown"))
            content = re.sub(r"\s+", " ", str(doc.page_content)).strip()
            if len(content) > 360:
                content = content[:357].rstrip() + "..."
            snippets.append(f"{i}. [source: {src}] {content}")

        context = "\n".join(snippets)
        return (
            f"{query}\n\n"
            f"Retrieved context from {index_label} index:\n"
            f"{context}\n\n"
            "Use this retrieved context first, and cite the sources you used."
        )

    @staticmethod
    def _prepend_prefetch_step(
        steps: List[tuple[AgentAction, str]],
        index: str,
        count: int,
    ) -> List[tuple[AgentAction, str]]:
        label = {"vprocess": "search_vprocess_index", "agile": "search_agile_index", "both": "search_all_indexes"}.get(
            index, "search_all_indexes"
        )
        observation = f"Prefetched {count} document(s) from target index: {index}."
        return [(AgentAction(tool=label, tool_input="prefetch"), observation), *steps]

    @staticmethod
    def _extract_answer(messages: List[BaseMessage]) -> str:
        def _content_to_text(content: Any) -> str:
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                chunks: List[str] = []
                for part in content:
                    if isinstance(part, dict):
                        text = part.get("text")
                        if isinstance(text, str) and text.strip():
                            chunks.append(text.strip())
                    elif isinstance(part, str) and part.strip():
                        chunks.append(part.strip())
                return "\n".join(chunks).strip()
            return str(content).strip()

        for message in reversed(messages):
            if isinstance(message, AIMessage):
                text = _content_to_text(message.content)
                if text:
                    return text
        return ""

    @staticmethod
    def _extract_intermediate_steps(messages: List[BaseMessage]) -> List[tuple[AgentAction, str]]:
        steps: List[tuple[AgentAction, str]] = []
        for message in messages:
            if isinstance(message, ToolMessage):
                tool_name = str(getattr(message, "name", "tool"))
                tool_input = str(getattr(message, "tool_call_id", ""))
                observation = message.content if isinstance(message.content, str) else str(message.content)
                steps.append((AgentAction(tool=tool_name, tool_input=tool_input), observation))
        return steps

    @staticmethod
    def _extract_sources_from_messages(messages: List[BaseMessage]) -> List[str]:
        sources: List[str] = []
        for message in messages:
            if not isinstance(message, ToolMessage):
                continue
            content = message.content if isinstance(message.content, str) else str(message.content)
            if "source:" not in content.lower():
                continue
            # Capture source value until the ", index:" marker, newline, or closing parenthesis.
            matches = re.findall(
                r"source:\s*(.+?)(?:,\s*index:|\n|\)|$)",
                content,
                flags=re.IGNORECASE,
            )
            for m in matches:
                cleaned = m.strip().strip("'\"")
                if cleaned:
                    sources.append(cleaned)

        # Preserve order while removing duplicates.
        deduped: List[str] = []
        seen: set[str] = set()
        for src in sources:
            key = src.lower()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(src)
        return deduped
