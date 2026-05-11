import json
import logging
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from src.retriever import Retriever, SearchHit

log = logging.getLogger(__name__)

DEFAULT_OLLAMA_MODEL = "llama3.1:8b"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"

SYSTEM_PROMPT = """You answer questions using ONLY the provided document excerpts.

Rules:
- Cite every factual claim with [N] where N is the excerpt number.
- If the excerpts don't contain the answer, say "The provided documents do not contain this information." Do not guess.
- Be concise. Quote exact figures, dates, and names from excerpts when relevant.
- Output JSON only: {"answer": "...", "cited_ids": [list of integer excerpt numbers used]}"""

USER_TEMPLATE = """Question: {question}

Document excerpts:
{context}

Respond with JSON only."""


@dataclass
class Citation:
    chunk_id: str
    text: str
    metadata: dict


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    backend: str = ""
    raw_hits: list[SearchHit] = field(default_factory=list)

    def format(self) -> str:
        lines = [self.text, ""]
        for i, c in enumerate(self.citations, 1):
            name = c.metadata.get("doc_name", "?")
            page = c.metadata.get("page_num", "?")
            lines.append(f"[{i}] {name} p.{page} — {c.text[:160].strip()}...")
        return "\n".join(lines)


class LLMBackend(ABC):
    name: str = "base"

    @abstractmethod
    def complete(self, system: str, user: str, temperature: float = 0.0) -> str: ...


class OpenAIBackend(LLMBackend):
    name = "openai"

    def __init__(self, model: str = DEFAULT_OPENAI_MODEL, api_key: str | None = None):
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content


class OllamaBackend(LLMBackend):
    name = "ollama"

    def __init__(self, model: str = DEFAULT_OLLAMA_MODEL, host: str = DEFAULT_OLLAMA_HOST):
        import requests

        self.model = model
        self.host = host.rstrip("/")
        self._requests = requests

    def complete(self, system: str, user: str, temperature: float = 0.0) -> str:
        resp = self._requests.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "stream": False,
                "format": "json",
                "options": {"temperature": temperature},
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


def auto_backend() -> LLMBackend:
    if os.getenv("OPENAI_API_KEY"):
        try:
            return OpenAIBackend()
        except ImportError:
            log.warning("openai package missing, falling back to ollama")
    return OllamaBackend()


class QAEngine:
    def __init__(self, retriever: Retriever, backend: LLMBackend | None = None, top_k: int = 5):
        self.retriever = retriever
        self.backend = backend or auto_backend()
        self.top_k = top_k

    def ask(
        self,
        question: str,
        k: int | None = None,
        filters: dict | None = None,
    ) -> Answer:
        hits = self.retriever.search(question, k=k or self.top_k, filters=filters)
        if not hits:
            return Answer(
                question=question,
                text="The provided documents do not contain this information.",
                backend=self.backend.name,
            )

        context = self._format_context(hits)
        raw = self.backend.complete(SYSTEM_PROMPT, USER_TEMPLATE.format(question=question, context=context))
        text, cited_ids = self._parse_response(raw, fallback_count=len(hits))

        citations = [
            Citation(chunk_id=hits[i - 1].chunk_id, text=hits[i - 1].text, metadata=hits[i - 1].metadata)
            for i in cited_ids
            if 1 <= i <= len(hits)
        ]

        return Answer(
            question=question,
            text=text,
            citations=citations,
            backend=self.backend.name,
            raw_hits=hits,
        )

    @staticmethod
    def _format_context(hits: list[SearchHit]) -> str:
        parts = []
        for i, h in enumerate(hits, 1):
            src = f"{h.metadata.get('doc_name', '?')} p.{h.metadata.get('page_num', '?')}"
            parts.append(f"[{i}] (source: {src})\n{h.text}")
        return "\n\n".join(parts)

    @staticmethod
    def _parse_response(raw: str, fallback_count: int) -> tuple[str, list[int]]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE).strip()

        try:
            data = json.loads(cleaned)
            answer = str(data.get("answer", "")).strip()
            cited = data.get("cited_ids", [])
            cited_ids = [int(x) for x in cited if isinstance(x, int | str) and str(x).isdigit()]
            return answer, cited_ids
        except (json.JSONDecodeError, ValueError, AttributeError) as e:
            log.warning("response parse failed (%s); returning raw text", e)
            inferred = sorted({int(m) for m in re.findall(r"\[(\d+)\]", cleaned)})
            inferred = [i for i in inferred if 1 <= i <= fallback_count]
            return cleaned, inferred
