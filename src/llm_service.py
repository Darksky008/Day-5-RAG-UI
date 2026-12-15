"""Groq LLM integration with selectable primary model and sequential fallback."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from groq import Groq

from src.config import (
    DEFAULT_MODEL,
    MAX_CONTEXT_CHARS,
    MAX_HISTORY_MESSAGES,
    MODELS,
    AppConfig,
    load_app_config,
)

logger = logging.getLogger(__name__)

_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"
    "\U0001F300-\U0001F5FF"
    "\U0001F600-\U0001F64F"
    "\U0001F680-\U0001F6FF"
    "\U0001F700-\U0001F77F"
    "\U0001F780-\U0001F7FF"
    "\U0001F800-\U0001F8FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FA6F"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u27BF"
    "\u231A-\u231B"
    "\u23E9-\u23F3"
    "\u23F8-\u23FA"
    "\u25AA-\u25AB"
    "\u25B6\u25C0"
    "\u25FB-\u25FE"
    "\u2934-\u2935"
    "\u2B05-\u2B07"
    "\u2B1B-\u2B1C"
    "\u2B50\u2B55"
    "\u3030\u303D\u3297\u3299"
    "\uFE0F\u200D\u20E3"
    "]+",
    flags=re.UNICODE,
)


def strip_emojis(text: str) -> str:
    """Remove emojis and pictographic symbols while preserving Markdown formatting."""
    if not text:
        return ""
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        if _EMOJI_PATTERN.search(line):
            # Capture leading indentation (important for Markdown lists & code blocks)
            leading_len = len(line) - len(line.lstrip(" \t"))
            prefix = line[:leading_len]
            body = line[leading_len:]
            body = _EMOJI_PATTERN.sub("", body)
            body = re.sub(r" {2,}", " ", body)
            body = re.sub(r" +([,.;:!?])", r"\1", body).strip()
            cleaned_lines.append(f"{prefix}{body}" if body else "")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines).strip()


GENERAL_SYSTEM_PROMPT = (
    "You are a helpful, accurate, and concise AI assistant. "
    "Maintain a clear, professional tone and do not use any emojis or emoticons anywhere in your response. "
    "Format responses cleanly using Markdown (headings, bullet points, code blocks, and tables) "
    "when it improves readability."
)

RAG_SYSTEM_PROMPT_TEMPLATE = """You are a helpful, precise document-grounded AI assistant.
The user currently has the following document(s) attached to this conversation:
{document_list}

Instructions:
1. Use the retrieved document excerpts below to answer the user's question accurately.
2. Cite the source document name (and page/section when provided) in your answer so the user can verify where the information came from.
3. Do NOT invent, extrapolate, or assume document facts that are not supported by the retrieved excerpts.
4. If the retrieved excerpts do not contain the information needed to answer a document-specific question, state clearly that the uploaded document(s) do not contain that information.
5. For brief conversational greetings or meta-questions about our chat, respond naturally.
6. Maintain a clear, professional tone and do NOT use any emojis or emoticons anywhere in your response.
7. Format answers cleanly using Markdown (headings, bullet points, code blocks, or tables where helpful).

Retrieved Document Context:
{context_block}"""

RAG_NO_MATCH_CONTEXT = (
    "No document chunks scored above the relevance threshold for this query. "
    "If the user is asking about content inside the uploaded documents, clearly inform them "
    "that the uploaded documents do not appear to contain information about this query."
)


@dataclass(frozen=True)
class LLMResponse:
    """Structured result from an LLM generation call."""

    content: str
    model_used: str | None = None
    fallback_from: str | None = None
    errors: dict[str, str] = field(default_factory=dict)
    success: bool = True


class LLMService:
    """Manages Groq chat completion calls with configurable model selection and fallback."""

    def __init__(
        self,
        config: AppConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config or load_app_config()
        self._client = client
        if self._client is None and self.config.groq_api_key:
            self._client = Groq(api_key=self.config.groq_api_key)

    @property
    def models(self) -> tuple[str, ...]:
        return self.config.models

    def is_configured(self) -> bool:
        """Return True if a Groq client is ready to make requests."""
        return self._client is not None

    def build_attempt_order(self, preferred_model: str | None = None) -> list[str]:
        """Put the user-selected model first and preserve existing fallback order for the rest."""
        if preferred_model and preferred_model in self.config.models:
            return [preferred_model] + [m for m in self.config.models if m != preferred_model]
        return list(self.config.models)

    @staticmethod
    def format_rag_context(
        retrieved_items: Sequence[Any],
        max_chars: int = MAX_CONTEXT_CHARS,
    ) -> str:
        """Format retrieved chunks into bounded, source-labeled context blocks."""
        if not retrieved_items:
            return RAG_NO_MATCH_CONTEXT

        blocks: list[str] = []
        total_chars = 0
        for idx, item in enumerate(retrieved_items, start=1):
            chunk = item.chunk
            location = chunk.location_label
            header = f"[Source {idx}] File: {chunk.filename} | {location} | Relevance: {item.score:.2f}"
            block = f"{header}\n{chunk.text.strip()}"
            if total_chars + len(block) > max_chars and blocks:
                break
            blocks.append(block)
            total_chars += len(block) + 2

        return "\n\n".join(blocks) if blocks else RAG_NO_MATCH_CONTEXT

    @staticmethod
    def format_profile_context(user_profile: Any | None) -> str:
        """Build a system prompt block from UserProfile name/about/memory if populated."""
        if user_profile is None:
            return ""
        block = user_profile.to_prompt_block() if hasattr(user_profile, "to_prompt_block") else ""
        if not block:
            return ""
        return (
            "\n\nUser Profile & Context Memory "
            "(use these saved details to personalize responses and answer personal questions "
            "about the user accurately without inventing extra facts):\n"
            f"{block}"
        )

    @classmethod
    def build_messages(
        cls,
        history: Sequence[dict[str, str]],
        user_query: str,
        *,
        attached_doc_names: Sequence[str] = (),
        retrieved_items: Sequence[Any] = (),
        user_profile: Any | None = None,
        max_history: int = MAX_HISTORY_MESSAGES,
        include_system_prompt: bool = True,
    ) -> list[dict[str, str]]:
        """Assemble bounded conversation history, profile memory, and optional RAG context."""
        messages: list[dict[str, str]] = []
        profile_block = cls.format_profile_context(user_profile)

        if attached_doc_names:
            doc_list = "\n".join(f"- {name}" for name in attached_doc_names)
            context_block = cls.format_rag_context(retrieved_items)
            system_prompt = RAG_SYSTEM_PROMPT_TEMPLATE.format(
                document_list=doc_list,
                context_block=context_block,
            )
            if profile_block:
                system_prompt = f"{system_prompt}{profile_block}"
            messages.append({"role": "system", "content": system_prompt})
        elif include_system_prompt or profile_block:
            system_prompt = f"{GENERAL_SYSTEM_PROMPT}{profile_block}"
            messages.append({"role": "system", "content": system_prompt})

        # Keep the same recent-message window semantics as the original chatbot
        recent_history = [
            {"role": m["role"], "content": m["content"]}
            for m in history
            if m.get("role") in {"user", "assistant"} and m.get("content")
        ]
        if max_history > 1:
            recent_history = recent_history[-(max_history - 1) :]
        else:
            recent_history = []

        messages.extend(recent_history)
        messages.append({"role": "user", "content": user_query})
        return messages

    def generate_reply(
        self,
        messages: Sequence[dict[str, str]],
        preferred_model: str | None = DEFAULT_MODEL,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
    ) -> LLMResponse:
        """Call Groq sequentially across the selected model and fallback models."""
        if not self.is_configured():
            return LLMResponse(
                content=(
                    "Configuration error: `GROQ_API_KEY` was not found in your `.env` file or "
                    "environment. Please add a valid key to `.env` and retry."
                ),
                success=False,
                errors={"config": "Missing GROQ_API_KEY"},
            )

        attempt_order = self.build_attempt_order(preferred_model)
        errors: dict[str, str] = {}
        extra_params: dict[str, Any] = {}
        if temperature is not None:
            extra_params["temperature"] = float(temperature)
        if max_tokens is not None:
            extra_params["max_tokens"] = int(max_tokens)
        if top_p is not None:
            extra_params["top_p"] = float(top_p)

        for idx, model in enumerate(attempt_order):
            try:
                completion = self._client.chat.completions.create(
                    model=model,
                    messages=list(messages),
                    **extra_params,
                )
                raw_reply = (completion.choices[0].message.content or "").strip()
                reply = strip_emojis(raw_reply)
                if not reply:
                    raise ValueError("Model returned an empty response.")

                fallback_from = attempt_order[0] if idx > 0 else None
                return LLMResponse(
                    content=reply,
                    model_used=model,
                    fallback_from=fallback_from,
                    errors=errors,
                    success=True,
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = self._sanitize_error(str(exc))
                errors[model] = err_msg
                logger.warning("[%s] Failed: %s", model, err_msg)
                continue

        return LLMResponse(
            content=(
                "Error: Unable to connect to fallback models. "
                "Please check your network connection, model availability, or API key."
            ),
            model_used=None,
            fallback_from=attempt_order[0] if attempt_order else None,
            errors=errors,
            success=False,
        )

    def _sanitize_error(self, message: str) -> str:
        """Ensure API key material never leaks into logs or UI errors."""
        if self.config.groq_api_key:
            return message.replace(self.config.groq_api_key, "[REDACTED]")
        return message
