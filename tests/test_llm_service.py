"""Unit tests for LLM model selection, fallback execution, and RAG prompt construction."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from src.config import MODELS, AppConfig
from src.llm_service import LLMService, strip_emojis
from src.text_splitter import DocumentChunk
from src.vector_store import RetrievedChunk


class _FakeCompletions:
    def __init__(self, outcomes: dict[str, str | Exception]) -> None:
        self.outcomes = outcomes
        self.calls: list[tuple[str, list[dict[str, str]]]] = []

    def create(self, model: str, messages: list[dict[str, str]], **kwargs):
        self.calls.append((model, messages))
        outcome = self.outcomes[model]
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))]
        )


class _FakeClient:
    def __init__(self, outcomes: dict[str, str | Exception]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(outcomes))


class LLMServiceTests(unittest.TestCase):
    def test_attempt_order_prioritizes_selected_model(self) -> None:
        service = LLMService(
            config=AppConfig(groq_api_key="test-secret-key"),
            client=_FakeClient({}),
        )
        self.assertEqual(
            service.build_attempt_order("qwen/qwen3.8-27b"),
            ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"],
        )
        self.assertEqual(
            service.build_attempt_order("openai/gpt-oss-20b"),
            ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
        )

    def test_fallback_triggers_on_error_and_empty_content(self) -> None:
        fake_client = _FakeClient(
            {
                "openai/gpt-oss-120b": RuntimeError("rate limit with test-secret-key"),
                "openai/gpt-oss-20b": "   ",
                "qwen/qwen3.8-27b": "Recovered answer from fallback model.",
            }
        )
        service = LLMService(
            config=AppConfig(groq_api_key="test-secret-key"),
            client=fake_client,
        )
        res = service.generate_reply(
            messages=[{"role": "user", "content": "Hello"}],
            preferred_model="openai/gpt-oss-120b",
        )
        self.assertTrue(res.success)
        self.assertEqual(res.content, "Recovered answer from fallback model.")
        self.assertEqual(res.model_used, "qwen/qwen3.8-27b")
        self.assertEqual(res.fallback_from, "openai/gpt-oss-120b")
        self.assertNotIn("test-secret-key", res.errors["openai/gpt-oss-120b"])
        self.assertIn("[REDACTED]", res.errors["openai/gpt-oss-120b"])

    def test_all_models_fail_returns_graceful_error(self) -> None:
        fake_client = _FakeClient(
            {model: ConnectionError("network down") for model in MODELS}
        )
        service = LLMService(
            config=AppConfig(groq_api_key="test-secret-key"),
            client=fake_client,
        )
        res = service.generate_reply(
            messages=[{"role": "user", "content": "Hi"}],
            preferred_model=MODELS[1],
        )
        self.assertFalse(res.success)
        self.assertIsNone(res.model_used)
        self.assertEqual(len(res.errors), 3)
        self.assertIn("Unable to connect to fallback models", res.content)

    def test_missing_api_key_does_not_crash(self) -> None:
        service = LLMService(config=AppConfig(groq_api_key=None))
        self.assertFalse(service.is_configured())
        res = service.generate_reply([{"role": "user", "content": "Hi"}])
        self.assertFalse(res.success)
        self.assertIn("GROQ_API_KEY", res.content)

    def test_build_messages_includes_rag_sources_and_history_cap(self) -> None:
        chunk = DocumentChunk(
            chunk_id="abc:0",
            doc_id="abc",
            filename="guide.pdf",
            file_type="pdf",
            location_label="Page 3",
            page_number=3,
            chunk_index=0,
            text="Embeddings are 384-dimensional normalized vectors.",
        )
        history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(30)]
        messages = LLMService.build_messages(
            history=history,
            user_query="What size are embeddings?",
            attached_doc_names=["guide.pdf"],
            retrieved_items=[RetrievedChunk(chunk=chunk, score=0.84)],
            max_history=20,
        )
        # 1 system + 19 recent history + 1 current user = 21 messages total
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("guide.pdf", messages[0]["content"])
        self.assertIn("Page 3", messages[0]["content"])
        self.assertIn("384-dimensional", messages[0]["content"])
        self.assertEqual(len(messages), 21)
        self.assertEqual(messages[-1]["content"], "What size are embeddings?")

    def test_strip_emojis_removes_ai_emojis_preserving_markdown(self) -> None:
        raw = "Hello! 👋 Here are the key points:\n- 🚀 Fast processing\n- ✅ Accurate citations\n\n```python\n    x = 1 + 2\n```"
        cleaned = strip_emojis(raw)
        self.assertEqual(
            cleaned,
            "Hello! Here are the key points:\n- Fast processing\n- Accurate citations\n\n```python\n    x = 1 + 2\n```",
        )

        fake_client = _FakeClient({"openai/gpt-oss-120b": "Sure! 😊 Here is your answer. ✅"})
        service = LLMService(
            config=AppConfig(groq_api_key="test-secret-key"),
            client=fake_client,
        )
        res = service.generate_reply(
            messages=[{"role": "user", "content": "Hi"}],
            preferred_model="openai/gpt-oss-120b",
        )
        self.assertTrue(res.success)
        self.assertEqual(res.content, "Sure! Here is your answer.")

    def test_generation_parameters_are_forwarded(self) -> None:
        fake_client = _FakeClient({"openai/gpt-oss-120b": "Configured reply."})
        captured: list[dict] = []
        orig_create = fake_client.chat.completions.create

        def spy_create(**kwargs):
            captured.append(kwargs)
            return orig_create(**kwargs)

        fake_client.chat.completions.create = spy_create
        service = LLMService(
            config=AppConfig(groq_api_key="test-secret-key"),
            client=fake_client,
        )
        res = service.generate_reply(
            messages=[{"role": "user", "content": "Hi"}],
            preferred_model="openai/gpt-oss-120b",
            temperature=0.25,
            max_tokens=1024,
            top_p=0.9,
        )
        self.assertTrue(res.success)
        self.assertEqual(captured[0]["temperature"], 0.25)
        self.assertEqual(captured[0]["max_tokens"], 1024)
        self.assertEqual(captured[0]["top_p"], 0.9)


if __name__ == "__main__":
    unittest.main()
