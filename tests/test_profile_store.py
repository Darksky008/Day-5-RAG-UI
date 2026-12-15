"""Tests for UserProfile persistence and prompt context memory injection."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.llm_service import LLMService
from src.profile_store import UserProfile, load_user_profile, save_user_profile
from src.text_splitter import DocumentChunk
from src.vector_store import RetrievedChunk


class ProfileStoreTests(unittest.TestCase):
    def test_profile_initials_and_disk_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            profile_file = Path(tmpdir) / "profile.json"
            self.assertFalse(load_user_profile(profile_file).is_populated)

            profile = UserProfile(
                name="Karthik Raja",
                about="Python engineer building RAG apps",
                memory="Prefers concise explanations and VS Code.",
            )
            save_user_profile(profile, profile_file)

            loaded = load_user_profile(profile_file)
            self.assertEqual(loaded.name, "Karthik Raja")
            self.assertEqual(loaded.about, "Python engineer building RAG apps")
            self.assertEqual(loaded.memory, "Prefers concise explanations and VS Code.")
            self.assertEqual(loaded.initials(), "KR")
            self.assertTrue(loaded.is_populated)

    def test_build_messages_injects_profile_in_normal_and_rag_modes(self) -> None:
        profile = UserProfile(
            name="Asha",
            about="Data scientist",
            memory="Works with PyTorch and prefers short code examples.",
        )

        normal_msgs = LLMService.build_messages(
            history=[],
            user_query="What is my name?",
            user_profile=profile,
        )
        self.assertEqual(normal_msgs[0]["role"], "system")
        self.assertIn("Name: Asha", normal_msgs[0]["content"])
        self.assertIn("About: Data scientist", normal_msgs[0]["content"])
        self.assertIn("Memory: Works with PyTorch", normal_msgs[0]["content"])

        chunk = DocumentChunk(
            chunk_id="d1:0",
            doc_id="d1",
            filename="notes.pdf",
            file_type="pdf",
            location_label="Page 1",
            page_number=1,
            chunk_index=0,
            text="FastAPI handles HTTP endpoints.",
        )
        rag_msgs = LLMService.build_messages(
            history=[],
            user_query="How does this relate to my background?",
            attached_doc_names=["notes.pdf"],
            retrieved_items=[RetrievedChunk(chunk=chunk, score=0.8)],
            user_profile=profile,
        )
        self.assertIn("notes.pdf", rag_msgs[0]["content"])
        self.assertIn("Name: Asha", rag_msgs[0]["content"])
        self.assertIn("Memory: Works with PyTorch", rag_msgs[0]["content"])


if __name__ == "__main__":
    unittest.main()
