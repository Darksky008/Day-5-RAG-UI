"""UI state and Streamlit rendering tests for alignment, rename, developer mode, and profile memory."""

from __future__ import annotations

from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.config import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, MODELS
from src.profile_store import load_user_profile, save_user_profile
from src.ui.styles import CUSTOM_CSS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = str(PROJECT_ROOT / "app.py")
_FORBIDDEN_SYMBOLS_RE = re.compile(r"[◈＋✕\U0001F300-\U0001FAFF\u2600-\u27BF]")


class UIStateAndRenderingTests(unittest.TestCase):
    def test_alignment_rename_developer_and_profile_memory_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_profile = Path(tmpdir) / ".user_profile.json"

            with (
                patch(
                    "src.ui.state.load_user_profile",
                    side_effect=lambda: load_user_profile(tmp_profile),
                ),
                patch(
                    "src.ui.state.save_user_profile",
                    side_effect=lambda p: save_user_profile(p, tmp_profile),
                ),
            ):
                at = AppTest.from_file(APP_PATH, default_timeout=45)
                at.run()
                self.assertFalse(at.exception)

                # Verify CSS hides avatars, uses full-screen width, fixes profile circle top-right, and aligns messages
                self.assertIn('[data-testid="stChatMessageAvatarUser"]', CUSTOM_CSS)
                self.assertIn('[data-testid="stSidebarCollapseButton"]', CUSTOM_CSS)
                self.assertIn('[data-testid="stExpandSidebarButton"]', CUSTOM_CSS)
                self.assertIn("visibility: visible !important;", CUSTOM_CSS)
                self.assertIn("max-width: none !important;", CUSTOM_CSS)
                self.assertIn("margin: 0 0 0 auto !important;", CUSTOM_CSS)
                self.assertIn("margin: 0 auto 0 0 !important;", CUSTOM_CSS)
                self.assertIn("position: fixed !important;", CUSTOM_CSS)
                self.assertIn("right: 1.35rem !important;", CUSTOM_CSS)
                self.assertIn("justify-content: flex-end !important;", CUSTOM_CSS)
                self.assertIn('[data-testid="InputInstructions"]', CUSTOM_CSS)

                # Ensure no emojis or HTML code leaks
                for md in list(at.markdown) + list(at.sidebar.markdown):
                    val = md.value
                    self.assertNotIn("No documents attached", val)
                    self.assertIsNone(_FORBIDDEN_SYMBOLS_RE.search(val))
                    if val.lstrip().startswith("<div"):
                        for line in val.splitlines():
                            self.assertTrue(line.strip(), f"Blank line inside HTML block: {val!r}")
                            self.assertFalse(
                                line.startswith("    "),
                                f"4-space indented line in HTML block risks code rendering: {line!r}",
                            )

                # Rename input starts completely empty and updates title cleanly
                cid = at.session_state["active_chat_id"]
                rename_inputs = [
                    t for t in at.sidebar.text_input if (t.key or "").startswith(f"rename_input_{cid}_")
                ]
                self.assertEqual(len(rename_inputs), 1)
                self.assertEqual(rename_inputs[0].value, "")
                self.assertEqual(rename_inputs[0].proto.placeholder, "")
                rename_inputs[0].set_value("Personal Memory Chat")
                [b for b in at.sidebar.button if b.label == "Save"][0].click().run()
                self.assertEqual(at.session_state["conversations"][cid].title, "Personal Memory Chat")

                # Open Profile page via top-right circle button
                profile_btns = [b for b in at.button if b.key == "profile_circle_btn"]
                self.assertEqual(len(profile_btns), 1)
                profile_btns[0].click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["active_view"], "profile")

                # Fill Name, About, Memory and save
                at.text_input[0].set_value("Karthik")
                at.text_area[0].set_value("Software developer specializing in Python and AI.")
                at.text_area[1].set_value("Currently building a RAG chatbot with Groq. Prefers VS Code.")
                [b for b in at.button if b.key == "btn_save_profile"][0].click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["user_profile"].name, "Karthik")

                # Return to chat and verify circle icon displays user initial 'K'
                [b for b in at.button if b.key == "btn_back_to_chat"][0].click().run()
                self.assertEqual(at.session_state["active_view"], "chat")
                profile_btn = [b for b in at.button if b.key == "profile_circle_btn"][0]
                self.assertEqual(profile_btn.label, "K")

                # Ask a personal question powered by Profile + Context Memory
                at.chat_input[0].set_value(
                    "What is my name, what am I currently building, and which editor do I prefer?"
                ).run()
                self.assertFalse(at.exception)
                reply = at.session_state["conversations"][cid].messages[-1]
                normalized_reply = reply.content.replace("\u202f", " ").replace("\xa0", " ")
                self.assertIn("Karthik", normalized_reply)
                self.assertIn("RAG", normalized_reply)
                self.assertIn("VS Code", normalized_reply)
                self.assertIsNone(_FORBIDDEN_SYMBOLS_RE.search(reply.content))

                # Clear Memory on Profile page keeps Name/About and clears Memory
                [b for b in at.button if b.key == "profile_circle_btn"][0].click().run()
                [b for b in at.button if b.key == "btn_clear_memory"][0].click().run()
                self.assertEqual(at.session_state["user_profile"].name, "Karthik")
                self.assertEqual(at.session_state["user_profile"].memory, "")
                [b for b in at.button if b.key == "btn_back_to_chat"][0].click().run()

                # Delete an individual message via the '...' popover menu
                self.assertEqual(len(at.session_state["conversations"][cid].messages), 2)
                del_msg_sel = [
                    s for s in at.sidebar.selectbox if (s.key or "").startswith(f"del_msg_sel_{cid}_")
                ]
                self.assertEqual(len(del_msg_sel), 1)
                del_msg_sel[0].set_value(0).run()
                del_msg_btn = [
                    b for b in at.sidebar.button if (b.key or "").startswith(f"del_msg_btn_{cid}_")
                ]
                self.assertEqual(len(del_msg_btn), 1)
                del_msg_btn[0].click().run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.session_state["conversations"][cid].messages), 1)

                # Create a second chat, then delete the first chat from the '...' menu
                [b for b in at.sidebar.button if b.key == "btn_new_chat"][0].click().run()
                cid2 = at.session_state["active_chat_id"]
                self.assertNotEqual(cid2, cid)
                del_chat_btn = [
                    b for b in at.sidebar.button if (b.key or "").startswith(f"del_chat_btn_{cid}_")
                ]
                self.assertEqual(len(del_chat_btn), 1)
                del_chat_btn[0].click().run()
                self.assertFalse(at.exception)
                self.assertNotIn(cid, at.session_state["conversations"])
                self.assertIn(cid2, at.session_state["conversations"])

                # Developer Mode toggle + model switch check
                [b for b in at.button if b.key == f"model_opt_{MODELS[1]}"][0].click().run()
                self.assertEqual(at.session_state["selected_model"], MODELS[1])
                dev_toggle = [t for t in at.sidebar.toggle if t.key == "developer_mode"][0]
                dev_toggle.set_value(True).run()
                self.assertTrue(any("Developer Options" in m.value for m in at.sidebar.markdown))
                [b for b in at.sidebar.button if b.label == "Reset Defaults"][0].click().run()
                self.assertEqual(at.session_state["dev_temperature"], DEFAULT_TEMPERATURE)
                self.assertEqual(at.session_state["dev_max_tokens"], DEFAULT_MAX_TOKENS)


if __name__ == "__main__":
    unittest.main()

