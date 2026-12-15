"""Session state models and helpers for multi-conversation chat and per-chat RAG context."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import streamlit as st

from src.config import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    MAX_HISTORY_MESSAGES,
    MIN_SIMILARITY_SCORE,
    MODELS,
    TOP_K_CHUNKS,
)
from src.profile_store import UserProfile, load_user_profile, save_user_profile
from src.rag_pipeline import IndexedDocumentInfo
from src.vector_store import InMemoryVectorStore


@dataclass
class SourceCitation:
    """Source reference metadata persisted on assistant messages."""

    filename: str
    location_label: str
    score: float
    excerpt: str


@dataclass
class ChatMessage:
    """Single message displayed in the conversation thread."""

    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    model_used: str | None = None
    fallback_from: str | None = None
    sources: list[SourceCitation] = field(default_factory=list)
    is_error: bool = False


@dataclass
class Conversation:
    """Isolated conversation state holding its own message history and indexed documents."""

    chat_id: str
    title: str = "New Chat"
    title_customized: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    messages: list[ChatMessage] = field(default_factory=list)
    documents: dict[str, IndexedDocumentInfo] = field(default_factory=dict)
    vector_store: InMemoryVectorStore = field(default_factory=InMemoryVectorStore)

    @property
    def document_names(self) -> list[str]:
        return [doc.filename for doc in self.documents.values()]


def _new_conversation() -> Conversation:
    return Conversation(chat_id=uuid.uuid4().hex[:10])


def init_session_state() -> None:
    """Initialize required Streamlit session state keys safely."""
    if "conversations" not in st.session_state:
        first_chat = _new_conversation()
        st.session_state.conversations = {first_chat.chat_id: first_chat}
        st.session_state.conversation_order = [first_chat.chat_id]
        st.session_state.active_chat_id = first_chat.chat_id

    if "selected_model" not in st.session_state or st.session_state.selected_model not in MODELS:
        st.session_state.selected_model = DEFAULT_MODEL

    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    if "flash_notices" not in st.session_state:
        st.session_state.flash_notices = []

    if "renaming_chat_id" not in st.session_state:
        st.session_state.renaming_chat_id = None

    if "model_menu_nonce" not in st.session_state:
        st.session_state.model_menu_nonce = 0

    if "chat_menu_nonce" not in st.session_state:
        st.session_state.chat_menu_nonce = 0

    if "developer_mode" not in st.session_state:
        st.session_state.developer_mode = False

    if "dev_temperature" not in st.session_state:
        st.session_state.dev_temperature = DEFAULT_TEMPERATURE

    if "dev_max_tokens" not in st.session_state:
        st.session_state.dev_max_tokens = DEFAULT_MAX_TOKENS

    if "dev_top_p" not in st.session_state:
        st.session_state.dev_top_p = DEFAULT_TOP_P

    if "dev_top_k" not in st.session_state:
        st.session_state.dev_top_k = TOP_K_CHUNKS

    if "dev_min_score" not in st.session_state:
        st.session_state.dev_min_score = MIN_SIMILARITY_SCORE

    if "dev_max_history" not in st.session_state:
        st.session_state.dev_max_history = MAX_HISTORY_MESSAGES

    if "active_view" not in st.session_state:
        st.session_state.active_view = "chat"

    if "user_profile" not in st.session_state:
        st.session_state.user_profile = load_user_profile()


def reset_developer_settings() -> None:
    """Restore developer generation and RAG parameters to defaults."""
    st.session_state.dev_temperature = DEFAULT_TEMPERATURE
    st.session_state.dev_max_tokens = DEFAULT_MAX_TOKENS
    st.session_state.dev_top_p = DEFAULT_TOP_P
    st.session_state.dev_top_k = TOP_K_CHUNKS
    st.session_state.dev_min_score = MIN_SIMILARITY_SCORE
    st.session_state.dev_max_history = MAX_HISTORY_MESSAGES


def update_user_profile(name: str, about: str, memory: str) -> UserProfile:
    """Update and persist the user's profile and context memory."""
    profile = UserProfile(
        name=name.strip(),
        about=about.strip(),
        memory=memory.strip(),
    )
    st.session_state.user_profile = profile
    save_user_profile(profile)
    return profile


def clear_user_memory() -> UserProfile:
    """Clear only the Memory field while keeping Name and About intact."""
    current: UserProfile = st.session_state.user_profile
    return update_user_profile(current.name, current.about, "")


def get_active_conversation() -> Conversation:
    """Return the active Conversation, recreating one if state is unexpectedly empty."""
    conversations: dict[str, Conversation] = st.session_state.conversations
    active_id: str = st.session_state.active_chat_id
    if active_id not in conversations:
        chat = _new_conversation()
        conversations[chat.chat_id] = chat
        st.session_state.conversation_order.insert(0, chat.chat_id)
        st.session_state.active_chat_id = chat.chat_id
        return chat
    return conversations[active_id]


def create_new_conversation() -> Conversation:
    """Create a fresh conversation and make it active."""
    st.session_state.renaming_chat_id = None
    st.session_state.active_view = "chat"
    current = get_active_conversation()
    # Reuse an already blank conversation instead of piling up empty "New Chat" entries
    if not current.messages and not current.documents and not current.title_customized:
        return current

    chat = _new_conversation()
    st.session_state.conversations[chat.chat_id] = chat
    st.session_state.conversation_order.insert(0, chat.chat_id)
    st.session_state.active_chat_id = chat.chat_id
    return chat


def switch_conversation(chat_id: str) -> None:
    """Switch the active conversation to chat_id if it exists."""
    if chat_id in st.session_state.conversations:
        st.session_state.active_chat_id = chat_id
        st.session_state.renaming_chat_id = None
        st.session_state.active_view = "chat"


def rename_conversation(chat_id: str, new_title: str) -> tuple[bool, str]:
    """Rename a conversation safely. Returns (success, message)."""
    chat = st.session_state.conversations.get(chat_id)
    if chat is None:
        return False, "Conversation not found."
    cleaned = " ".join(new_title.strip().split())
    if not cleaned:
        return False, "Conversation name cannot be empty."
    if len(cleaned) > 60:
        cleaned = cleaned[:60].rstrip()
    chat.title = cleaned
    chat.title_customized = True
    chat.updated_at = datetime.now(timezone.utc)
    return True, cleaned


def clear_current_conversation() -> None:
    """Clear messages in the active conversation while preserving attached documents."""
    chat = get_active_conversation()
    chat.messages.clear()
    if not chat.documents and not chat.title_customized:
        chat.title = "New Chat"
    chat.updated_at = datetime.now(timezone.utc)


def delete_message_from_conversation(chat_id: str, msg_index: int) -> bool:
    """Delete a single message at msg_index from the given conversation."""
    chat = st.session_state.conversations.get(chat_id)
    if chat is None or not (0 <= msg_index < len(chat.messages)):
        return False
    chat.messages.pop(msg_index)
    if not chat.messages and not chat.documents and not chat.title_customized:
        chat.title = "New Chat"
    chat.updated_at = datetime.now(timezone.utc)
    return True


def delete_conversation(chat_id: str) -> bool:
    """Delete an entire conversation from history, ensuring an active chat remains."""
    conversations: dict[str, Conversation] = st.session_state.conversations
    order: list[str] = st.session_state.conversation_order
    if chat_id not in conversations:
        return False
    conversations.pop(chat_id, None)
    if chat_id in order:
        order.remove(chat_id)

    if not order:
        fresh = _new_conversation()
        conversations[fresh.chat_id] = fresh
        order.append(fresh.chat_id)
        st.session_state.active_chat_id = fresh.chat_id
    elif st.session_state.active_chat_id == chat_id:
        st.session_state.active_chat_id = order[0]

    st.session_state.renaming_chat_id = None
    return True


def remove_document_from_conversation(chat: Conversation, doc_id: str) -> str | None:
    """Remove a document and its vectors from the conversation. Returns removed filename if found."""
    doc = chat.documents.pop(doc_id, None)
    if doc is None:
        return None
    chat.vector_store.remove_document(doc_id)
    chat.updated_at = datetime.now(timezone.utc)
    return doc.filename


def update_conversation_title_if_default(chat: Conversation, prompt_text: str) -> None:
    """Generate a concise conversation title from the first user prompt unless customized."""
    if chat.title_customized or chat.title != "New Chat":
        return
    cleaned = " ".join(prompt_text.strip().split())
    if not cleaned:
        return
    chat.title = f"{cleaned[:38]}..." if len(cleaned) > 38 else cleaned


def add_flash_notice(level: str, message: str) -> None:
    """Queue a transient status notice ('success', 'info', 'warning', 'error')."""
    st.session_state.setdefault("flash_notices", []).append((level, message))


def consume_flash_notices() -> list[tuple[str, str]]:
    """Return and clear pending flash notices."""
    notices: list[Any] = list(st.session_state.get("flash_notices", []))
    st.session_state.flash_notices = []
    return notices
