"""Sidebar UI with normal chat history view and toggleable Developer Options panel."""

from __future__ import annotations

import html

import streamlit as st

from src.ui.state import (
    Conversation,
    add_flash_notice,
    clear_current_conversation,
    create_new_conversation,
    delete_conversation,
    delete_message_from_conversation,
    get_active_conversation,
    remove_document_from_conversation,
    rename_conversation,
    reset_developer_settings,
    switch_conversation,
)


def _format_doc_meta(doc) -> str:
    parts = [doc.file_type.upper()]
    if doc.page_count:
        parts.append(f"{doc.page_count}p")
    parts.append(f"{doc.chunk_count} chunks")
    return " | ".join(parts)


def _render_developer_sidebar(active_chat: Conversation) -> None:
    """Render developer controls for LLM generation and RAG retrieval."""
    st.markdown(
        '<div class="sidebar-brand"><span class="sidebar-brand-title">Developer Options</span></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-label">Generation</div>', unsafe_allow_html=True)
    st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.5,
        step=0.05,
        key="dev_temperature",
        help="Controls output randomness (0.0 = deterministic, higher = more creative).",
    )
    st.slider(
        "Max Output Tokens",
        min_value=256,
        max_value=8192,
        step=128,
        key="dev_max_tokens",
        help="Upper token limit for reasoning and final response generation.",
    )
    st.slider(
        "Top-P",
        min_value=0.1,
        max_value=1.0,
        step=0.05,
        key="dev_top_p",
        help="Nucleus sampling probability mass cutoff.",
    )
    st.slider(
        "History Window",
        min_value=2,
        max_value=30,
        step=2,
        key="dev_max_history",
        help="Maximum recent messages included in the prompt context.",
    )

    st.markdown('<div class="sidebar-section-label">RAG Retrieval</div>', unsafe_allow_html=True)
    st.slider(
        "Top-K Chunks",
        min_value=1,
        max_value=10,
        step=1,
        key="dev_top_k",
        help="Maximum retrieved document chunks sent to the model per query.",
    )
    st.slider(
        "Similarity Threshold",
        min_value=0.0,
        max_value=0.60,
        step=0.02,
        key="dev_min_score",
        help="Minimum cosine similarity score required to include a chunk.",
    )

    st.markdown('<div class="sidebar-section-label">Session Status</div>', unsafe_allow_html=True)
    selected_model = html.escape(st.session_state.selected_model)
    doc_count = len(active_chat.documents)
    chunk_count = active_chat.vector_store.chunk_count
    last_model = next(
        (m.model_used for m in reversed(active_chat.messages) if m.role == "assistant" and m.model_used),
        "None",
    )
    st.markdown(
        f'<div class="dev-status-card">'
        f'<div><span>Selected:</span> <strong>{selected_model}</strong></div>'
        f'<div><span>Last reply:</span> <strong>{html.escape(last_model)}</strong></div>'
        f'<div><span>Indexed:</span> <strong>{doc_count} docs / {chunk_count} chunks</strong></div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.button(
        "Reset Defaults",
        key="btn_reset_dev",
        on_click=reset_developer_settings,
        use_container_width=True,
        type="secondary",
    )


def _render_chat_sidebar(active_chat: Conversation) -> None:
    """Render the standard clean chat sidebar."""
    chat_menu_nonce: int = st.session_state.get("chat_menu_nonce", 0)

    st.markdown(
        '<div class="sidebar-brand"><span class="sidebar-brand-title">Workspace AI</span></div>',
        unsafe_allow_html=True,
    )

    if st.button("+ New Chat", use_container_width=True, type="primary", key="btn_new_chat"):
        create_new_conversation()
        st.rerun()

    st.markdown('<div class="sidebar-section-label">Chats</div>', unsafe_allow_html=True)
    order: list[str] = st.session_state.conversation_order
    conversations = st.session_state.conversations

    with st.container(key="chat_history_window"):
        for cid in order:
            chat = conversations.get(cid)
            if chat is None:
                continue
            is_active = cid == active_chat.chat_id
            doc_suffix = f" ({len(chat.documents)} doc)" if len(chat.documents) == 1 else (
                f" ({len(chat.documents)} docs)" if len(chat.documents) > 1 else ""
            )
            label = f"{chat.title}{doc_suffix}"
            btn_key = f"chat_hist_active_{cid}" if is_active else f"chat_hist_{cid}"

            col_chat, col_menu = st.columns([0.83, 0.17], gap="small", vertical_alignment="center")
            with col_chat:
                if st.button(
                    label,
                    key=btn_key,
                    use_container_width=True,
                    type="secondary",
                ):
                    if not is_active:
                        switch_conversation(cid)
                        st.rerun()

            with col_menu:
                with st.popover(
                    "",
                    icon=":material/more_horiz:",
                    key=f"chat_menu_{cid}_{chat_menu_nonce}",
                    type="tertiary",
                    help="Chat options",
                    use_container_width=True,
                ):
                    st.markdown(
                        '<div class="popover-menu-title">Rename conversation</div>',
                        unsafe_allow_html=True,
                    )
                    new_name = st.text_input(
                        "New conversation name",
                        value="",
                        placeholder="",
                        key=f"rename_input_{cid}_{chat_menu_nonce}",
                        label_visibility="collapsed",
                    )
                    if st.button(
                        "Save",
                        key=f"save_rename_{cid}_{chat_menu_nonce}",
                        use_container_width=True,
                        type="primary",
                    ):
                        ok, msg = rename_conversation(cid, new_name)
                        if ok:
                            st.session_state.chat_menu_nonce = chat_menu_nonce + 1
                            st.rerun()
                        else:
                            add_flash_notice("warning", msg)
                            st.rerun()

                    if chat.messages:
                        st.markdown(
                            '<div class="popover-menu-title" style="margin-top:0.65rem;">Delete message</div>',
                            unsafe_allow_html=True,
                        )
                        msg_count = len(chat.messages)
                        selected_idx = st.selectbox(
                            "Select message to delete",
                            options=list(range(msg_count)),
                            format_func=lambda idx, msgs=chat.messages: (
                                f"{idx + 1}. {'You' if msgs[idx].role == 'user' else 'AI'}: "
                                + (
                                    " ".join(msgs[idx].content.split())[:26] + "..."
                                    if len(" ".join(msgs[idx].content.split())) > 26
                                    else " ".join(msgs[idx].content.split())
                                )
                            ),
                            key=f"del_msg_sel_{cid}_{chat_menu_nonce}_{msg_count}",
                            label_visibility="collapsed",
                        )
                        if st.button(
                            "Delete Message",
                            key=f"del_msg_btn_{cid}_{chat_menu_nonce}_{msg_count}",
                            use_container_width=True,
                            type="secondary",
                        ):
                            if delete_message_from_conversation(cid, int(selected_idx)):
                                st.session_state.chat_menu_nonce = chat_menu_nonce + 1
                                st.rerun()

                    st.markdown('<div class="popover-menu-divider"></div>', unsafe_allow_html=True)
                    if st.button(
                        "Delete Chat",
                        key=f"del_chat_btn_{cid}_{chat_menu_nonce}",
                        use_container_width=True,
                        type="secondary",
                    ):
                        if delete_conversation(cid):
                            st.session_state.chat_menu_nonce = chat_menu_nonce + 1
                            st.rerun()

    if active_chat.documents:
        doc_count = len(active_chat.documents)
        st.markdown(
            f'<div class="sidebar-section-label">Documents ({doc_count})</div>',
            unsafe_allow_html=True,
        )
        for doc_id, doc in list(active_chat.documents.items()):
            col_info, col_btn = st.columns([0.82, 0.18], gap="small", vertical_alignment="center")
            with col_info:
                safe_name = html.escape(doc.filename)
                meta = html.escape(_format_doc_meta(doc))
                st.markdown(
                    f'<div class="sidebar-doc-card" title="{safe_name}">'
                    f'<div class="sidebar-doc-name">{safe_name}</div>'
                    f'<div class="sidebar-doc-meta">{meta}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with col_btn:
                if st.button(
                    "x",
                    key=f"rm_doc_{active_chat.chat_id}_{doc_id}",
                    help=f"Remove {doc.filename}",
                    use_container_width=True,
                ):
                    removed_name = remove_document_from_conversation(active_chat, doc_id)
                    if removed_name:
                        add_flash_notice("info", f"Removed '{removed_name}' from this chat.")
                    st.rerun()

    st.divider()
    if st.button(
        "Clear Conversation",
        key="btn_clear_chat",
        use_container_width=True,
        disabled=not bool(active_chat.messages),
    ):
        clear_current_conversation()
        add_flash_notice("info", "Conversation messages cleared.")
        st.rerun()


def render_sidebar() -> None:
    """Render the sidebar toggle above and switch between normal and developer sidebars."""
    active_chat = get_active_conversation()

    with st.sidebar:
        dev_mode = st.toggle(
            "Developer Mode",
            key="developer_mode",
            help="Switch between the standard chat sidebar and developer controls (temperature, max output tokens, top-p, and RAG settings).",
        )
        if dev_mode:
            _render_developer_sidebar(active_chat)
        else:
            _render_chat_sidebar(active_chat)
