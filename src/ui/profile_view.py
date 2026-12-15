"""Profile page UI for managing Name, About, and persistent Context Memory."""

from __future__ import annotations

import html

import streamlit as st

from src.profile_store import UserProfile
from src.ui.state import (
    add_flash_notice,
    clear_user_memory,
    consume_flash_notices,
    update_user_profile,
)


def render_profile_view() -> None:
    """Render the dedicated Profile & Memory page in the dark indigo theme."""
    profile: UserProfile = st.session_state.user_profile

    col_head, col_back = st.columns([0.78, 0.22], vertical_alignment="center")
    with col_head:
        st.markdown(
            '<div class="profile-page-header">'
            '<h1>Profile</h1>'
            '<p>Personal details and context memory shared across conversations.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    with col_back:
        if st.button("Back to Chat", key="btn_back_to_chat", use_container_width=True, type="secondary"):
            st.session_state.active_view = "chat"
            st.rerun()

    for level, msg in consume_flash_notices():
        if level == "success":
            st.success(msg)
        elif level == "info":
            st.info(msg)
        elif level == "warning":
            st.warning(msg)
        else:
            st.error(msg)

    with st.container(key="profile_card"):
        name_val = st.text_input(
            "Name",
            value=profile.name,
            key="profile_name_input",
            placeholder="Enter your name",
        )
        about_val = st.text_area(
            "About",
            value=profile.about,
            key="profile_about_input",
            height=110,
            placeholder="Role, background, interests, or projects you work on",
        )
        memory_val = st.text_area(
            "Memory",
            value=profile.memory,
            key="profile_memory_input",
            height=150,
            placeholder="Personal facts, preferences, or context the chatbot should remember when answering",
        )

        col_save, col_clear = st.columns([0.65, 0.35], gap="small")
        with col_save:
            if st.button("Save Profile", key="btn_save_profile", type="primary", use_container_width=True):
                update_user_profile(name_val, about_val, memory_val)
                add_flash_notice("success", "Profile and context memory saved.")
                st.rerun()
        with col_clear:
            if st.button(
                "Clear Memory",
                key="btn_clear_memory",
                type="secondary",
                use_container_width=True,
                disabled=not bool(profile.memory.strip()),
            ):
                clear_user_memory()
                add_flash_notice("info", "Context memory cleared.")
                st.rerun()

    status_text = (
        "Active: The chatbot will use these details and your conversation history when answering personal questions."
        if profile.is_populated
        else "Empty: Add your Name, About, or Memory above so the chatbot can remember personal details."
    )
    history_window = int(st.session_state.dev_max_history)
    st.markdown(
        f'<div class="profile-memory-status">'
        f'<strong>Context Memory Status:</strong> {html.escape(status_text)}<br/>'
        f'<span>Conversation window: last {history_window} messages</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
