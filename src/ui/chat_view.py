"""Main chat area UI: clean box-free messages, animated dot loader, and ChatGPT-style model bar."""

from __future__ import annotations

import html
from datetime import datetime, timezone

import streamlit as st

from src.config import MODEL_DESCRIPTIONS, MODELS
from src.document_loader import DocumentProcessingError
from src.llm_service import LLMService
from src.profile_store import UserProfile
from src.rag_pipeline import RAGPipeline
from src.ui.state import (
    ChatMessage,
    Conversation,
    SourceCitation,
    add_flash_notice,
    consume_flash_notices,
    get_active_conversation,
    update_conversation_title_if_default,
)

GENERAL_STARTERS = (
    "Explain how Retrieval-Augmented Generation works in simple terms",
    "Write a clean Python decorator for retrying failed API calls",
    "Compare SQL and NoSQL databases in a concise table",
)

DOC_STARTERS = (
    "Summarize the uploaded document(s) and highlight key points",
    "What are the main topics or sections covered in these documents?",
    "List any key metrics, dates, or action items mentioned",
)


def _render_attached_documents_bar(chat: Conversation) -> None:
    if not chat.documents:
        return
    chips_html: list[str] = []
    for doc in chat.documents.values():
        safe_name = html.escape(doc.filename)
        ext = html.escape(doc.file_type.upper())
        detail = f"{doc.page_count}p" if doc.page_count else f"{doc.chunk_count} chunks"
        chips_html.append(
            f'<span class="doc-chip">'
            f'<span class="doc-chip-ext">{ext}</span>'
            f'<span>{safe_name}</span>'
            f'<span style="color:#9CA3AF;">({html.escape(detail)})</span>'
            f'</span>'
        )
    st.markdown(
        '<div class="attached-docs-bar">'
        '<span class="attached-docs-label">Attached</span>'
        + "".join(chips_html)
        + '</div>',
        unsafe_allow_html=True,
    )


def _render_flash_notices() -> None:
    for level, message in consume_flash_notices():
        if level == "success":
            st.success(message)
        elif level == "warning":
            st.warning(message)
        elif level == "error":
            st.error(message)
        else:
            st.info(message)


def _render_empty_state(chat: Conversation) -> None:
    has_docs = bool(chat.documents)
    heading = "Documents ready. Ask anything." if has_docs else "What can I help you with?"
    subtitle = (
        "Ask questions grounded in your attached documents, or attach more PDF / DOCX files below."
        if has_docs
        else "Ask any question, or click + in the chat bar below to upload PDF or Word (.docx) documents."
    )

    st.markdown(
        f'<div class="empty-hero">'
        f'<h1>{html.escape(heading)}</h1>'
        f'<p>{html.escape(subtitle)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    starters = DOC_STARTERS if has_docs else GENERAL_STARTERS
    cols = st.columns(len(starters), gap="small")
    for idx, (col, prompt) in enumerate(zip(cols, starters)):
        with col:
            if st.button(prompt, key=f"starter_{chat.chat_id}_{idx}", use_container_width=True):
                st.session_state.pending_prompt = prompt
                st.rerun()


def _render_message(msg: ChatMessage) -> None:
    with st.chat_message(msg.role):
        if msg.is_error:
            st.error(msg.content)
        else:
            st.markdown(msg.content)

        if msg.role == "assistant" and msg.model_used:
            meta_text = msg.model_used
            if msg.fallback_from:
                meta_text = f"{msg.model_used} (fallback from {msg.fallback_from})"
            st.markdown(
                f'<div class="msg-meta-line">{html.escape(meta_text)}</div>',
                unsafe_allow_html=True,
            )

        if msg.role == "assistant" and msg.sources:
            count = len(msg.sources)
            with st.expander(f"Sources ({count})", expanded=False):
                for src in msg.sources:
                    safe_file = html.escape(src.filename)
                    safe_loc = html.escape(src.location_label)
                    safe_excerpt = html.escape(src.excerpt)
                    score_pct = int(round(max(0.0, min(1.0, src.score)) * 100))
                    st.markdown(
                        f'<div class="source-item">'
                        f'<div class="source-item-head">{safe_file} | {safe_loc} | {score_pct}% match</div>'
                        f'<div class="source-item-snippet">{safe_excerpt}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )


def _ingest_uploaded_files(
    uploaded_files: list,
    chat: Conversation,
    rag_pipeline: RAGPipeline,
) -> None:
    """Process and index each uploaded PDF/DOCX into the active conversation."""
    for uploaded_file in uploaded_files:
        filename = getattr(uploaded_file, "name", "document")
        try:
            data = uploaded_file.getvalue()
            info, already_indexed = rag_pipeline.ingest_document(
                filename=filename,
                data=data,
                vector_store=chat.vector_store,
                existing_doc_ids=list(chat.documents.keys()),
            )
            if already_indexed:
                add_flash_notice("info", f"'{info.filename}' is already attached to this chat.")
            else:
                chat.documents[info.doc_id] = info
                chat.updated_at = datetime.now(timezone.utc)
                detail = (
                    f"{info.page_count} pages, {info.chunk_count} chunks"
                    if info.page_count
                    else f"{info.chunk_count} chunks"
                )
                add_flash_notice("success", f"Indexed '{info.filename}' ({detail}).")
        except DocumentProcessingError as exc:
            add_flash_notice("error", str(exc))
        except Exception as exc:  # noqa: BLE001
            add_flash_notice("error", f"Could not process '{filename}': {exc}")


def _build_citations(retrieved_items: list) -> list[SourceCitation]:
    seen: set[tuple[str, str]] = set()
    citations: list[SourceCitation] = []
    for item in retrieved_items:
        chunk = item.chunk
        key = (chunk.filename, chunk.location_label)
        if key in seen:
            continue
        seen.add(key)
        snippet = " ".join(chunk.text.split())
        if len(snippet) > 240:
            snippet = f"{snippet[:237]}..."
        citations.append(
            SourceCitation(
                filename=chunk.filename,
                location_label=chunk.location_label,
                score=item.score,
                excerpt=snippet,
            )
        )
    return citations


def _last_user_query(chat: Conversation) -> str | None:
    for msg in reversed(chat.messages):
        if msg.role == "user" and not msg.is_error:
            return msg.content
    return None


def _render_loading_indicator(placeholder) -> None:
    """Render a clean pure-animation dot loader without distracting status text."""
    placeholder.markdown(
        '<div class="typing-loader" aria-label="Loading"><span></span><span></span><span></span></div>',
        unsafe_allow_html=True,
    )


def _render_model_switcher(selected_model: str) -> None:
    """Render a compact ChatGPT-style model dropdown pill beside the bottom chat input."""
    nonce: int = st.session_state.get("model_menu_nonce", 0)
    with st.popover(
        selected_model,
        key=f"model_switcher_{nonce}",
        type="tertiary",
        help="Switch model (auto-fallback active)",
    ):
        st.markdown('<div class="popover-menu-title">Model</div>', unsafe_allow_html=True)
        for model in MODELS:
            is_selected = model == selected_model
            desc = MODEL_DESCRIPTIONS.get(model, "")
            opt_key = f"model_opt_{model}"
            option_label = f"{model}  (Active)" if is_selected else model
            if st.button(
                option_label,
                key=opt_key,
                type="primary" if is_selected else "tertiary",
                use_container_width=True,
            ):
                if not is_selected:
                    st.session_state.selected_model = model
                st.session_state.model_menu_nonce = nonce + 1
                st.rerun()
            if desc:
                st.markdown(
                    f'<div class="model-opt-desc">{html.escape(desc)}</div>',
                    unsafe_allow_html=True,
                )


def _render_profile_trigger() -> None:
    """Render the circular profile button fixed in the top-right corner."""
    profile: UserProfile = st.session_state.user_profile
    initials = profile.initials()
    if initials:
        clicked = st.button(
            initials,
            key="profile_circle_btn",
            help="Profile & Context Memory",
            type="secondary",
        )
    else:
        clicked = st.button(
            "",
            icon=":material/person:",
            key="profile_circle_btn",
            help="Profile & Context Memory",
            type="secondary",
        )
    if clicked:
        st.session_state.active_view = "profile"
        st.rerun()


def render_chat_view(llm_service: LLMService, rag_pipeline: RAGPipeline) -> None:
    """Render the main chat interface and handle user messages & document uploads."""
    chat = get_active_conversation()
    selected_model: str = st.session_state.selected_model

    _render_profile_trigger()
    _render_attached_documents_bar(chat)

    if not llm_service.is_configured():
        st.error(
            "Missing `GROQ_API_KEY` in `.env`. Add your API key to `.env` and refresh to enable responses."
        )

    _render_flash_notices()

    if not chat.messages:
        _render_empty_state(chat)
    else:
        for msg in chat.messages:
            _render_message(msg)

    live_turn_container = st.container()

    # Clean bottom area: compact model pill directly above simple chat input (no wrapping box)
    with st.bottom:
        with st.container(key="chat_composer_dock"):
            _render_model_switcher(selected_model)
            submission = st.chat_input(
                placeholder="Message AI or attach PDF / DOCX with +...",
                accept_file="multiple",
                file_type=["pdf", "docx"],
                key="chat_input",
                submit_mode="disable",
            )

    user_text = ""
    uploaded_files: list = []

    if submission is not None:
        if isinstance(submission, str):
            user_text = submission.strip()
        else:
            user_text = (submission.text or "").strip()
            uploaded_files = list(getattr(submission, "files", []) or [])
    elif st.session_state.pending_prompt:
        user_text = str(st.session_state.pending_prompt).strip()
        st.session_state.pending_prompt = None

    if not user_text and not uploaded_files:
        return

    if uploaded_files:
        with live_turn_container:
            upload_slot = st.empty()
            _render_loading_indicator(upload_slot)
            _ingest_uploaded_files(uploaded_files, chat, rag_pipeline)
            upload_slot.empty()
        if not user_text:
            st.rerun()

    if not user_text:
        return

    update_conversation_title_if_default(chat, user_text)
    with live_turn_container:
        with st.chat_message("user"):
            st.markdown(user_text)

        with st.chat_message("assistant"):
            status_slot = st.empty()
            _render_loading_indicator(status_slot)
            retrieved_items = []

            if chat.documents and chat.vector_store.chunk_count > 0:
                prev_query = _last_user_query(chat)
                retrieved_items = rag_pipeline.retrieve(
                    query=user_text,
                    vector_store=chat.vector_store,
                    previous_user_query=prev_query,
                    top_k=int(st.session_state.dev_top_k),
                    min_score=float(st.session_state.dev_min_score),
                )

            llm_history = [
                {"role": m.role, "content": m.content}
                for m in chat.messages
                if not m.is_error
            ]
            llm_messages = llm_service.build_messages(
                history=llm_history,
                user_query=user_text,
                attached_doc_names=chat.document_names,
                retrieved_items=retrieved_items,
                user_profile=st.session_state.user_profile,
                max_history=int(st.session_state.dev_max_history),
            )
            llm_response = llm_service.generate_reply(
                messages=llm_messages,
                preferred_model=selected_model,
                temperature=float(st.session_state.dev_temperature),
                max_tokens=int(st.session_state.dev_max_tokens),
                top_p=float(st.session_state.dev_top_p),
            )
            status_slot.empty()

    citations = _build_citations(retrieved_items) if llm_response.success else []

    chat.messages.append(ChatMessage(role="user", content=user_text))
    chat.messages.append(
        ChatMessage(
            role="assistant",
            content=llm_response.content,
            model_used=llm_response.model_used,
            fallback_from=llm_response.fallback_from,
            sources=citations,
            is_error=not llm_response.success,
        )
    )
    chat.updated_at = datetime.now(timezone.utc)
    st.rerun()
