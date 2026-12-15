"""Streamlit entry point for the RAG-powered AI Chatbot."""

from __future__ import annotations

import streamlit as st

from src.config import load_app_config
from src.embeddings import EmbeddingGenerator
from src.llm_service import LLMService
from src.rag_pipeline import RAGPipeline
from src.ui.chat_view import render_chat_view
from src.ui.profile_view import render_profile_view
from src.ui.sidebar import render_sidebar
from src.ui.state import init_session_state
from src.ui.styles import inject_custom_css

st.set_page_config(
    page_title="Workspace AI - RAG Chatbot",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading embedding model...")
def get_rag_pipeline() -> RAGPipeline:
    """Load the local sentence-transformer embedding model once across reruns."""
    embedder = EmbeddingGenerator()
    # Warm the underlying model cleanly during cached initialization
    embedder.embed_query("warmup")
    return RAGPipeline(embedder=embedder)


@st.cache_resource
def get_llm_service() -> LLMService:
    """Create the shared Groq LLM client configured from .env."""
    return LLMService(config=load_app_config())


def main() -> None:
    inject_custom_css()
    init_session_state()

    llm_service = get_llm_service()
    rag_pipeline = get_rag_pipeline()

    render_sidebar()
    if st.session_state.active_view == "profile":
        render_profile_view()
    else:
        render_chat_view(llm_service=llm_service, rag_pipeline=rag_pipeline)


if __name__ == "__main__":
    main()
