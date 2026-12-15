"""Refined dark charcoal and indigo stylesheet for the Streamlit chat interface."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """<style>
:root {
    --bg-canvas: #0E1015;
    --bg-sidebar: #12141C;
    --bg-surface: #171A23;
    --bg-surface-hover: #1E2230;
    --bg-user-bubble: #1B1E2B;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-accent: rgba(99, 102, 241, 0.36);
    --text-primary: #ECEEF2;
    --text-secondary: #9CA3AF;
    --text-muted: #6B7280;
    --accent: #6366F1;
    --accent-light: #818CF8;
    --accent-soft: rgba(99, 102, 241, 0.14);
}

html, body, [class*="css"] {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
}

#MainMenu, footer, [data-testid="stAppDeployButton"] {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    border-bottom: none !important;
}

/* Keep native Streamlit sidebar collapse (<<) and expand (>>) arrow buttons always visible */
[data-testid="stSidebarHeader"],
[data-testid="stSidebarCollapseButton"],
[data-testid="stExpandSidebarButton"] {
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
}

[data-testid="stSidebarCollapseButton"] button,
[data-testid="stExpandSidebarButton"] button {
    color: #D1D5DB !important;
    visibility: visible !important;
    opacity: 1 !important;
}

[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stExpandSidebarButton"] button:hover {
    color: #FFFFFF !important;
}

/* Full-screen horizontal breadth for the chat window */
section[data-testid="stMain"] {
    align-items: stretch !important;
}

section[data-testid="stMain"] .block-container,
[data-testid="stMainBlockContainer"] {
    max-width: none !important;
    width: 100% !important;
    min-width: 100% !important;
    box-sizing: border-box !important;
    padding-top: 3.5rem !important;
    padding-bottom: 8rem !important;
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
}

[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
    width: 100% !important;
    max-width: 100% !important;
}

@media (max-width: 768px) {
    section[data-testid="stMain"] .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 3.2rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
        padding-bottom: 7.5rem !important;
    }
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-subtle) !important;
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 0.85rem !important;
    padding-bottom: 1.2rem !important;
}

/* Developer Mode toggle switch above the sidebar with matching indigo theme & hover explanation */
section[data-testid="stSidebar"] [class*="st-key-developer_mode"] {
    position: relative;
    background-color: rgba(99, 102, 241, 0.08);
    border: 1px solid rgba(99, 102, 241, 0.28);
    border-radius: 10px;
    padding: 0.42rem 0.65rem;
    margin-bottom: 0.7rem;
    transition: border-color 150ms ease, background-color 150ms ease;
}

section[data-testid="stSidebar"] [class*="st-key-developer_mode"]:hover {
    border-color: rgba(99, 102, 241, 0.65);
    background-color: rgba(99, 102, 241, 0.14);
}

section[data-testid="stSidebar"] [class*="st-key-developer_mode"]::after {
    content: "Switch between normal chat sidebar and developer options (temperature, max tokens, top-p, RAG settings).";
    position: absolute;
    left: 0;
    right: 0;
    top: calc(100% + 6px);
    z-index: 9999;
    background-color: #1A1D29;
    color: #ECEEF2;
    border: 1px solid rgba(99, 102, 241, 0.55);
    border-radius: 8px;
    padding: 0.48rem 0.6rem;
    font-size: 0.74rem;
    line-height: 1.38;
    white-space: normal;
    box-sizing: border-box;
    opacity: 0;
    visibility: hidden;
    pointer-events: none;
    transition: opacity 160ms ease;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.45);
}

section[data-testid="stSidebar"] [class*="st-key-developer_mode"]:hover::after {
    opacity: 1;
    visibility: visible;
}

section[data-testid="stSidebar"] [class*="st-key-developer_mode"] label {
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    color: var(--text-primary) !important;
}

.sidebar-brand {
    display: flex;
    align-items: center;
    padding: 0.05rem 0.1rem 0.65rem 0.1rem;
    margin-bottom: 0.6rem;
    border-bottom: 1px solid var(--border-subtle);
}

.sidebar-brand-title {
    font-size: 0.98rem;
    font-weight: 600;
    color: var(--text-primary);
    letter-spacing: -0.015em;
}

.sidebar-section-label {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--text-muted);
    margin: 0.95rem 0 0.42rem 0.15rem;
}

.sidebar-doc-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 0.45rem 0.6rem;
    margin-bottom: 0.25rem;
}

.sidebar-doc-name {
    font-size: 0.81rem;
    font-weight: 500;
    color: var(--text-primary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.sidebar-doc-meta {
    font-size: 0.71rem;
    color: var(--text-secondary);
    margin-top: 0.1rem;
}

.dev-status-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 0.55rem 0.7rem;
    margin-bottom: 0.65rem;
    font-size: 0.76rem;
    color: var(--text-secondary);
    line-height: 1.55;
}

.dev-status-card strong {
    color: var(--text-primary);
    font-weight: 500;
}

section[data-testid="stSidebar"] .stButton > button {
    border-radius: 8px !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    transition: background-color 140ms ease, border-color 140ms ease !important;
}

/* Chat History list: #6366F1 New Chat color theme, white left-aligned names */
section[data-testid="stSidebar"] [class*="st-key-chat_history_window"] {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
}

section[data-testid="stSidebar"] [class*="st-key-chat_hist_"] button {
    background-color: rgba(99, 102, 241, 0.18) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(99, 102, 241, 0.34) !important;
    border-radius: 8px !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding: 0.44rem 0.7rem !important;
    width: 100% !important;
    min-height: 36px !important;
}

section[data-testid="stSidebar"] [class*="st-key-chat_hist_"] button:hover {
    background-color: rgba(99, 102, 241, 0.42) !important;
    border-color: rgba(99, 102, 241, 0.72) !important;
}

section[data-testid="stSidebar"] [class*="st-key-chat_hist_"] button,
section[data-testid="stSidebar"] [class*="st-key-chat_hist_"] button > div,
section[data-testid="stSidebar"] [class*="st-key-chat_hist_"] button span,
section[data-testid="stSidebar"] [class*="st-key-chat_hist_"] button [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [class*="st-key-chat_hist_"] button p {
    color: #FFFFFF !important;
    text-align: left !important;
    justify-content: flex-start !important;
    width: 100% !important;
    margin: 0 !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
}

section[data-testid="stSidebar"] [class*="st-key-chat_hist_active_"] button {
    background-color: #6366F1 !important;
    color: #FFFFFF !important;
    border: 1px solid #6366F1 !important;
}

section[data-testid="stSidebar"] [class*="st-key-chat_hist_active_"] button:hover {
    background-color: #5558E6 !important;
}

section[data-testid="stSidebar"] [class*="st-key-chat_menu_"] [data-testid="stPopoverButton"] {
    background: transparent !important;
    border: 1px solid transparent !important;
    color: var(--text-secondary) !important;
    border-radius: 8px !important;
    min-height: 34px !important;
    padding: 0.25rem !important;
}

section[data-testid="stSidebar"] [class*="st-key-chat_menu_"] [data-testid="stPopoverButton"]:hover {
    background-color: rgba(99, 102, 241, 0.22) !important;
    color: #FFFFFF !important;
}

/* Hide Streamlit 'Press Enter to apply' instruction inside rename box */
[class*="st-key-rename_input_"] [data-testid="InputInstructions"] {
    display: none !important;
}

/* Top-right corner fixed circle profile button & Profile page */
[class*="st-key-profile_circle_btn"] {
    position: fixed !important;
    top: 0.75rem !important;
    right: 1.35rem !important;
    width: auto !important;
    z-index: 1000010 !important;
    margin: 0 !important;
}

[class*="st-key-profile_circle_btn"] button {
    width: 40px !important;
    height: 40px !important;
    min-width: 40px !important;
    min-height: 40px !important;
    padding: 0 !important;
    border-radius: 50% !important;
    background-color: var(--bg-surface) !important;
    border: 1.5px solid rgba(99, 102, 241, 0.65) !important;
    color: #FFFFFF !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.35) !important;
}

[class*="st-key-profile_circle_btn"] button:hover {
    background-color: var(--accent) !important;
    border-color: var(--accent) !important;
    color: #FFFFFF !important;
}

.profile-page-header h1 {
    font-size: 1.45rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
    margin: 0 0 0.2rem 0 !important;
}

.profile-page-header p {
    font-size: 0.88rem;
    color: var(--text-secondary);
    margin: 0 0 0.85rem 0;
}

[class*="st-key-profile_card"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    padding: 1.15rem !important;
    margin-bottom: 0.9rem !important;
}

.profile-memory-status {
    background-color: rgba(99, 102, 241, 0.08);
    border: 1px solid rgba(99, 102, 241, 0.28);
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    font-size: 0.82rem;
    color: var(--text-secondary);
    line-height: 1.5;
}

.profile-memory-status strong {
    color: var(--text-primary);
}

/* Popover menus */
.popover-menu-title {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    margin-bottom: 0.45rem;
}

.popover-menu-divider {
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    margin: 0.65rem 0 0.5rem 0;
}

[class*="st-key-del_msg_btn_"] button:hover,
[class*="st-key-del_chat_btn_"] button:hover {
    border-color: rgba(239, 68, 68, 0.55) !important;
    background-color: rgba(239, 68, 68, 0.14) !important;
    color: #FCA5A5 !important;
}

.model-opt-desc {
    font-size: 0.74rem;
    color: var(--text-secondary);
    margin: -0.25rem 0 0.5rem 0.2rem;
    line-height: 1.3;
}

/* Attached documents strip (only shown when files exist) */
.attached-docs-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.4rem;
    margin-bottom: 1rem;
    padding: 0.45rem 0.7rem;
    background: rgba(23, 26, 35, 0.68);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
}

.attached-docs-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-right: 0.2rem;
}

.doc-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-size: 0.78rem;
    color: var(--text-primary);
    background: var(--bg-surface-hover);
    border: 1px solid var(--border-subtle);
    border-radius: 7px;
    padding: 0.18rem 0.55rem;
}

.doc-chip-ext {
    font-size: 0.66rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    color: #A5B4FC;
    text-transform: uppercase;
}

/* Empty welcome state */
.empty-hero {
    text-align: center;
    padding: 3.4rem 1rem 1.75rem 1rem;
}

.empty-hero h1 {
    font-size: 1.55rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.02em !important;
    margin: 0 0 0.45rem 0 !important;
}

.empty-hero p {
    font-size: 0.92rem;
    color: var(--text-secondary);
    max-width: 480px;
    margin: 0 auto;
    line-height: 1.5;
}

/* Simple, box-free chat layout: no avatars, user on right, assistant on left */
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"],
[data-testid="stChatMessageAvatarCustom"] {
    display: none !important;
}

[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 0.45rem 0 !important;
    margin-bottom: 0.35rem !important;
    gap: 0 !important;
    width: 100% !important;
    display: flex !important;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    justify-content: flex-end !important;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    display: flex !important;
    flex-direction: column !important;
    align-items: flex-end !important;
    flex: 0 1 auto !important;
    width: fit-content !important;
    margin: 0 0 0 auto !important;
    max-width: 72% !important;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] > div,
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stVerticalBlock"],
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stElementContainer"],
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdown"] {
    width: fit-content !important;
    max-width: 100% !important;
    margin: 0 0 0 auto !important;
    align-items: flex-end !important;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] {
    background-color: var(--bg-user-bubble) !important;
    border-radius: 14px !important;
    padding: 0.62rem 1rem !important;
    display: inline-block !important;
    width: fit-content !important;
    max-width: 100% !important;
    margin: 0 0 0 auto !important;
    text-align: left !important;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    justify-content: flex-start !important;
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) [data-testid="stChatMessageContent"] {
    display: flex !important;
    flex-direction: column !important;
    align-items: stretch !important;
    flex: 1 1 auto !important;
    width: 100% !important;
    margin: 0 auto 0 0 !important;
    max-width: 100% !important;
    text-align: left !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
    font-size: 0.95rem !important;
    line-height: 1.66 !important;
    color: var(--text-primary) !important;
}

[data-testid="stChatMessage"] h1,
[data-testid="stChatMessage"] h2,
[data-testid="stChatMessage"] h3 {
    margin-top: 0.95rem !important;
    margin-bottom: 0.45rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
}

[data-testid="stChatMessage"] table {
    width: 100%;
    border-collapse: collapse;
    margin: 0.75rem 0;
    font-size: 0.88rem;
}

[data-testid="stChatMessage"] th,
[data-testid="stChatMessage"] td {
    border: 1px solid var(--border-subtle) !important;
    padding: 0.45rem 0.65rem !important;
    text-align: left;
}

[data-testid="stChatMessage"] th {
    background-color: var(--bg-surface-hover) !important;
    font-weight: 600;
}

[data-testid="stChatMessage"] pre {
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
}

.msg-meta-line {
    font-size: 0.73rem;
    color: var(--text-muted);
    margin-top: 0.35rem;
}

.source-item {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 8px;
    padding: 0.55rem 0.75rem;
    margin-bottom: 0.45rem;
}

.source-item-head {
    font-size: 0.78rem;
    font-weight: 600;
    color: #C7D2FE;
    margin-bottom: 0.25rem;
}

.source-item-snippet {
    font-size: 0.8rem;
    color: var(--text-secondary);
    line-height: 1.45;
}

/* Full-width bottom chat bar + floating ChatGPT model pill */
[data-testid="stBottom"] {
    background: linear-gradient(180deg, rgba(14, 16, 21, 0) 0%, #0E1015 30%) !important;
    padding-top: 0.5rem !important;
    padding-bottom: 0.8rem !important;
}

[data-testid="stBottom"] > div {
    max-width: none !important;
    width: 100% !important;
    align-items: stretch !important;
    padding-left: 0 !important;
    padding-right: 0 !important;
}

[data-testid="stBottomBlockContainer"] {
    max-width: none !important;
    width: 100% !important;
    min-width: 100% !important;
    box-sizing: border-box !important;
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
}

[data-testid="stBottomBlockContainer"] > [data-testid="stVerticalBlock"] {
    width: 100% !important;
    max-width: 100% !important;
}

@media (max-width: 768px) {
    [data-testid="stBottomBlockContainer"] {
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
    }
}

[class*="st-key-chat_composer_dock"] {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    gap: 0.35rem !important;
    width: 100% !important;
    max-width: 100% !important;
}

[class*="st-key-chat_composer_dock"] [data-testid="stChatInput"] {
    width: 100% !important;
    max-width: 100% !important;
}

[class*="st-key-chat_composer_dock"] [data-testid="stChatInput"] > div {
    background-color: var(--bg-surface) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 14px !important;
    transition: border-color 150ms ease !important;
}

[class*="st-key-chat_composer_dock"] [data-testid="stChatInput"] > div:focus-within {
    border-color: var(--accent) !important;
}

[data-testid="stChatInputSubmitButton"] {
    border-radius: 9px !important;
}

[class*="st-key-model_switcher_"] [data-testid="stPopoverButton"] {
    background-color: rgba(23, 26, 35, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 999px !important;
    padding: 0.18rem 0.68rem !important;
    min-height: 28px !important;
    color: var(--text-secondary) !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
}

[class*="st-key-model_switcher_"] [data-testid="stPopoverButton"]:hover {
    background-color: rgba(99, 102, 241, 0.16) !important;
    border-color: rgba(99, 102, 241, 0.45) !important;
    color: var(--text-primary) !important;
}

/* Pure animated three-dot typing loader matched to indigo accent */
.typing-loader {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 0.55rem 0.2rem;
}

.typing-loader span {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: var(--accent);
    animation: typing-wave 1.15s ease-in-out infinite;
}

.typing-loader span:nth-child(2) {
    background-color: var(--accent-light);
    animation-delay: 0.18s;
}

.typing-loader span:nth-child(3) {
    background-color: #A5B4FC;
    animation-delay: 0.36s;
}

@keyframes typing-wave {
    0%, 80%, 100% {
        transform: translateY(0) scale(0.78);
        opacity: 0.38;
    }
    40% {
        transform: translateY(-4px) scale(1);
        opacity: 1;
    }
}
</style>"""


def inject_custom_css() -> None:
    """Inject refined dark-mode layout and typography CSS into the Streamlit app."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
