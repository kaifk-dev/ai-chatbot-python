"""Streamlit responsive chat interface for the modular AI chatbot."""

from __future__ import annotations

from dataclasses import asdict
import json
import streamlit as st

from src.config import AppConfig
from src.engine import (
    BotReply,
    ChatMessage,
    ChatbotEngine,
    current_timestamp_iso,
    format_timestamp_display,
)
from src.exceptions import ChatbotError
from src.logger import get_logger, setup_logging

SAMPLE_PROMPTS: tuple[str, ...] = (
    "What can you do?",
    "Explain your architecture",
    "What is TF-IDF?",
    "Give me a Python tip",
    "How do I enable the LLM?",
    "Tell me a joke",
)

_CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 960px;
}
.chat-meta {
    font-size: 0.78rem;
    opacity: 0.75;
    margin-top: 0.25rem;
}
.status-pill {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    border: 1px solid rgba(128, 128, 128, 0.35);
    margin-right: 0.35rem;
}
</style>
"""


@st.cache_resource(show_spinner="Loading NLP intent classifier...")
def _load_engine_and_config() -> tuple[AppConfig, ChatbotEngine]:
    """Initialize configuration, logging, and ChatbotEngine once per server process."""
    config = AppConfig.from_env()
    setup_logging(level=config.log_level, log_file=config.log_file)
    logger = get_logger("app")
    engine, summary = ChatbotEngine.from_config(config)
    if summary is not None:
        logger.info(
            "Auto-trained intent model on startup (%d intents, %d patterns).",
            summary.num_intents,
            summary.num_patterns,
        )
    return config, engine


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "last_training_note" not in st.session_state:
        st.session_state.last_training_note = None


def _clear_chat() -> None:
    """Reset the active conversation history."""
    st.session_state.messages = []
    st.session_state.pending_prompt = None


def _format_assistant_caption(message: ChatMessage) -> str:
    """Build a concise metadata caption for assistant messages."""
    time_label = format_timestamp_display(message.timestamp)
    if message.source == "nlp" and message.intent:
        conf = f"{message.confidence:.0%}" if message.confidence is not None else "n/a"
        return f"🕒 {time_label} · NLP Intent: `{message.intent}` ({conf})"
    if message.source == "llm":
        return f"🕒 {time_label} · LLM Fallback"
    if message.source == "fallback":
        return f"🕒 {time_label} · Smart Fallback"
    return f"🕒 {time_label}"


def _render_sidebar(config: AppConfig, engine: ChatbotEngine) -> bool:
    """Render sidebar controls and return whether LLM fallback is enabled for this session."""
    with st.sidebar:
        st.header("Assistant Controls")

        intent_count = len(engine.classifier.intent_tags)
        llm_status = "Configured" if config.is_llm_configured else "Local Mode"
        st.markdown(
            f'<span class="status-pill">NLP: {intent_count} intents</span>'
            f'<span class="status-pill">LLM: {llm_status}</span>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Messages are matched locally via TF-IDF + Logistic Regression first."
        )

        st.divider()
        allow_llm = st.toggle(
            "Use LLM for low-confidence queries",
            value=config.is_llm_configured,
            disabled=not config.is_llm_configured,
            help=(
                "Requires LLM_ENABLED=true and LLM_API_KEY in your .env file."
                if not config.is_llm_configured
                else f"Routes unmatched queries to {config.llm_model}."
            ),
        )

        with st.expander("Classifier Thresholds", expanded=False):
            conf_threshold = st.slider(
                "Confidence threshold",
                min_value=0.10,
                max_value=0.95,
                value=float(engine.classifier.confidence_threshold),
                step=0.05,
                help="Minimum predicted probability required to accept an intent.",
            )
            sim_threshold = st.slider(
                "Cosine similarity threshold",
                min_value=0.05,
                max_value=0.80,
                value=float(engine.classifier.similarity_threshold),
                step=0.05,
                help="Minimum TF-IDF similarity to training patterns.",
            )
            engine.update_thresholds(conf_threshold, sim_threshold)

        st.divider()
        col_clear, col_retrain = st.columns(2)
        with col_clear:
            if st.button("Clear Chat", use_container_width=True, type="secondary"):
                _clear_chat()
                st.rerun()
        with col_retrain:
            if st.button("Retrain NLP", use_container_width=True):
                try:
                    summary = engine.retrain()
                    cv_part = (
                        f" · {summary.cv_folds}-fold CV: {summary.cv_accuracy:.1%}"
                        if summary.cv_accuracy is not None
                        else ""
                    )
                    st.session_state.last_training_note = (
                        f"Retrained on {summary.num_intents} intents "
                        f"({summary.num_patterns} patterns{cv_part})."
                    )
                except ChatbotError as exc:
                    st.error(f"Retraining failed: {exc}")

        if st.session_state.last_training_note:
            st.success(st.session_state.last_training_note)

        messages: list[ChatMessage] = st.session_state.messages
        if messages:
            export_payload = json.dumps(
                [asdict(msg) for msg in messages],
                indent=2,
            )
            st.download_button(
                label="Export Chat JSON",
                data=export_payload,
                file_name="chat_history.json",
                mime="application/json",
                use_container_width=True,
            )

        st.divider()
        st.subheader("Quick Prompts")
        for idx, prompt in enumerate(SAMPLE_PROMPTS):
            if st.button(prompt, key=f"sidebar_prompt_{idx}", use_container_width=True):
                st.session_state.pending_prompt = prompt
                st.rerun()

    return allow_llm


def _handle_user_turn(
    prompt: str,
    engine: ChatbotEngine,
    allow_llm: bool,
) -> None:
    """Append the user message, generate the assistant reply, and store both."""
    history_before = list(st.session_state.messages)
    user_msg = ChatMessage(
        role="user",
        content=prompt.strip(),
        timestamp=current_timestamp_iso(),
        source="system",
    )
    st.session_state.messages.append(user_msg)

    reply: BotReply = engine.process_message(
        prompt,
        history=history_before,
        allow_llm=allow_llm,
    )
    assistant_msg = ChatMessage(
        role="assistant",
        content=reply.text,
        timestamp=reply.timestamp,
        source=reply.source,
        intent=reply.intent,
        confidence=reply.confidence,
    )
    st.session_state.messages.append(assistant_msg)


def main() -> None:
    """Render the Streamlit chatbot application."""
    st.set_page_config(
        page_title="AI Chatbot",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    try:
        config, engine = _load_engine_and_config()
    except ChatbotError as exc:
        st.error(f"Startup error: {exc}")
        st.stop()

    allow_llm = _render_sidebar(config, engine)

    header_col, action_col = st.columns([5, 1])
    with header_col:
        st.title(config.app_name)
        st.caption(
            "TF-IDF + scikit-learn intent classification with optional LLM fallback and session history."
        )
    with action_col:
        st.write("")
        if st.session_state.messages and st.button("Clear", key="main_clear", use_container_width=True):
            _clear_chat()
            st.rerun()

    if st.session_state.pending_prompt:
        queued = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        _handle_user_turn(queued, engine, allow_llm)

    if not st.session_state.messages:
        st.info(
            "Start chatting below, or click a suggested prompt to test local TF-IDF intent routing."
        )
        cols = st.columns(3)
        for idx, sample in enumerate(SAMPLE_PROMPTS[:3]):
            with cols[idx]:
                if st.button(sample, key=f"welcome_prompt_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = sample
                    st.rerun()
    else:
        for message in st.session_state.messages:
            with st.chat_message(message.role):
                st.markdown(message.content)
                if message.role == "assistant":
                    st.caption(_format_assistant_caption(message))
                else:
                    st.caption(f"🕒 {format_timestamp_display(message.timestamp)}")

    if user_input := st.chat_input("Type your message here..."):
        _handle_user_turn(user_input, engine, allow_llm)
        st.rerun()


if __name__ == "__main__":
    main()
