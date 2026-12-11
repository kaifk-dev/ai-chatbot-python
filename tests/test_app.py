"""UI smoke tests for the Streamlit application using AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_streamlit_app_chat_and_clear_flow() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception

    # Send a known intent message through chat_input
    at.chat_input[0].set_value("hello").run()
    assert not at.exception
    assert len(at.chat_message) == 2
    captions = [cap.value for cap in at.caption]
    assert any("NLP Intent: `greeting`" in cap for cap in captions)

    # Clear chat via sidebar button
    clear_buttons = [btn for btn in at.sidebar.button if btn.label == "Clear Chat"]
    assert clear_buttons
    clear_buttons[0].click().run()
    assert not at.exception
    assert len(at.chat_message) == 0


def test_streamlit_app_quick_prompt_button() -> None:
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception

    sample_buttons = [btn for btn in at.sidebar.button if btn.label == "Explain your architecture"]
    assert sample_buttons
    sample_buttons[0].click().run()
    assert not at.exception
    assert len(at.chat_message) == 2
