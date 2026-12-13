"""Smoke tests for the Streamlit page itself.

The library tests in the other files prove the pieces work. These prove the page a judge
opens still renders and still gets from the sample document to a question, so a broken
widget or an exception on first paint fails the suite instead of the demo.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("streamlit.testing.v1")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def run():
    return AppTest.from_file(APP, default_timeout=180).run()


def test_the_page_renders_without_an_exception():
    at = run()
    assert not at.exception
    text = " ".join((block.value or "") for block in at.markdown)
    assert "Viva" in text


def test_the_sample_document_gets_from_click_to_a_question():
    at = run()
    at.radio[0].set_value("Sample notes").run()
    build = next(button for button in at.button if button.label == "Build my tutor")
    build.click().run()
    assert not at.exception
    text = " ".join((block.value or "") for block in at.markdown)
    assert "passages" in text
    assert "In your own words" in text
    assert at.text_area, "expected an answer box once a question is on screen"


def test_a_page_that_cannot_be_fetched_gets_a_message_not_a_traceback():
    at = run()
    at.radio[0].set_value("Web page").run()
    at.text_input[0].set_value("https://definitely-not-a-real-host.invalid/page").run()
    build = next(button for button in at.button if button.label == "Build my tutor")
    build.click().run()
    assert not at.exception
    messages = " ".join(error.value for error in at.error)
    assert "could not be fetched" in messages
