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


def _built_session():
    at = run()
    at.radio[0].set_value("Sample notes").run()
    next(button for button in at.button if button.label == "Build my tutor").click().run()
    return at


def test_practise_what_is_due_moves_to_practice_when_topics_are_due():
    at = _built_session()
    at.radio(key="page").set_value("Weak topics").run()
    next(button for button in at.button if button.label == "Practise what is due").click().run()
    assert not at.exception
    assert at.radio(key="page").value == "Practice"


def test_practise_what_is_due_says_so_when_nothing_is_due():
    import time as _time

    from viva import tutor as _tutor

    at = _built_session()
    session = at.session_state["tutor"]
    for topic in session.material.topics:
        session.attempts.append(_tutor.Attempt(question_id=f"q{topic.id}", topic_id=topic.id,
                                               score=95, at=_time.time(), kind="explain"))
    at.run()
    at.radio(key="page").set_value("Weak topics").run()
    next(button for button in at.button if button.label == "Practise what is due").click().run()
    assert not at.exception
    assert any("Nothing is due yet" in info.value for info in at.info)


def test_marking_a_blank_answer_warns_instead_of_scoring_zero():
    at = _built_session()
    next(button for button in at.button if button.label == "Mark my answer").click().run()
    assert not at.exception
    assert any("Write an answer first" in warning.value for warning in at.warning)
    assert at.session_state["tutor"].attempts == []
