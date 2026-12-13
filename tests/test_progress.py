"""Tests for the learner-progress side: weakness, difficulty, spaced review, cards and refusal.

These run on the keyless path only, the same way the app runs at judging time when no
model key is configured.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from viva import ingest, tutor  # noqa: E402
from viva.embed import Embedder  # noqa: E402

SAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample", "photosynthesis-notes.txt")


def build():
    embedder = Embedder()
    material = ingest.build_material([open(SAMPLE).read()], embedder, title="Photosynthesis notes")
    return material, tutor.Tutor(material, embedder)


def record(session, topic_id, score):
    """Pretend the learner answered a question on this topic with this score."""
    session.attempts.append(tutor.Attempt(question_id=f"t{topic_id}-{score}", topic_id=topic_id,
                                          score=score, at=time.time(), kind="explain"))


def test_untried_topic_is_due_straight_away():
    material, session = build()
    assert session.due_now(material.topics[0].id) is True


def test_a_good_answer_pushes_the_topic_three_days_out():
    material, session = build()
    topic_id = material.topics[0].id
    record(session, topic_id, 90)
    assert session.due_now(topic_id) is False
    hours = (session.due_at(topic_id) - time.time()) / 3600
    assert 71 < hours <= 72


def test_a_weak_answer_brings_the_topic_back_inside_the_hour():
    material, session = build()
    topic_id = material.topics[0].id
    record(session, topic_id, 20)
    assert session.due_now(topic_id) is False
    minutes = (session.due_at(topic_id) - time.time()) / 60
    assert 0 < minutes <= 20


def test_weakness_ranks_the_weak_topic_first_and_recent_answers_count_more():
    material, session = build()
    weak_id = material.topics[0].id
    strong_id = material.topics[1].id
    record(session, strong_id, 95)
    record(session, weak_id, 10)
    rows = session.weakness()
    assert rows[0]["topic_id"] == weak_id
    assert rows[0]["weakness"] > rows[-1]["weakness"]
    # A recent low score should drag the weighted average below the plain mean.
    record(session, strong_id, 20)
    row = next(r for r in session.weakness() if r["topic_id"] == strong_id)
    assert row["average"] == 57.5
    assert row["weakness"] > 42.5


def test_difficulty_follows_the_recent_scores():
    material, session = build()
    topic_id = material.topics[0].id
    assert session.level(topic_id) == "normal"
    record(session, topic_id, 90)
    record(session, topic_id, 88)
    assert session.level(topic_id) == "hard"
    session.attempts.clear()
    record(session, topic_id, 20)
    record(session, topic_id, 30)
    assert session.level(topic_id) == "easy"


def test_flashcards_have_one_front_each_and_carry_the_source_sentence():
    material, session = build()
    cards = session.flashcards()
    assert len(cards) >= len(material.topics)
    fronts = [card["front"].lower() for card in cards]
    assert len(fronts) == len(set(fronts))
    for card in cards:
        assert card["back"]
        assert card["page"] >= 1
        assert card["topic"]
        assert card["kind"]


def test_a_question_outside_the_material_is_refused_not_answered():
    material, session = build()
    result = session.ask("Who won the football world cup in 1998?")
    assert result.answered is False
    assert "not in your material" in result.text
    assert result.nearest_topic
    assert result.quote


def test_a_question_inside_the_material_is_answered_from_it():
    material, session = build()
    result = session.ask("Where does photosynthesis happen?")
    assert result.answered is True
    assert result.quote
    assert result.page >= 1


def test_a_pdf_that_gave_back_no_text_is_recognised_as_a_scan():
    from viva import ingest

    # What a scanned page actually extracts to: nothing, or a stray character.
    assert ingest.looks_scanned(["", " "]) is True
    assert ingest.looks_scanned(["\n\n1\n"]) is True
    # A real text page yields thousands of characters and must not be mistaken for a scan.
    real = ingest.extract_pdf(open(os.path.join(os.path.dirname(SAMPLE), "photosynthesis-notes.pdf"), "rb").read())[0]
    assert ingest.text_yield(real) > 1000
    assert ingest.looks_scanned(real) is False
