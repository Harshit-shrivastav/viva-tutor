"""Tests for the path that runs without any API key."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from viva import ingest, marking, questions, tutor  # noqa: E402
from viva.embed import Embedder  # noqa: E402
from viva.terms import TermIndex  # noqa: E402

SAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample", "photosynthesis-notes.txt")


def build():
    embedder = Embedder()
    text = open(SAMPLE).read()
    material = ingest.build_material([text], embedder, title="Photosynthesis notes")
    return embedder, material, tutor.Tutor(material, embedder)


def test_topics_come_from_headings():
    _, material, _ = build()
    titles = [t.title.lower() for t in material.topics]
    assert len(material.topics) >= 4
    assert any("calvin" in t for t in titles)
    assert any("chloroplast" in t for t in titles)


def test_every_question_cites_a_real_passage():
    _, material, session = build()
    for topic in material.topics:
        for question in session.questions_for(topic.id):
            assert question.prompt
            assert question.ref_ids
            for sid in question.ref_ids:
                assert 0 <= sid < len(material.sentences)
            assert question.kind in questions.KINDS


def test_spot_question_mutates_the_material():
    _, material, session = build()
    spots = [q for t in material.topics for q in session.questions_for(t.id) if q.kind == "spot"]
    assert spots, "expected at least one spot-the-mistake question"
    for question in spots:
        assert question.wrong_term
        assert question.wrong_term not in material.sentence(question.ref_ids[0]).text


def test_good_answer_scores_above_bad_answer():
    embedder, material, session = build()
    candidates = [q for t in material.topics for q in session.questions_for(t.id) if q.kind == "why"]
    question = next(q for q in candidates if "light reactions" in material.topic(q.topic_id).title.lower())
    good = marking.mark(question, "Because the light reactions produce NADPH, a carrier that delivers high-energy "
                                  "electrons to the next stage of photosynthesis.", material, session.emb, embedder)
    bad = marking.mark(question, "Because plants need to breathe at night like animals do.", material,
                       session.emb, embedder)
    assert good.score >= 70
    assert bad.score < 40
    assert good.quote and good.page >= 1


def test_marking_always_quotes_the_material():
    embedder, material, session = build()
    question = session.questions_for(1)[0]
    grade = marking.mark(question, "no idea", material, session.emb, embedder)
    texts = {s.text for s in material.sentences}
    assert grade.quote in texts
    assert grade.page >= 1


def test_out_of_scope_question_is_refused():
    embedder, material, session = build()
    result = marking.ask("Who won the football world cup in 1998?", material, session.emb, embedder)
    assert result.answered is False
    assert result.quote


def test_in_scope_question_is_answered_with_a_quote():
    embedder, material, session = build()
    result = marking.ask("What does rubisco do in the Calvin cycle?", material, session.emb, embedder)
    assert result.answered is True
    assert "rubisco" in result.quote.lower() or "calvin" in result.quote.lower()


def test_weak_topics_move_after_bad_answers():
    _, material, session = build()
    question = session.questions_for(2)[0]
    before = {row["topic_id"]: row["weakness"] for row in session.weakness()}
    for _ in range(2):
        session.submit(question, "I do not remember this part at all.")
    after = {row["topic_id"]: row["weakness"] for row in session.weakness()}
    assert after[question.topic_id] > before[question.topic_id]
    assert session.weakness()[0]["topic_id"] == question.topic_id


def test_practise_weak_topics_queues_that_topic():
    _, material, session = build()
    question = session.questions_for(3)[0]
    session.submit(question, "wrong")
    session.queue_topic(question.topic_id, count=2)
    assert session.queue
    assert all(q.topic_id == question.topic_id for q in session.queue)


def test_terms_skip_sentence_starting_words():
    _, material, _ = build()
    index = TermIndex(material)
    terms = index.terms_for(material.sentences[1].text)
    first_word = material.sentences[1].text.split()[0]
    assert all(term.lower() != first_word.lower() for term in terms)


def test_pdf_roundtrip_keeps_pages():
    path = os.path.join(os.path.dirname(SAMPLE), "photosynthesis-notes.pdf")
    if not os.path.exists(path):
        return
    pages, _ = ingest.extract_pdf(open(path, "rb").read())
    assert len(pages) >= 1
    embedder = Embedder()
    material = ingest.build_material(pages, embedder)
    assert len(material.sentences) > 10
    assert material.topics[-1].page >= material.topics[0].page


def test_difficulty_adapts_to_scores():
    _, material, session = build()
    question = session.next_question()
    assert session.level(question.topic_id) == "normal"
    for _ in range(3):
        session.submit(question, "photosynthesis light energy sugar chloroplast thylakoid stroma")
    assert session.level(question.topic_id) == "hard"
    other = tutor.Tutor(material, session.embedder)
    q2 = other.next_question()
    for _ in range(2):
        other.submit(q2, "no idea")
    assert other.level(q2.topic_id) == "easy"


def test_spaced_repetition_schedule():
    _, material, session = build()
    question = session.next_question()
    assert session.due_now(question.topic_id) is True
    session.submit(question, "photosynthesis light energy sugar chloroplast thylakoid stroma")
    assert session.due_now(question.topic_id) is False
    assert session.due_at(question.topic_id) > 0


def test_due_flags_and_weak_first_order():
    _, material, session = build()
    question = session.next_question()
    session.submit(question, "no idea at all")
    rows = session.weakness()
    assert rows[0]["topic_id"] == question.topic_id
    assert rows[0]["due_now"] is False
    assert any(row["due_now"] for row in rows)


def test_empty_and_tiny_material_do_not_raise():
    embedder = Embedder()
    for pages in ([""], ["   \n\n  "], ["1 2 3 4 5"], ["Model A B C D"]):
        material = ingest.build_material(pages, embedder)
        session = tutor.Tutor(material, embedder)
        assert session.next_question() is None
        assert session.flashcards() == []
        result = session.ask("anything at all")
        assert result.answered is False


def test_single_sentence_material_still_builds_a_topic():
    embedder = Embedder()
    material = ingest.build_material(
        ["Mitochondria produce ATP through oxidative phosphorylation in the inner membrane."], embedder)
    assert len(material.sentences) == 1
    assert len(material.topics) == 1
