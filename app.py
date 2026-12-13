"""Viva: turn your own notes into a tutor that checks real understanding."""
from __future__ import annotations

import os
import time

import numpy as np
import streamlit as st

from viva import embed, ingest, llm, tutor
from viva.questions import KINDS

CLIP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "clips")
CLIP_TOPICS = [
    ("light-reactions", ("light reaction", "light reactions")),
    ("calvin-cycle", ("calvin", "dark reaction")),
    ("chloroplast", ("chloroplast", "where it happens")),
]

SAMPLE_TEXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample", "photosynthesis-notes.txt")
SAMPLE_PDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample", "photosynthesis-notes.pdf")

KIND_LABEL = {
    "explain": "Explain in your own words",
    "why": "Reasoning",
    "whatif": "What if",
    "short": "Definition",
    "spot": "Spot the mistake",
    "compare": "Connect two ideas",
}

st.set_page_config(page_title="Viva", page_icon="📖", layout="wide")


@st.cache_resource(show_spinner=False)
def get_embedder():
    return embed.Embedder()


def clip_for(topic_title: str):
    """A pre-rendered explainer for this topic, or None. Never raises."""
    try:
        low = (topic_title or "").lower()
        for name, keys in CLIP_TOPICS:
            if any(key in low for key in keys):
                path = os.path.join(CLIP_DIR, name + ".mp4")
                return path if os.path.exists(path) else None
    except Exception:
        return None
    return None


def _model_badge() -> str:
    state = llm.status()
    if state["on"]:
        return f"Model layer on ({state['model']})"
    return "Model layer off, running on local embeddings only"


def _build(kind: str, payload, lang: str):
    embedder = get_embedder()
    started = time.time()
    if kind == "sample":
        if os.path.exists(SAMPLE_PDF):
            pages, title = ingest.extract_pdf(open(SAMPLE_PDF, "rb").read())
            source = "sample/photosynthesis-notes.pdf"
        else:
            pages, title = [open(SAMPLE_TEXT).read()], "Photosynthesis notes"
            source = "sample/photosynthesis-notes.txt"
    elif kind == "pdf":
        try:
            pages, title = ingest.extract_pdf(payload)
        except Exception:
            st.session_state["build_error"] = (
                "That PDF could not be opened. It may be damaged or password-protected: export it "
                "again, or paste the text instead.")
            return None
        source = "uploaded PDF"
    elif kind == "url":
        try:
            pages, title = [ingest.extract_url(payload)], payload
        except Exception:
            st.session_state["build_error"] = (
                "That page could not be fetched. The site may have refused the request or timed out: "
                "paste the text instead, or try another link.")
            return None
        source = payload
    else:
        pages, title = [payload], "Pasted notes"
        source = "pasted text"
    material = ingest.build_material(pages, embedder, title=title, source=source)
    if not material.sentences:
        if kind == "pdf" and ingest.looks_scanned(pages):
            st.session_state["build_error"] = (
                "That PDF has almost no selectable text, which usually means it is a scan or a photo "
                "of notes. Viva reads text, not images: paste the text, or upload a PDF exported from "
                "the document itself.")
        else:
            st.session_state["build_error"] = (
                "I could not read any text from that. Try a text-based PDF or paste the text.")
        return None
    material.lang = ingest.detect_language(" ".join(s.text for s in material.sentences[:60]))
    session = tutor.Tutor(material, embedder, lang=lang)
    st.session_state["tutor"] = session
    st.session_state["built_in"] = round(time.time() - started, 1)
    st.session_state["current_q"] = None
    st.session_state["last_grade"] = None
    st.session_state["ask_result"] = None
    return session


def _reset():
    for key in ("tutor", "current_q", "last_grade", "ask_result", "built_in"):
        st.session_state.pop(key, None)


def sidebar():
    with st.sidebar:
        st.markdown("## 📖 Viva")
        st.caption("A tutor built only on your material.")
        choice = st.radio("Where is your material?", ["Sample notes", "Upload a PDF", "Paste text", "Web page"],
                          label_visibility="collapsed")
        payload = None
        kind = "sample"
        if choice == "Upload a PDF":
            kind = "pdf"
            upload = st.file_uploader("A PDF, up to 20 pages is plenty", type=["pdf"])
            payload = upload.getvalue() if upload else None
        elif choice == "Paste text":
            kind = "text"
            payload = st.text_area("Paste your notes", height=180, placeholder="Paste a chapter, a lecture summary, anything you are studying.")
        elif choice == "Web page":
            kind = "url"
            payload = st.text_input("Page URL", placeholder="https://")

        lang_label = st.selectbox("Questions and feedback in", ["English", "हिंदी (Hindi)"])
        lang = "hi" if lang_label.startswith("हिं") else "en"
        if st.button("Build my tutor", type="primary", use_container_width=True):
            if payload:
                with st.spinner("Reading your material and finding topics..."):
                    session = _build(kind, payload, lang)
                if session is None:
                    st.error(st.session_state.get("build_error")
                             or "I could not read any text from that. Try a text-based PDF or paste the text.")
            elif kind == "sample":
                with st.spinner("Reading the sample notes..."):
                    _build("sample", None, lang)
            else:
                st.warning("Add your material first.")
        if st.session_state.get("tutor"):
            if st.button("Delete my material", use_container_width=True):
                _reset()
                st.rerun()
        st.divider()
        st.link_button("Watch the 63 second demo",
                       "https://cdn.jsdelivr.net/gh/Harshit-shrivastav/viva-tutor@main/static/viva-demo.mp4",
                       use_container_width=True)
        st.caption(_model_badge())
        if lang == "hi" and not llm.status()["on"]:
            st.caption("Hindi questions are template-built while the model layer is off, so key terms stay in the material's language.")
        st.caption("Nothing you upload is written to disk, and it leaves with your session.")


def landing():
    st.title("Turn your notes into a tutor that checks real understanding")
    st.markdown(
        "Re-reading feels like learning. Being asked questions is what actually makes it stick. "
        "Viva reads your own PDF or notes, finds the topics in it, asks you questions that need an explanation "
        "rather than a keyword, marks your answer against the exact passage, and keeps coming back to the "
        "topics you are weak at."
    )
    col1, col2, col3 = st.columns(3)
    col1.markdown("**1. Add your material**\n\nA PDF, pasted notes or a web page.")
    col2.markdown("**2. Answer questions**\n\nExplain, reason, spot the mistake, say what would happen if.")
    col3.markdown("**3. Come back to what is weak**\n\nA score, the missing points, the page it came from, "
                  "and a schedule for when each topic returns.")
    st.info("Start with **Sample notes** in the sidebar to see it work on photosynthesis notes, or upload your own PDF.")
    with st.expander("How it works, and what it will not do"):
        st.markdown(
            "- Every question is generated from passages in your material and carries the passage it came from.\n"
            "- Marking compares your answer with the relevant passages and the key terms they contain; the model "
            "layer, when it is on, only ever sees those passages.\n"
            "- Questions get harder on topics you are scoring well on, and easier on topics you are struggling with.\n"
            "- A topic you score well on comes back in three days, a weak one in twenty minutes, and the weak-topics "
            "view shows what is due.\n"
            "- Topics that have a short animated explainer show it next to the question; the rest show the passage.\n"
            "- Every question can be downloaded as a flashcard for Anki, with the sentence and page on the back.\n"
            "- If you ask something your material does not cover, it says so instead of answering from general knowledge.\n"
            "- The outlier here is honesty over fluency: a wrong answer gets the passage that shows the right one."
        )


def topic_chips(session):
    material = session.material
    cols = st.columns(min(4, max(1, len(material.topics))))
    for index, topic in enumerate(material.topics[:8]):
        cols[index % len(cols)].markdown(f"**{topic.title}**  \n<span style='color:#888'>page {topic.page} · {len(topic.sentence_ids)} passages</span>",
                                         unsafe_allow_html=True)


def render_question(session, key_prefix: str = "main"):
    question = st.session_state.get("current_q")
    if question is None:
        question = session.next_question()
        st.session_state["current_q"] = question
        st.session_state["last_grade"] = None
    if question is None:
        st.warning("This material is too short or too plain to build questions from. "
                   "Add a page or two, or use Ask your material instead.")
        return
    topic = session.material.topic(question.topic_id)
    st.markdown(f"<span style='background:#eef2ff;color:#3730a3;padding:2px 8px;border-radius:10px;font-size:0.8rem'>"
                f"{KIND_LABEL.get(question.kind, question.kind)}</span> "
                f"<span style='color:#888;font-size:0.85rem'>{topic.title} · page {topic.page} · "
                f"{'model' if question.source == 'model' else 'template'} question</span>", unsafe_allow_html=True)
    level = session.level(question.topic_id)
    if level != "normal":
        note = ("harder questions here, you are scoring well" if level == "hard"
                else "easier questions here while you rebuild this topic")
        st.caption(f"Difficulty: {note}.")
    st.markdown(f"### {question.prompt}")
    clip = clip_for(topic.title)
    if clip:
        with st.expander("Watch a 20 second explainer for this topic", expanded=False):
            st.video(clip)
    answer = st.text_area("Your answer", key=f"{key_prefix}-answer-{question.id}", height=130,
                          placeholder="Write it in your own words, a couple of sentences is enough.")
    col1, col2 = st.columns([1, 4])
    if col1.button("Mark my answer", type="primary", key=f"{key_prefix}-mark-{question.id}"):
        if not answer.strip():
            st.warning("Write an answer first. Even one sentence is enough to mark, and a blank one "
                       "would only count against this topic.")
        else:
            with st.spinner("Marking against your material..."):
                grade = session.submit(question, answer)
            st.session_state["last_grade"] = grade
    if col2.button("Next question", key=f"{key_prefix}-next-{question.id}"):
        st.session_state["current_q"] = None
        st.session_state["last_grade"] = None
        st.rerun()

    grade = st.session_state.get("last_grade")
    if grade:
        colour = "#16a34a" if grade.score >= 70 else ("#d97706" if grade.score >= 40 else "#dc2626")
        st.markdown(f"<div style='border-left:5px solid {colour};padding:8px 14px;background:#fafafa'>"
                    f"<span style='font-size:1.6rem;font-weight:700;color:{colour}'>{grade.score}</span>"
                    f"<span style='color:#555'> / 100 · {grade.verdict}</span><br>"
                    f"<span style='color:#333'>{grade.feedback}</span></div>", unsafe_allow_html=True)
        if grade.right:
            st.markdown("**You covered:** " + ", ".join(grade.right))
        if grade.missing:
            st.markdown("**Still missing:** " + ", ".join(grade.missing))
        with st.expander(f"Where this comes from: page {grade.page}", expanded=True):
            st.markdown(f"> {grade.quote}")
        st.caption(f"Marked with {'the model layer' if grade.source == 'model' else 'local embeddings'}.")


def practice_page(session):
    left, right = st.columns([2, 1])
    with left:
        render_question(session)
    with right:
        attempts = session.attempts
        if attempts:
            scores = [a.score for a in attempts]
            st.metric("Answered", len(scores))
            st.metric("Average score", round(float(np.mean(scores)), 1))
            st.metric("Best", max(scores))
        else:
            st.info("Your score appears here after your first answer.")
        if len(attempts) >= 2:
            st.caption("Your scores so far")
            st.line_chart([{"answer": i + 1, "score": a.score} for i, a in enumerate(attempts)],
                          x="answer", y="score", height=140)
        weak = [row for row in session.weakness() if row["attempts"]][:3]
        if weak:
            st.markdown("**Weakest right now**")
            for row in weak:
                st.markdown(f"- {row['topic']} ({row['average']}/100)")


def _practise(session, topic_ids):
    """Queue these topics and move to Practice. Runs as a widget callback.

    Setting the page here rather than inside the page body matters: the View radio with
    key "page" is already instantiated by the time the buttons are drawn, and Streamlit
    refuses that write from the script body.
    """
    if not topic_ids:
        st.session_state["due_empty"] = True
        return
    st.session_state["due_empty"] = False
    for topic_id in topic_ids:
        session.queue_topic(topic_id, count=2)
    st.session_state["current_q"] = None
    st.session_state["last_grade"] = None
    st.session_state["page"] = "Practice"


def weak_page(session):
    st.subheader("Weak topics")
    rows = session.weakness()
    chart_rows = [{"topic": row["topic"], "weakness": row["weakness"]} for row in rows]
    st.bar_chart(chart_rows, x="topic", y="weakness", height=280)
    st.caption("Weakness is 100 minus your weighted average score on that topic, with recent answers counting more. "
               "Topics you have not tried sit at 50.")
    for row in rows:
        due = "due now" if row["due_now"] else f"back in {row['due_in_hours']:.0f}h"
        if row["attempts"]:
            st.markdown(f"- **{row['topic']}** · {row['attempts']} answered · average {row['average']}/100 · "
                        f"{due} · page {row['page']}")
        else:
            st.markdown(f"- {row['topic']} · not tried yet · page {row['page']}")
    st.caption("Spaced repetition: a topic you score well on comes back in three days, a middling one tomorrow, "
               "a weak one in twenty minutes. Scheduling lasts for this session.")
    col_a, col_b = st.columns(2)
    due = [row for row in rows if row["due_now"]]
    col_a.button("Practise my weak topics", type="primary", on_click=_practise,
                 args=(session, [row["topic_id"] for row in rows[:3]]))
    col_b.button("Practise what is due", on_click=_practise,
                 args=(session, [row["topic_id"] for row in due[:3]]))
    if st.session_state.get("due_empty"):
        soonest = min((row for row in rows if row["attempts"]),
                      key=lambda row: row["due_in_hours"], default=None)
        if soonest:
            st.info(f"Nothing is due yet. **{soonest['topic']}** comes back in about "
                    f"{soonest['due_in_hours']:.0f} hours. Use **Practise my weak topics** to work on it now.")
        else:
            st.info("Nothing is due yet. Answer a few questions and topics will start coming back on a schedule.")


def ask_page(session):
    st.subheader("Ask your material")
    query = st.text_input("A question about your material", placeholder="Why does the rate level off in bright light?")
    if st.button("Ask", type="primary") and query:
        with st.spinner("Looking through your material..."):
            st.session_state["ask_result"] = session.ask(query)
    result = st.session_state.get("ask_result")
    if result:
        if result.answered:
            st.success(result.text)
            with st.expander(f"Source: page {result.page}", expanded=True):
                st.markdown(f"> {result.quote}")
        else:
            st.warning(result.text)
            with st.expander("Closest passage in your material", expanded=True):
                st.markdown(f"> {result.quote}  \n\nPage {result.page} · topic: {result.nearest_topic}")
        st.caption(f"Answered from {'the model layer over your passages' if result.source == 'model' else 'your passages directly'}.")


def sources_page(session):
    st.subheader("What Viva read")
    material = session.material
    st.caption(f"{len(material.topics)} topics, {len(material.sentences)} passages, source: {material.source}")
    for topic in material.topics:
        with st.expander(f"{topic.title} · page {topic.page} · {len(topic.sentence_ids)} passages"):
            clip = clip_for(topic.title)
            if clip:
                st.video(clip)
            for sid in topic.sentence_ids[:12]:
                st.markdown(f"- {material.sentence(sid).text}")
    cards = session.flashcards()
    if cards:
        import csv
        import io

        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["front", "back", "topic", "page", "kind"])
        for card in cards:
            writer.writerow([card["front"], f"{card['back']} (page {card['page']})", card["topic"],
                             card["page"], card["kind"]])
        st.download_button("Download these as flashcards (CSV, opens in Anki)",
                           data=buffer.getvalue().encode("utf-8"),
                           file_name="viva-flashcards.csv", mime="text/csv")
        st.caption(f"{len(cards)} cards, each answer carrying the sentence and page it came from.")
    if st.button("Delete my material"):
        _reset()
        st.rerun()


def main():
    sidebar()
    session = st.session_state.get("tutor")
    if not session:
        landing()
        return
    material = session.material
    if len(material.sentences) < 6:
        st.info("This material is short, so the questions will be limited. A few pages gives much better results.")
    st.markdown(f"### {material.title}")
    st.caption(f"{len(material.topics)} topics · {len(material.sentences)} passages · built in "
               f"{st.session_state.get('built_in', 0)}s · source: {material.source}")
    topic_chips(session)
    st.divider()
    page = st.radio("View", ["Practice", "Weak topics", "Ask your material", "Sources"],
                    horizontal=True, key="page", label_visibility="collapsed")
    if page == "Practice":
        practice_page(session)
    elif page == "Weak topics":
        weak_page(session)
    elif page == "Ask your material":
        ask_page(session)
    else:
        sources_page(session)


if __name__ == "__main__":
    main()
