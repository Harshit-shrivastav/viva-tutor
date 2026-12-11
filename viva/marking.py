"""Marking free-text answers, and answering free questions, grounded in the material.

Two paths, same contract: the embedding path always works and always cites a real
passage; the model path adds wording and insight but may only cite passages that
were handed to it, and anything it returns is checked before it is shown.
"""
from __future__ import annotations

import re

import numpy as np

from . import llm
from .questions import keyphrases
from .schema import AskResult, Grade, Material, Question

FEEDBACK = {
    "en": {
        "correct": "That covers the main idea. The material puts it this way: \u201c{quote}\u201d (page {page}).",
        "partial": "You have part of it: {right}. What is still missing: {missing}. The material says: \u201c{quote}\u201d (page {page}).",
        "wrong": "This does not match the material yet. The relevant passage is: \u201c{quote}\u201d (page {page}).",
        "nothing": "There is no answer to mark yet.",
    },
    "hi": {
        "correct": "यह मुख्य विचार को कवर करता है। सामग्री में यह इस तरह है: \u201c{quote}\u201d (पेज {page})।",
        "partial": "आपने कुछ हिस्सा सही लिखा: {right}। जो छूट गया: {missing}। सामग्री कहती है: \u201c{quote}\u201d (पेज {page})।",
        "wrong": "यह अभी सामग्री से मेल नहीं खाता। संबंधित अंश यह है: \u201c{quote}\u201d (पेज {page})।",
        "nothing": "अभी मूल्यांकन के लिए कोई उत्तर नहीं है।",
    },
}

VERDICTS = {"en": ("Correct", "Partly right", "Not quite"), "hi": ("सही", "आंशिक सही", "अभी नहीं")}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def _mentions(answer: str, term: str) -> bool:
    answer_low = _norm(answer)
    term_low = _norm(term)
    if not term_low:
        return False
    if term_low in answer_low:
        return True
    words = [w for w in re.findall(r"[\w\u0900-\u097F]+", term_low) if len(w) > 3]
    return bool(words) and all(word in answer_low for word in words)


def _verdict(score: int, lang: str) -> str:
    labels = VERDICTS.get(lang, VERDICTS["en"])
    if score >= 70:
        return labels[0]
    if score >= 40:
        return labels[1]
    return labels[2]


def _scaled(similarity: float) -> float:
    return float(np.clip((similarity - 0.22) / 0.55, 0.0, 1.0))


def mark(question: Question, answer: str, material: Material, emb: np.ndarray, embedder, lang: str = "en",
         use_model: bool = True, index=None) -> Grade:
    refs = [material.sentence(sid) for sid in question.ref_ids if sid < len(material.sentences)]
    if not refs:
        refs = [material.sentence(material.topic(question.topic_id).sentence_ids[0])]
    quote_sentence = refs[0]
    if not answer or len(answer.strip()) < 3:
        text = FEEDBACK.get(lang, FEEDBACK["en"])["nothing"]
        return Grade(score=0, verdict=_verdict(0, lang), right=[], missing=[], quote=quote_sentence.text,
                     page=quote_sentence.page, feedback=text, source="empty")

    answer_vec = embedder.encode([answer])[0]
    topic_ids = material.topic(question.topic_id).sentence_ids
    question_vec = embedder.encode([question.prompt])[0]
    topic_sims = emb[topic_ids] @ question_vec
    near_ids = [topic_ids[i] for i in np.argsort(-topic_sims)[:3]]
    evidence = [s.id for s in refs] + [sid for sid in near_ids if sid not in [s.id for s in refs]]
    sims = emb[evidence] @ answer_vec
    best_pos = int(np.argmax(sims))
    best_sim = float(sims[best_pos])
    quote_sentence = material.sentence(evidence[best_pos])
    refs = [material.sentence(sid) for sid in evidence]

    if question.terms:
        terms = question.terms
    elif index is not None:
        terms = index.terms_for(" ".join(s.text for s in refs), limit=4)
    else:
        terms = keyphrases(" ".join(s.text for s in refs), limit=4)
    right = [t for t in terms if _mentions(answer, t)]
    missing = [t for t in terms if t not in right]

    similarity_part = _scaled(best_sim)
    coverage = len(right) / len(terms) if terms else similarity_part
    score = 100 * (0.5 * similarity_part + 0.5 * coverage)
    if question.kind == "spot":
        flagged = _mentions(answer, question.wrong_term) if question.wrong_term else False
        corrected = any(_mentions(answer, t) for t in terms)
        score = 100 * (0.40 * similarity_part + 0.30 * (1.0 if corrected else 0.0) + 0.30 * (1.0 if flagged else 0.0))
    score = int(round(float(np.clip(score, 0, 100))))

    feedback = _template_feedback(score, right, missing, quote_sentence, lang)
    grade = Grade(score=score, verdict=_verdict(score, lang), right=right, missing=missing,
                  quote=quote_sentence.text, page=quote_sentence.page, feedback=feedback, source="embedding")
    if use_model and llm.available():
        improved = _model_mark(question, answer, refs, lang)
        if improved:
            grade.right = improved.get("right") or grade.right
            grade.missing = improved.get("missing") or grade.missing
            grade.feedback = improved["feedback"]
            grade.score = improved["score"]
            grade.verdict = _verdict(grade.score, lang)
            chosen = improved.get("ref_id")
            if chosen is not None:
                match = [s for s in refs if s.id == chosen]
                if match:
                    grade.quote = match[0].text
                    grade.page = match[0].page
            grade.source = "model"
    return grade


def _template_feedback(score, right, missing, sentence, lang) -> str:
    texts = FEEDBACK.get(lang, FEEDBACK["en"])
    if score >= 70:
        return texts["correct"].format(quote=sentence.text, page=sentence.page)
    if score >= 40:
        return texts["partial"].format(right=", ".join(right) or "-", missing=", ".join(missing) or "-",
                                       quote=sentence.text, page=sentence.page)
    return texts["wrong"].format(quote=sentence.text, page=sentence.page)


def _model_mark(question: Question, answer: str, refs, lang: str):
    language = "Hindi" if lang == "hi" else "English"
    passages = "\n".join(f"[{s.id}] {s.text}" for s in refs)
    system = (
        "You mark a student's answer using only the passages you are given. "
        "Never introduce a fact that is not in the passages, and never mark an answer wrong using outside "
        f"knowledge: if the answer says something the passages do not cover, say the passages do not cover it. "
        f"Write the feedback in {language}, in two short sentences, addressed to the student."
    )
    prompt = (
        f"Question: {question.prompt}\n\n"
        f"Student answer: {answer}\n\n"
        f"Passages that answer the question:\n{passages}\n\n"
        "Return JSON: {\"score\": 0-100, \"right\": [what the answer got right], "
        "\"missing\": [what the answer left out], \"feedback\": \"two sentences\", "
        "\"ref_id\": the id of the single passage that best supports your feedback}"
    )
    data = llm.generate_json(prompt, system=system, temperature=0.2)
    if not data:
        return None
    try:
        score = int(round(float(data.get("score"))))
    except Exception:
        return None
    feedback = str(data.get("feedback", "")).strip()
    if not feedback:
        return None
    ref_id = data.get("ref_id")
    valid_ids = {s.id for s in refs}
    if ref_id is not None:
        try:
            ref_id = int(ref_id)
        except Exception:
            ref_id = None
        if ref_id not in valid_ids:
            ref_id = None
    return {
        "score": max(0, min(100, score)),
        "right": [str(x) for x in (data.get("right") or [])][:6],
        "missing": [str(x) for x in (data.get("missing") or [])][:6],
        "feedback": feedback,
        "ref_id": ref_id,
    }


def ask(query: str, material: Material, emb: np.ndarray, embedder, lang: str = "en",
        threshold: float = 0.32) -> AskResult:
    if not material.sentences:
        return AskResult(answered=False, text="There is no material loaded yet.")
    query_vec = embedder.encode([query])[0]
    sims = emb @ query_vec
    order = np.argsort(-sims)
    best_id = int(order[0])
    best_sim = float(sims[best_id])
    best_sentence = material.sentence(best_id)
    topic = material.topic(best_sentence.topic_id)

    query_words = {w for w in re.findall(r"[a-z\u0900-\u097F]{4,}", query.lower())}
    passage_words = {w for w in re.findall(r"[a-z\u0900-\u097F]{4,}", best_sentence.text.lower())}
    overlap = len(query_words & passage_words)
    in_scope = best_sim >= threshold or (best_sim >= 0.26 and overlap >= 2)

    if not in_scope:
        if lang == "hi":
            text = ("यह आपकी सामग्री में नहीं है, इसलिए मैं इसका उत्तर नहीं दूँगा। "
                    "आपकी सामग्री में ये विषय हैं: {topics}। सबसे नज़दीकी अंश: \u201c{quote}\u201d (पेज {page})।")
        else:
            text = ("That is not in your material, so I will not answer it from outside. "
                    "Your material covers: {topics}. The closest passage is: \u201c{quote}\u201d (page {page}).")
        topics = "; ".join(t.title for t in material.topics[:6])
        return AskResult(answered=False, text=text.format(topics=topics, quote=best_sentence.text, page=best_sentence.page),
                         quote=best_sentence.text, page=best_sentence.page, nearest_topic=topic.title)

    top_ids = [int(i) for i in order[:3]]
    passages = "\n".join(f"[{i}] {material.sentence(i).text}" for i in top_ids)
    if llm.available():
        language = "Hindi" if lang == "hi" else "English"
        system = (
            "You answer a student's question using only the numbered passages from their own material. "
            "If the passages do not answer it, reply exactly NOT_COVERED. Never add outside facts. "
            f"Answer in {language}, in at most three sentences, and end with the passage ids you used in square brackets."
        )
        prompt = f"Question: {query}\n\nPassages:\n{passages}\n\nAnswer using only these passages."
        answer = llm.generate(prompt, system=system, temperature=0.2, max_tokens=400)
        if answer:
            if "NOT_COVERED" in answer:
                topics = "; ".join(t.title for t in material.topics[:6])
                text = ("That is not in your material, so I will not answer it from outside. "
                        f"Your material covers: {topics}.")
                return AskResult(answered=False, text=text, quote=best_sentence.text, page=best_sentence.page,
                                 nearest_topic=topic.title, source="model")
            cited = [int(x) for x in re.findall(r"\[(\d+)\]", answer) if int(x) in top_ids]
            if cited:
                quote_sentence = material.sentence(cited[0])
            else:
                quote_sentence = best_sentence
            return AskResult(answered=True, text=answer, quote=quote_sentence.text, page=quote_sentence.page,
                             topic=topic.title, source="model")
    lead = "आपकी सामग्री के अनुसार: " if lang == "hi" else "According to your material: "
    text = lead + best_sentence.text
    return AskResult(answered=True, text=text, quote=best_sentence.text, page=best_sentence.page,
                     topic=topic.title, source="retrieval")
