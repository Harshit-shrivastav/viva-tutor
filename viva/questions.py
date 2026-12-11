"""Question generation.

Template questions are built from the material's own sentences and always work.
When the model is available it writes the questions instead, in the requested
language, and every one it returns is checked against the passage ids it cites.
"""
from __future__ import annotations

import random
import re

from . import llm
from .schema import Material, Question

KINDS = ("explain", "why", "whatif", "short", "spot", "compare")

CAUSAL = ("because", "since", "due to", "as a result", "therefore", "thus", "leads to",
          "results in", "causes", "so that", "which means", "hence", "gives rise to")
DEFINITIONAL = (" is a ", " is an ", " refers to ", " means ", " is defined as ", " are called ",
                " is called ", " consists of ")
CONDITIONAL = (" if ", " when ", " unless ", " once ")

STOP = set("""the a an and or but if then than that this these those with without from into onto about
above after again against all also among any are because been before being between both can could did
does doing down during each few for further had has have having here how its itself just more most
much must not now off once only other our out over own same should some such their them there these
they this those through too under until very was were what when where which while who whom why will
with would you your""".split())

GENERIC = {"light", "water", "energy", "time", "day", "plant", "plants", "process", "material",
           "student", "thing", "way", "part", "place", "example", "green", "red", "blue", "yellow",
           "called", "uses", "means"}

TEMPLATES = {
    "en": {
        "explain": "In your own words, explain {term}.",
        "why": "What reason does the material give for this: \u201c{claim}\u201d",
        "whatif": "Using the material, what would happen if {term} were removed from this process?",
        "short": "What does the material say {term} is?",
        "spot": "Spot the mistake in this statement: \u201c{statement}\u201d Say what is wrong, and what the material actually says.",
        "compare": "How does the material connect {term_a} and {term_b}?",
    },
    "hi": {
        "explain": "अपने शब्दों में समझाइए: {term}।",
        "why": "सामग्री इसका क्या कारण बताती है: \u201c{claim}\u201d",
        "whatif": "सामग्री के अनुसार, यदि {term} इस प्रक्रिया से हट जाए तो क्या होगा?",
        "short": "सामग्री के अनुसार {term} क्या है?",
        "spot": "इस कथन में गलती पहचानिए: \u201c{statement}\u201d बताइए क्या गलत है और सामग्री वास्तव में क्या कहती है।",
        "compare": "सामग्री {term_a} और {term_b} को कैसे जोड़ती है?",
    },
}


def keyphrases(text: str, limit: int = 3) -> list:
    words = re.findall(r"[A-Za-z\u0900-\u097F][A-Za-z\u0900-\u097F\-']+", text)
    candidates = []
    for index, word in enumerate(words):
        low = word.lower()
        if len(word) < 5 or low in STOP or word.isdigit():
            continue
        candidates.append(word)
        if index + 1 < len(words):
            nxt = words[index + 1]
            if len(nxt) >= 5 and nxt.lower() not in STOP:
                candidates.append(f"{word} {nxt}")
    seen, out = set(), []
    for phrase in sorted(candidates, key=len, reverse=True):
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(phrase)
        if len(out) >= limit:
            break
    return out


def _classify(sentence: str) -> str:
    low = sentence.lower()
    if any(cue in low for cue in CAUSAL):
        return "why"
    if any(cue in low for cue in CONDITIONAL):
        return "whatif"
    if any(cue in low for cue in DEFINITIONAL):
        return "short"
    return "explain"


def _claim(sentence: str, max_chars: int = 150) -> str:
    low = sentence.lower()
    cut = len(sentence)
    for cue in CAUSAL:
        pos = low.find(cue)
        if pos > 30:
            cut = min(cut, pos)
    claim = sentence[:cut].strip(" ,;:")
    if len(claim) > max_chars:
        claim = claim[:max_chars].rsplit(" ", 1)[0] + "…"
    return claim


def _usable(sentence: str) -> bool:
    words = sentence.split()
    if not 6 <= len(words) <= 60:
        return False
    if sentence.count("|") > 2 or len(re.findall(r"\d", sentence)) > 0.35 * len(sentence):
        return False
    return True


def template_questions(material: Material, topic_id: int, count: int, lang: str = "en", index=None) -> list:
    topic = material.topic(topic_id)
    templates = TEMPLATES.get(lang, TEMPLATES["en"])
    usable = [sid for sid in topic.sentence_ids if _usable(material.sentence(sid).text)]
    if index is not None:
        ranked = index.best_sentences(usable, limit=max(count * 2, 10))
        usable = ranked + [sid for sid in usable if sid not in ranked]
    sentences = [material.sentence(sid) for sid in usable]
    if not sentences:
        return []
    other_terms = []
    if index is not None:
        pool = [w for w, c in index.word_counts.items() if c >= 2 and " " not in w and w not in GENERIC]
        other_terms = sorted(pool, key=lambda w: -index.word_counts[w])[:40]
    if not other_terms:
        for other in material.topics:
            if other.id == topic_id:
                continue
            for sid in other.sentence_ids[:6]:
                other_terms.extend(keyphrases(material.sentence(sid).text, limit=2))
    rng = random.Random(17 + topic_id)
    questions = []
    used_terms = set()
    kinds_used = {}
    for sentence in sentences:
        if len(questions) >= count:
            break
        terms = index.terms_for(sentence.text) if index is not None else keyphrases(sentence.text)
        terms = [t for t in terms if t.lower() not in GENERIC]
        if not terms:
            continue
        term = next((t for t in terms if t.lower() not in used_terms), None)
        if term is None:
            continue
        kind = _classify(sentence.text)
        if kinds_used.get(kind, 0) >= 2:
            for alt in ("why", "short", "explain", "whatif"):
                if kinds_used.get(alt, 0) < 2:
                    kind = alt
                    break
        if kind == "spot" and other_terms:
            options = [w for w in other_terms if w.lower() not in sentence.text.lower() and w.lower() != term.lower()]
            wrong = rng.choice(options) if options else term
            if wrong.lower() == term.lower():
                kind = "explain"
            else:
                statement = re.sub(re.escape(term), wrong, sentence.text, count=1)
                prompt = templates["spot"].format(statement=statement)
                questions.append(Question(id=f"{topic_id}-{len(questions)}", topic_id=topic_id, kind="spot",
                                          prompt=prompt, ref_ids=[sentence.id], terms=[term], wrong_term=wrong))
                used_terms.add(term.lower())
                kinds_used["spot"] = kinds_used.get("spot", 0) + 1
                continue
        if kind == "why":
            prompt = templates["why"].format(claim=_claim(sentence.text))
        elif kind == "whatif":
            prompt = templates["whatif"].format(term=term)
        elif kind == "short":
            prompt = templates["short"].format(term=term)
        elif kind == "compare":
            prompt = templates["compare"].format(term_a=terms[0], term_b=terms[-1])
        else:
            prompt = templates["explain"].format(term=term)
        questions.append(Question(id=f"{topic_id}-{len(questions)}", topic_id=topic_id, kind=kind,
                                  prompt=prompt, ref_ids=[sentence.id], terms=[term]))
        used_terms.add(term.lower())
        kinds_used[kind] = kinds_used.get(kind, 0) + 1
    if questions and not any(q.kind == "spot" for q in questions) and other_terms:
        target = questions[-1]
        source_text = material.sentence(target.ref_ids[0]).text
        options = [w for w in other_terms if w.lower() not in source_text.lower()]
        if not options:
            return questions
        wrong = rng.choice(options)
        correct = target.terms[0] if target.terms else ""
        statement = re.sub(re.escape(correct), wrong, source_text, count=1) if correct else source_text
        if correct and wrong.lower() != correct.lower() and statement != source_text:
            target.kind = "spot"
            target.prompt = templates["spot"].format(statement=statement)
            target.wrong_term = wrong
    return questions


def _passages(material: Material, topic_id: int, limit: int = 26) -> tuple:
    topic = material.topic(topic_id)
    ids = topic.sentence_ids[:limit]
    lines = [f"[{sid}] {material.sentence(sid).text}" for sid in ids]
    return ids, "\n".join(lines)


def llm_questions(material: Material, topic_id: int, count: int, lang: str = "en") -> list | None:
    if not llm.available():
        return None
    ids, passages = _passages(material, topic_id)
    if not passages:
        return None
    language = "Hindi" if lang == "hi" else "English"
    system = (
        "You write practice questions for a student from their own study material. "
        "Use only the numbered passages you are given. Never use outside knowledge. "
        "Questions must test understanding, not recall of a single word: ask why something happens, "
        "what would change if something were different, explain in your own words, or spot the mistake. "
        f"Write every question in {language}."
    )
    prompt = (
        f"Passages from the student's material, each with an id:\n\n{passages}\n\n"
        f"Write {count} questions about this material, covering different ideas in it.\n"
        "Return JSON: {\"questions\": [{\"kind\": one of explain|why|whatif|short|spot|compare, "
        "\"prompt\": the question, \"ref_ids\": [ids of the passages that answer it], "
        "\"terms\": [two or three key terms the answer must contain]}]}\n"
        "For a spot question, the prompt itself must contain a statement with one deliberate mistake "
        "made from these passages, and ref_ids must point at the passage that shows the correct version. "
        "Every question must be answerable from its ref_ids alone."
    )
    data = llm.generate_json(prompt, system=system, temperature=0.5)
    if not data or not isinstance(data.get("questions"), list):
        return None
    questions = []
    for item in data["questions"][:count]:
        if not isinstance(item, dict):
            continue
        prompt_text = str(item.get("prompt", "")).strip()
        raw_refs = item.get("ref_ids", []) if isinstance(item.get("ref_ids"), list) else [item.get("ref_ids")]
        ref_ids = []
        for value in raw_refs:
            try:
                number = int(str(value).strip())
            except Exception:
                continue
            if number in ids:
                ref_ids.append(number)
        kind = str(item.get("kind", "explain")).strip().lower()
        terms = [str(t).strip() for t in item.get("terms", []) if str(t).strip()][:4]
        if len(prompt_text) < 12 or not ref_ids or kind not in KINDS:
            continue
        questions.append(Question(id=f"{topic_id}-{len(questions)}", topic_id=topic_id, kind=kind,
                                  prompt=prompt_text, ref_ids=ref_ids, terms=terms, source="model"))
    if len(questions) < max(2, count // 2):
        return None
    return questions


def generate(material: Material, topic_id: int, count: int, lang: str = "en", index=None) -> list:
    questions = llm_questions(material, topic_id, count, lang)
    if questions:
        return questions
    return template_questions(material, topic_id, count, lang, index)
