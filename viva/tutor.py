"""Session state for one learner working through one document."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from . import marking, questions
from .terms import TermIndex
from .schema import AskResult, Grade, Material, Question


HARD_KINDS = {"why", "whatif", "spot", "compare"}
EASY_KINDS = {"short", "explain"}
REVIEW_STEPS = ((0.85, 3 * 24 * 3600), (0.7, 24 * 3600), (0.5, 4 * 3600), (0.0, 20 * 60))


@dataclass
class Attempt:
    question_id: str
    topic_id: int
    score: int
    at: float
    kind: str = ""


@dataclass
class Tutor:
    material: Material
    embedder: object
    lang: str = "en"
    per_topic: int = 6
    emb: np.ndarray = field(init=False)
    index: object = field(init=False, default=None)
    bank: Dict[int, List[Question]] = field(default_factory=dict)
    asked: set = field(default_factory=set)
    attempts: List[Attempt] = field(default_factory=list)
    queue: List[Question] = field(default_factory=list)
    used_terms: set = field(default_factory=set)

    def __post_init__(self):
        texts = [s.text for s in self.material.sentences]
        self.emb = self.embedder.encode(texts) if texts else np.zeros((0, 384))
        self.index = TermIndex(self.material)

    def questions_for(self, topic_id: int) -> List[Question]:
        if topic_id not in self.bank:
            bank = questions.generate(self.material, topic_id, self.per_topic, self.lang, self.index)
            fresh = [q for q in bank if not (set(t.lower() for t in q.terms) & self.used_terms)]
            self.bank[topic_id] = fresh if len(fresh) >= 2 else bank
            for question in self.bank[topic_id]:
                self.used_terms.update(t.lower() for t in question.terms)
        return self.bank[topic_id]

    def reset_language(self, lang: str):
        self.lang = lang
        self.bank.clear()
        self.queue.clear()
        self.used_terms.clear()

    def level(self, topic_id: int) -> str:
        """Where the learner is on this topic: harder, normal or easier questions."""
        recent = [a.score for a in self.attempts if a.topic_id == topic_id][-3:]
        if not recent:
            return "normal"
        average = sum(recent) / len(recent)
        if average >= 80:
            return "hard"
        if average <= 45:
            return "easy"
        return "normal"

    def _pick(self, topic_id: int) -> Question | None:
        bank = self.questions_for(topic_id)
        level = self.level(topic_id)
        wanted = HARD_KINDS if level == "hard" else EASY_KINDS if level == "easy" else None
        unseen = [q for q in bank if q.id not in self.asked]
        if wanted:
            matching = [q for q in unseen if q.kind in wanted]
            if matching:
                return matching[0]
        if unseen:
            return unseen[0]
        return None

    def next_question(self, prefer_weak: bool = False) -> Question | None:
        while self.queue:
            question = self.queue.pop(0)
            if question.id not in self.asked:
                self.asked.add(question.id)
                return question
        order = self.topic_order(prefer_weak)
        for topic_id in order:
            question = self._pick(topic_id)
            if question:
                self.asked.add(question.id)
                return question
        self.asked.clear()
        for topic_id in order:
            bank = self.questions_for(topic_id)
            if bank:
                self.asked.add(bank[0].id)
                return bank[0]
        return None

    def queue_topic(self, topic_id: int, count: int = 3):
        fresh = [q for q in self.questions_for(topic_id) if q.id not in self.asked][:count]
        if not fresh:
            self.bank.pop(topic_id, None)
            fresh = self.questions_for(topic_id)[:count]
        self.queue.extend(fresh)

    def submit(self, question: Question, answer: str) -> Grade:
        grade = marking.mark(question, answer, self.material, self.emb, self.embedder, self.lang,
                             index=self.index)
        self.attempts.append(Attempt(question_id=question.id, topic_id=question.topic_id, score=grade.score,
                                     at=time.time(), kind=question.kind))
        return grade

    def due_at(self, topic_id: int) -> float:
        """When this topic should come back, on a simple spaced schedule."""
        attempts = [a for a in self.attempts if a.topic_id == topic_id]
        if not attempts:
            return 0.0
        last = attempts[-1]
        for threshold, seconds in REVIEW_STEPS:
            if last.score / 100 >= threshold:
                return last.at + seconds
        return last.at + REVIEW_STEPS[-1][1]

    def due_now(self, topic_id: int, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        attempts = [a for a in self.attempts if a.topic_id == topic_id]
        if not attempts:
            return True
        return self.due_at(topic_id) <= now

    def topic_scores(self) -> Dict[int, List[int]]:
        scores: Dict[int, List[int]] = {}
        for attempt in self.attempts:
            scores.setdefault(attempt.topic_id, []).append(attempt.score)
        return scores

    def weakness(self) -> List[dict]:
        scores = self.topic_scores()
        rows = []
        for topic in self.material.topics:
            values = scores.get(topic.id, [])
            if values:
                weights = [1.0 + i * 0.5 for i in range(len(values))]
                average = sum(v * w for v, w in zip(values, weights)) / sum(weights)
                weakness = 100 - average
            else:
                weakness = 50.0
            due_in = self.due_at(topic.id) - time.time() if values else 0.0
            rows.append({
                "topic_id": topic.id,
                "topic": topic.title,
                "page": topic.page,
                "attempts": len(values),
                "average": round(float(np.mean(values)), 1) if values else None,
                "weakness": round(float(weakness), 1),
                "due_now": self.due_now(topic.id),
                "due_in_hours": round(max(0.0, due_in) / 3600, 1),
                "level": self.level(topic.id),
            })
        rows.sort(key=lambda row: (-row["weakness"], row["topic_id"]))
        return rows

    def topic_order(self, prefer_weak: bool) -> List[int]:
        rows = self.weakness()
        if prefer_weak:
            return [row["topic_id"] for row in rows]
        untried = [row["topic_id"] for row in rows if row["attempts"] == 0]
        rest = [row["topic_id"] for row in rows if row["attempts"] > 0]
        return untried + rest

    def flashcards(self, topic_ids=None) -> list:
        """Question and answer cards, with the passage each answer comes from."""
        rows = []
        seen = set()
        ids = topic_ids if topic_ids is not None else [t.id for t in self.material.topics]
        for topic_id in ids:
            for question in self.questions_for(topic_id):
                key = question.prompt.lower()
                if key in seen:
                    continue
                seen.add(key)
                sentence = self.material.sentence(question.ref_ids[0])
                rows.append({
                    "front": question.prompt,
                    "back": sentence.text,
                    "page": sentence.page,
                    "topic": self.material.topic(topic_id).title,
                    "kind": question.kind,
                })
        return rows

    def ask(self, query: str) -> AskResult:
        return marking.ask(query, self.material, self.emb, self.embedder, self.lang)
