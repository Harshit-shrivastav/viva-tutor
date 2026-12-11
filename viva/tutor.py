"""Session state for one learner working through one document."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from . import marking, questions
from .terms import TermIndex
from .schema import AskResult, Grade, Material, Question


@dataclass
class Attempt:
    question_id: str
    topic_id: int
    score: int
    at: float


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

    def next_question(self, prefer_weak: bool = False) -> Question | None:
        while self.queue:
            question = self.queue.pop(0)
            if question.id not in self.asked:
                self.asked.add(question.id)
                return question
        order = self.topic_order(prefer_weak)
        for topic_id in order:
            for question in self.questions_for(topic_id):
                if question.id not in self.asked:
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
                                     at=time.time()))
        return grade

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
            rows.append({
                "topic_id": topic.id,
                "topic": topic.title,
                "page": topic.page,
                "attempts": len(values),
                "average": round(float(np.mean(values)), 1) if values else None,
                "weakness": round(float(weakness), 1),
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

    def ask(self, query: str) -> AskResult:
        return marking.ask(query, self.material, self.emb, self.embedder, self.lang)
