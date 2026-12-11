"""Data shapes shared by the tutor."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Sentence:
    id: int
    text: str
    page: int
    topic_id: int


@dataclass
class Topic:
    id: int
    title: str
    page: int
    sentence_ids: List[int] = field(default_factory=list)


@dataclass
class Material:
    title: str
    source: str
    sentences: List[Sentence]
    topics: List[Topic]
    lang: str = "en"

    def sentence(self, sid: int) -> Sentence:
        return self.sentences[sid]

    def topic(self, tid: int) -> Topic:
        return self.topics[tid]

    def topic_text(self, tid: int) -> str:
        t = self.topic(tid)
        return " ".join(self.sentences[s].text for s in t.sentence_ids)


@dataclass
class Question:
    id: str
    topic_id: int
    kind: str
    prompt: str
    ref_ids: List[int]
    terms: List[str] = field(default_factory=list)
    wrong_term: str = ""
    source: str = "template"


@dataclass
class Grade:
    score: int
    verdict: str
    right: List[str]
    missing: List[str]
    quote: str
    page: int
    feedback: str
    source: str = "embedding"


@dataclass
class AskResult:
    answered: bool
    text: str
    quote: str = ""
    page: int = 0
    topic: str = ""
    nearest_topic: str = ""
    source: str = "retrieval"
