"""Which words in a document are worth asking about.

A term is a content word or two-word phrase that recurs in the document and is not
a sentence-initial word, so questions land on "chloroplast" and "Calvin cycle"
rather than on "Almost every".
"""
from __future__ import annotations

import re
from collections import Counter

WORD = re.compile(r"[A-Za-z\u0900-\u097F][A-Za-z\u0900-\u097F\-']+")

STOP = set("""about above after again against almost also although always among another answer because
before being below between both cannot could different during each enough every example figure first
found from further given gives going great have having here however important inside instead itself just
known large later least less little made makes many might more most much must need never often once only
other others over part place point possible rather really right same says second should shown shows side
simple since small some something still such take taken takes than that their them there therefore these
they thing things think this those though through together under until usually very want ways well were
what when where whether which while whole will with within without would your into from onto upon
each both also more most such than then there their does did doing had has have its just only very
why how who whom whose can could may might must shall should these those they them this that was were
are is be of to in on at by as or and a an the about above below between during after before again
against because been being over under while other another same""".split())

NOISE = {"page", "figure", "table", "chapter", "section", "notes", "lecture", "slide", "unit"}

VERBS = {"absorbs", "takes", "uses", "makes", "gives", "needs", "requires", "releases", "produces",
         "happens", "occurs", "means", "contains", "moves", "splits", "stops", "drives", "creates",
         "forms", "builds", "attaches", "reduces", "converts", "stores", "holds", "carries", "travels",
         "flows", "replaces", "outweighs", "respire", "reflects", "levels", "depends", "affects",
         "called", "known", "said", "shown", "given"}


class TermIndex:
    def __init__(self, material):
        self.sentences = material.sentences
        word_counts = Counter()
        bigram_counts = Counter()
        for sentence in self.sentences:
            words = [w for w in WORD.findall(sentence.text)]
            lows = [w.lower() for w in words]
            for low in set(lows):
                if self._good(low):
                    word_counts[low] += 1
            for i in range(len(lows) - 1):
                if self._good(lows[i]) and self._good(lows[i + 1]):
                    bigram_counts[f"{lows[i]} {lows[i + 1]}"] += 1
        self.word_counts = word_counts
        self.bigram_counts = bigram_counts

    @staticmethod
    def _good(word: str) -> bool:
        return len(word) >= 4 and word not in STOP and word not in NOISE and not word.isdigit()

    def score(self, term: str) -> float:
        count = self.bigram_counts.get(term, 0) * 2 if " " in term else self.word_counts.get(term, 0)
        return count * (1.0 + 0.08 * len(term))

    def terms_for(self, text: str, limit: int = 3) -> list:
        words = WORD.findall(text)
        lows = [w.lower() for w in words]
        candidates = {}
        for i, low in enumerate(lows):
            if i < 2:
                continue
            if self._good(low):
                score = self.word_counts.get(low, 0)
                if score >= 2 or len(low) >= 7:
                    candidates[words[i]] = self.score(low)
            if (i + 1 < len(lows) and self._good(low) and self._good(lows[i + 1])
                    and low not in VERBS and lows[i + 1] not in VERBS):
                bigram = f"{low} {lows[i + 1]}"
                if self.bigram_counts.get(bigram, 0) >= 3:
                    candidates[f"{words[i]} {words[i + 1]}"] = self.score(bigram)
        ranked = sorted(candidates.items(), key=lambda item: (-item[1], -len(item[0])))
        chosen = []
        for term, _ in ranked:
            if any(term.lower() in other.lower() or other.lower() in term.lower() for other in chosen):
                continue
            chosen.append(term)
            if len(chosen) >= limit:
                break
        return chosen

    def best_sentences(self, topic_sentence_ids, limit: int = 12) -> list:
        scored = []
        for sid in topic_sentence_ids:
            terms = self.terms_for(self.sentences[sid].text, limit=3)
            scored.append((sum(self.score(t.lower()) for t in terms), sid))
        scored.sort(reverse=True)
        return [sid for _, sid in scored[:limit]]
