"""Turn a PDF, pasted text or a web page into topics, sections and sentences.

The parser is deliberately forgiving: real lecture PDFs have two columns,
running headers, page numbers and hyphenated line breaks.
"""
from __future__ import annotations

import io
import re
from html.parser import HTMLParser

import numpy as np

from .schema import Material, Sentence, Topic

MAX_SENTENCES = 700
MAX_TOPICS = 12
MIN_SENTENCE_CHARS = 24

_NUMBERED = re.compile(r"^\s*(\d+(\.\d+)*)[.)]?\s+\S")
_ALLCAPS = re.compile(r"^[A-Z][A-Z0-9 &'\-:,]{3,}$")
_PAGE_NOISE = re.compile(r"^(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?$", re.I)


def _fix_hyphens(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return text.replace("\u00ad", "")


def _layout_columns(page_text: str) -> str:
    """Read a two-column page column by column instead of line by line."""
    lines = [ln for ln in page_text.splitlines() if ln.strip()]
    if len(lines) < 6:
        return page_text
    width = max(len(ln) for ln in lines)
    if width < 40:
        return page_text
    centers = []
    for ln in lines:
        for match in re.finditer(r" {4,}", ln):
            center = (match.start() + match.end()) / 2
            if 0.35 * width < center < 0.65 * width:
                centers.append(center)
                break
    if len(centers) < 0.6 * len(lines):
        return page_text
    cut = int(np.median(centers))
    left, right = [], []
    for line in lines:
        best = None
        for match in re.finditer(r" {2,}", line):
            if abs((match.start() + match.end()) / 2 - cut) <= 0.12 * width:
                best = match
                break
        if best is None:
            left.append(line.strip())
            continue
        head, tail = line[:best.start()].strip(), line[best.end():].strip()
        if head and tail:
            left.append(head)
            right.append(tail)
        elif head:
            left.append(head)
    return "\n".join(left + right)


def _drop_running_lines(pages):
    if len(pages) < 3:
        return pages
    counts = {}
    for page in pages:
        seen = set()
        for line in page.splitlines():
            key = re.sub(r"\d+", "#", line.strip().lower())
            if len(key) > 3:
                seen.add(key)
        for key in seen:
            counts[key] = counts.get(key, 0) + 1
    threshold = max(2, int(0.6 * len(pages)))
    repeated = {k for k, v in counts.items() if v >= threshold}
    cleaned = []
    for page in pages:
        kept = []
        for line in page.splitlines():
            key = re.sub(r"\d+", "#", line.strip().lower())
            if key in repeated or _PAGE_NOISE.match(line.strip()):
                continue
            kept.append(line)
        cleaned.append("\n".join(kept))
    return cleaned


SCANNED_CHARS_PER_PAGE = 300


def text_yield(pages) -> int:
    """How much actual text came out of the pages, ignoring whitespace."""
    return sum(len(re.sub(r"\s+", "", page or "")) for page in pages)


def looks_scanned(pages) -> bool:
    """True when a PDF gave back almost no text, which in practice means a scan or photos.

    A page of real text yields a couple of thousand characters; a scanned page yields a
    handful, or none at all.
    """
    pages = [page for page in pages if page is not None]
    if not pages:
        return False
    return text_yield(pages) < SCANNED_CHARS_PER_PAGE * len(pages)


def extract_pdf(data: bytes):
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        try:
            text = page.extract_text(extraction_mode="layout") or ""
        except Exception:
            text = page.extract_text() or ""
        pages.append(_layout_columns(text))
    title = ""
    try:
        meta = reader.metadata or {}
        title = (meta.get("/Title") or "").strip()
    except Exception:
        title = ""
    return pages, title


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "nav", "footer", "header"):
            self.skip += 1
        if tag in ("p", "div", "br", "li", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "footer", "header") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)


def extract_url(url: str) -> str:
    import requests

    resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0 (viva-tutor)"})
    resp.raise_for_status()
    parser = _TextExtractor()
    parser.feed(resp.text)
    return "".join(parser.parts)


FRONT_MATTER = ("university", "institute", "research", "inc.", "ltd", "department", "laboratory",
                "abstract", "keywords", "copyright", "permission", "license", "licence", "arxiv",
                "preprint", "correspondence", "equal contribution")


def _is_front_matter(line: str) -> bool:
    low = line.lower()
    if "@" in line or "http" in low or "doi" in low:
        return True
    return any(word in low for word in FRONT_MATTER)


def _is_heading(line: str, after_blank: bool = True) -> bool:
    line = line.strip()
    if not line or len(line) > 90:
        return False
    if _is_front_matter(line):
        return False
    if re.search(r"[=∗‡†→←|]", line):
        return False
    letters = len(re.findall(r"[A-Za-z\u0900-\u097F]", line))
    digits = len(re.findall(r"\d", line))
    if letters < 3 or digits > 0.2 * max(len(line), 1):
        return False
    if "(" in line and line.endswith(")"):
        return False
    if _PAGE_NOISE.match(line):
        return False
    if line.endswith((".", ";", ",", ":", "?", "!")) and not _NUMBERED.match(line):
        return False
    words = line.split()
    if len(words) > 14:
        return False
    if _NUMBERED.match(line):
        return True
    if _ALLCAPS.match(line):
        return True
    if (after_blank and len(words) <= 9 and line[0].isupper()
            and not re.search(r"\b(is|are|was|were|can|will|of the|we|our)\b", line)):
        return True
    return False


def _split_sentences(text: str) -> list:
    text = re.sub(r"\s+", " ", text)
    parts = re.split(r"(?<=[.!?।])\s+(?=[A-Z\u0900-\u097F0-9\"'])", text)
    out = []
    for part in parts:
        part = part.strip()
        if len(part) >= MIN_SENTENCE_CHARS and re.search(r"[A-Za-z\u0900-\u097F]", part):
            out.append(part)
    return out


def _sections_from_pages(pages):
    sections = []
    current = {"title": "", "page": 1, "lines": []}
    for page_index, page in enumerate(pages, start=1):
        after_blank = True
        for raw in page.splitlines():
            line = raw.strip()
            if not line:
                after_blank = True
                continue
            if _is_heading(line, after_blank):
                if current["lines"]:
                    sections.append(current)
                current = {"title": line, "page": page_index, "lines": []}
            else:
                current["lines"].append(line)
            after_blank = False
    if current["lines"]:
        sections.append(current)
    merged = []
    for section in sections:
        body = " ".join(section["lines"])
        if len(body.split()) < 60 and merged:
            merged[-1]["lines"].extend(section["lines"])
        else:
            merged.append(section)
    if not merged:
        merged = [{"title": "Your material", "page": 1, "lines": " ".join(pages).split("\n")}]
    while len(merged) > MAX_TOPICS:
        smallest = min(range(len(merged)), key=lambda i: len(" ".join(merged[i]["lines"]).split()))
        if smallest + 1 < len(merged):
            merged[smallest + 1]["lines"] = merged[smallest]["lines"] + merged[smallest + 1]["lines"]
            merged[smallest + 1]["page"] = merged[smallest]["page"]
        else:
            merged[smallest - 1]["lines"].extend(merged[smallest]["lines"])
        merged.pop(smallest)
    return merged


def _cluster_topics(sentences, embedder, target_words: int = 110):
    """Group sentences into pseudo-topics when the document has no headings."""
    chunks = []
    buffer, words = [], 0
    for sentence in sentences:
        buffer.append(sentence.id)
        words += len(sentence.text.split())
        if words >= target_words:
            chunks.append(buffer)
            buffer, words = [], 0
    if buffer:
        chunks.append(buffer)
    if len(chunks) <= 2:
        return [Topic(id=i, title=f"Part {i + 1}", page=sentences[chunks[i][0]].page, sentence_ids=chunks[i])
                for i in range(len(chunks))]
    vectors = embedder.encode([" ".join(sentences[s].text for s in chunk) for chunk in chunks])
    assign = _greedy_groups(vectors, threshold=0.55)
    topics = []
    for group in sorted(set(assign)):
        ids = [cid for cid, g in enumerate(assign) if g == group]
        sentence_ids = [s for cid in ids for s in chunks[cid]]
        rep = embedder.encode([" ".join(sentences[s].text for s in sentence_ids)])[0]
        title = _title_from_text(" ".join(sentences[s].text for s in sentence_ids[:6]))
        topics.append(Topic(id=len(topics), title=title, page=sentences[sentence_ids[0]].page,
                            sentence_ids=sentence_ids))
    return topics or [Topic(id=0, title="Your material", page=1, sentence_ids=[s.id for s in sentences])]


def _greedy_groups(vectors, threshold: float = 0.55):
    centroids = []
    assign = []
    for vec in vectors:
        if centroids:
            sims = [float(vec @ c) for c in centroids]
            best = int(np.argmax(sims))
            if sims[best] >= threshold:
                assign.append(best)
                centroids[best] = centroids[best] + vec
                centroids[best] /= np.linalg.norm(centroids[best])
                continue
        centroids.append(vec / np.linalg.norm(vec))
        assign.append(len(centroids) - 1)
    return assign


def _title_from_text(text: str, max_words: int = 6) -> str:
    words = re.findall(r"[A-Za-z\u0900-\u097F][A-Za-z\u0900-\u097F\-']+", text)
    stop = {"the", "and", "that", "this", "with", "from", "which", "their", "there", "these", "those",
            "have", "has", "are", "was", "were", "will", "would", "into", "when", "than", "then"}
    kept = [w for w in words if w.lower() not in stop and len(w) > 3]
    if not kept:
        return "Topic"
    return " ".join(kept[:max_words]).title()


def build_material(pages, embedder, title: str = "", source: str = "", lang: str = "en") -> Material:
    pages = _drop_running_lines([_fix_hyphens(p) for p in pages])
    raw_sections = _sections_from_pages(pages)
    sentences = []
    topics = []
    for section_index, section in enumerate(raw_sections):
        lines = section["lines"]
        if section_index == 0:
            kept = [ln for ln in lines if not _is_front_matter(ln)]
            if len(" ".join(kept).split()) >= 25:
                lines = kept
        text = " ".join(lines)
        topic_id = len(topics)
        ids = []
        for sentence_text in _split_sentences(text):
            if len(sentences) >= MAX_SENTENCES:
                break
            sentence = Sentence(id=len(sentences), text=sentence_text, page=section["page"], topic_id=topic_id)
            sentences.append(sentence)
            ids.append(sentence.id)
        if not ids:
            topics.pop() if topics and topics[-1].sentence_ids == [] else None
            continue
        clean_title = re.sub(r"^\s*\d+(\.\d+)*[.)]?\s+", "", section["title"] or "").strip()
        letters = len(re.findall(r"[A-Za-z\u0900-\u097F]", clean_title))
        digits = len(re.findall(r"\d", clean_title))
        if letters < 3 or digits > 0.2 * max(len(clean_title), 1):
            clean_title = _title_from_text(text)
        topics.append(Topic(id=topic_id, title=clean_title or f"Topic {topic_id + 1}",
                            page=section["page"], sentence_ids=ids))
    if not sentences:
        return Material(title=title or "Your material", source=source, sentences=[], topics=[], lang=lang)
    if len(topics) < 2:
        topics = _cluster_topics(sentences, embedder)
        for topic in topics:
            for sid in topic.sentence_ids:
                sentences[sid].topic_id = topic.id
    for topic in topics:
        if len(topic.sentence_ids) > 0:
            topic.page = sentences[topic.sentence_ids[0]].page
    return Material(title=title or (topics[0].title if topics else "Your material"), source=source,
                    sentences=sentences, topics=topics, lang=lang)


def detect_language(text: str) -> str:
    devanagari = len(re.findall(r"[\u0900-\u097F]", text))
    letters = len(re.findall(r"[A-Za-z\u0900-\u097F]", text))
    if letters and devanagari / letters > 0.2:
        return "hi"
    return "en"
