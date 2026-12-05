from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from math import log, sqrt
from pathlib import Path
import re

from .live_events import LiveEventLog


KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge"
EVENTS_BY_DEMO = {
    "drag_drop": ("tracking_lost_release", "drag_dropped", "drag_started"),
    "volume_l_shape": ("volume_adjusted",),
    "thumbs_down_mute": ("mute_toggled",),
    "play_pause_palm": ("play_pause_toggled",),
    "four_finger_help": ("help_opened",),
    "emergency_fist": ("emergency_stop_fist", "emergency_stop_hotkey"),
}
MODE_EVENTS = ("mode_armed", "mode_disarmed")


@dataclass(frozen=True, slots=True)
class RagResponse:
    answer: str
    citations: tuple[str, ...]
    gesture_demo_id: str | None = None


@dataclass(frozen=True, slots=True)
class GuideSection:
    source: str
    heading: str
    text: str
    demo_id: str | None


def _stdlib_tfidf(documents):
    stop_words = set("a an and are as at be by did do for from how i if in is it me my of "
                     "on or so the then to when while with you your".split())

    def terms(text):
        words = [word for word in re.findall(r"\b\w{2,}\b", text.lower())
                 if word not in stop_words]
        return Counter(words + [f"{first} {second}" for first, second in zip(words, words[1:])])

    counts = [terms(document) for document in documents]
    frequency = Counter(term for document in counts for term in document)
    idf = {term: 1 + log((1 + len(counts)) / (1 + count))
           for term, count in frequency.items()}

    def normalize(counts):
        weights = {term: count * idf[term] for term, count in counts.items() if term in idf}
        norm = sqrt(sum(weight ** 2 for weight in weights.values()))
        return {term: weight / norm for term, weight in weights.items()}

    vectors = [normalize(document) for document in counts]

    def score(question):
        query = normalize(terms(question))
        return [sum(weight * vector.get(term, 0) for term, weight in query.items())
                for vector in vectors]

    return score


def _tfidf_scorer(documents):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ModuleNotFoundError as error:
        if error.name != "sklearn":
            raise
        return _stdlib_tfidf(documents)

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 strip_accents="unicode")
    matrix = vectorizer.fit_transform(documents)

    def score(question):
        return cosine_similarity(vectorizer.transform([question]), matrix)[0]

    return score


class LiveRagAssistant:
    def __init__(self, events: LiveEventLog, knowledge_dir: Path = KNOWLEDGE_DIR):
        self._events = events
        self._knowledge_dir = knowledge_dir
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gesture-help")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._worker.shutdown(wait=False, cancel_futures=True)

    @cached_property
    def _index(self):
        # Startup and the sklearn import run on the worker for preview queries.
        sections = []
        for filename in ("gesture_guide.md", "troubleshooting.md"):
            markdown = (self._knowledge_dir / filename).read_text(encoding="utf-8")
            parts = re.split(r"^#{2,3} +(.+)$", markdown, flags=re.MULTILINE)
            for heading, body in zip(parts[1::2], parts[2::2]):
                demo = re.search(r"<!-- demo: (\w+) -->", body)
                body = " ".join(re.sub(r"<!--.*?-->", "", body).split())
                sections.append(GuideSection(f"knowledge/{filename}", heading, body,
                                             demo[1] if demo else None))
        if not sections:
            raise ValueError("The gesture knowledge base has no sections.")
        documents = [f"{s.heading} {s.heading} {s.text}" for s in sections]
        return sections, _tfidf_scorer(documents)

    def ask_async(self, question: str):
        return self._worker.submit(self.answer, question)

    def answer(self, question: str) -> RagResponse:
        sections, score = self._index
        scores = score(question)
        ranked = sorted(range(len(sections)), key=lambda i: scores[i], reverse=True)
        best = scores[ranked[0]]
        if best == 0:
            return RagResponse("No matching guide section. Try a gesture name or a demo question.", ())
        matches = [sections[i] for i in ranked[:2] if scores[i] >= max(0.10, best * 0.35)]
        if not matches:
            matches = [sections[ranked[0]]]
        primary = matches[0]
        paragraphs = [section.text for section in matches]
        citations = [f"[{section.source} - {section.heading}]" for section in matches]
        recent = self._events.snapshot()
        seen_groups = set()
        for section in matches:
            group = EVENTS_BY_DEMO.get(section.demo_id, ())
            if section.heading == "Keyboard shortcuts":
                group = MODE_EVENTS
            if not group or group in seen_groups:
                continue
            seen_groups.add(group)
            event = next((entry for entry in reversed(recent) if entry.name in group), None)
            if event is not None:
                paragraphs.append(f"Latest matching session event: {event.detail}")
                citations.append(f"[Live Event: {event.name} at {event.timestamp:%H:%M:%S}]")
        return RagResponse("\n\n".join(paragraphs), tuple(citations), primary.demo_id)
