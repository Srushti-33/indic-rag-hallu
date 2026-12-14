"""Translated RAGTruth: English QA responses with their hallucinated spans, translated into an
Indic language with the spans carried by markers (PLAN T61, DECISIONS D-047).

1. :func:`mark_sentences`: the response is split into English sentences
   (:func:`~indichallu.text.sentseg.english_sentences`; IndicTrans2 translates sentences) and
   every part of a hallucinated span inside a sentence is wrapped in a marker pair, e.g.
   ``"… includes East Jerusalem and {Gaza Strip}."``. A span that crosses a sentence boundary
   becomes one piece per sentence.
2. Each marked sentence is translated (``scripts/translate_ragtruth.py``).
3. :func:`parse_marked`: the markers are found in the translation (spaces inside a marker are
   tolerated: ``"{ X }"``, ``"< h >"``), removed, and the text between them becomes a span of
   the clean translation. A sentence is **broken** when its translation does not have exactly
   the expected number of marker pairs, in order, each around some text, or when a span
   edge falls inside a character cluster (``"{क}ि"``, a conjunct, a base and its combining
   mark); then the whole response is dropped. Nothing is guessed.
4. :func:`assemble`: the translated sentences are joined with a space; every piece is a span
   of the answer. Pieces are never merged, because translation reorders words and the text
   between two pieces may be faithful. Markers carry no identity, so if a sentence holds
   pieces of a ``conflict`` and a ``baseless`` span the translation could swap them: such a
   response is dropped too (``ambiguous relation``).

Passages and the question are translated sentence by sentence without markers.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import regex

from indichallu.data.loaders.ragtruth import RTResponse
from indichallu.data.schema import Record, Source, Split
from indichallu.text.sentseg import english_sentences

REFUSAL = re.compile(r"unable to answer", re.IGNORECASE)  # RAGTruth's prompted refusal


@dataclass(frozen=True)
class MarkedSentence:
    text: str  # the sentence with marker pairs inserted
    relations: tuple[str, ...]  # relation of each marker pair, in order


@dataclass(frozen=True)
class Parsed:
    text: str  # the translation without markers, NFC, single-spaced
    spans: tuple[tuple[int, int], ...]  # one per marker pair, in order


def uses_markers(text: str, markers: tuple[str, str]) -> bool:
    """Does ``text`` already contain one of the markers, as :func:`parse_marked` would read
    it ("{", or "<h>" with or without inner spaces)? Such a response is not translated with
    that style (D-047): its own brackets would be read as span markers."""
    return re.search(f"{_tolerant(markers[0])}|{_tolerant(markers[1])}", text) is not None


def is_refusal(response: str) -> bool:
    """Does the response open by refusing? Its first sentence holds RAGTruth's refusal
    ("Unable to answer based on given passages."). A response that answers and then says it
    cannot answer some part, or quotes the sentence, is not a refusal (D-047)."""
    sentences = english_sentences(response)
    return bool(sentences) and REFUSAL.search(sentences[0].text) is not None


def has_mixed_sentence(r: RTResponse) -> bool:
    """Does a sentence hold pieces of both a ``conflict`` and a ``baseless`` span? Such a
    response is always dropped (:func:`assemble`), whatever the markers."""
    for s in english_sentences(r.response):
        relations = {x.relation for x in r.spans if x.start < s.end and x.end > s.start}
        if len(relations) > 1:
            return True
    return False


def mark_sentences(r: RTResponse, markers: tuple[str, str]) -> list[MarkedSentence]:
    """The response's sentences with every span piece wrapped in ``markers``."""
    if uses_markers(r.response, markers):
        raise ValueError(f"response {r.response_id} already contains {markers}")
    opening, closing = markers
    out = []
    for s in english_sentences(r.response):
        pieces = []
        for span in r.spans:
            a, b = max(span.start, s.start), min(span.end, s.end)
            while a < b and r.response[a].isspace():
                a += 1
            while b > a and r.response[b - 1].isspace():
                b -= 1
            if a < b:
                pieces.append((a, b, span.relation))
        text, pos = [], s.start
        for a, b, _ in pieces:
            text += [r.response[pos:a], opening, r.response[a:b], closing]
            pos = b
        text.append(r.response[pos : s.end])
        out.append(MarkedSentence("".join(text), tuple(rel for _, _, rel in pieces)))
    covered = sum(len(m.relations) for m in out)
    if r.spans and covered < len(r.spans):  # cannot happen: sentences cover all non-space text
        raise ValueError(f"response {r.response_id}: a span lies outside every sentence")
    return out


def _tolerant(marker: str) -> str:
    """A marker with optional spaces between its characters: ``<h>`` also matches ``< h >``."""
    return r"\s*".join(re.escape(ch) for ch in marker if not ch.isspace())


def parse_marked(text: str, markers: tuple[str, str], expected: int) -> Parsed | None:
    """The translation without its markers and the span inside each pair, or None if the
    markers are broken: not exactly ``expected`` pairs, out of order, or around no text."""
    text = unicodedata.normalize("NFC", text)
    found = re.compile(f"(?P<open>{_tolerant(markers[0])})|(?P<close>{_tolerant(markers[1])})")
    chars: list[tuple[str, int | None]] = []  # (character, index of the pair it is inside)
    inside: int | None = None
    pairs = 0
    pos = 0
    for m in found.finditer(text):
        chars += [(ch, inside) for ch in text[pos : m.start()]]
        pos = m.end()
        if m.group("open") is not None:
            if inside is not None:
                return None  # nested
            inside = pairs
        else:
            if inside is None:
                return None  # a close without an open
            inside, pairs = None, pairs + 1
    if inside is not None:
        return None  # unclosed
    chars += [(ch, None) for ch in text[pos:]]
    if pairs != expected:
        return None
    # Spaces at the edge of a pair belong outside it; then runs of spaces become one.
    for i in range(pairs):
        idx = [k for k, (_, p) in enumerate(chars) if p == i]
        content = [k for k in idx if not chars[k][0].isspace()]
        if not content:
            return None  # a pair around no text
        for k in idx:
            if k < content[0] or k > content[-1]:
                chars[k] = (chars[k][0], None)
    out: list[tuple[str, int | None]] = []
    for ch, p in chars:
        if ch.isspace():
            if not out or out[-1][0] == " ":
                continue
            ch = " "
        out.append((ch, p))
    while out and out[-1][0] == " ":
        out.pop()
    clean = "".join(ch for ch, _ in out)
    if unicodedata.normalize("NFC", clean) != clean:
        return None  # removing a marker joined a base and its mark: an edge inside a cluster
    spans = []
    for i in range(pairs):
        idx = [k for k, (_, p) in enumerate(out) if p == i]
        spans.append((idx[0], idx[-1] + 1))
    edges = _cluster_edges(clean)
    if any(a not in edges or b not in edges for a, b in spans):
        return None  # a span edge inside a character cluster
    return Parsed(clean, tuple(spans))


def _cluster_edges(text: str) -> set[int]:
    """Offsets between extended grapheme clusters (Unicode 15.1 rules, which keep Devanagari
    and Bengali conjuncts whole), including both ends."""
    edges = {0}
    for m in regex.finditer(r"\X", text):
        edges.add(m.end())
    return edges


@dataclass(frozen=True)
class Assembled:
    answer: str
    spans: tuple[tuple[int, int, str], ...]  # (start, end, relation)


def assemble(
    sentences: Sequence[MarkedSentence], translations: Sequence[str], markers: tuple[str, str]
) -> Assembled | str:
    """The translated answer and its spans, or the reason it is dropped (D-047)."""
    parts, spans, offset = [], [], 0
    for marked, translation in zip(sentences, translations, strict=True):
        if len(set(marked.relations)) > 1:
            return "ambiguous relation"
        parsed = parse_marked(translation, markers, len(marked.relations))
        if parsed is None:
            return "markers broken"
        if not parsed.text:
            return "empty translation"
        if parts:
            offset += 1  # the joining space
        spans += [
            (offset + a, offset + b, rel)
            for (a, b), rel in zip(parsed.spans, marked.relations, strict=True)
        ]
        parts.append(parsed.text)
        offset += len(parsed.text)
    return Assembled(" ".join(parts), tuple(spans))


def plain_sentences(text: str) -> list[str]:
    """English sentences of a passage or question, for translation without markers."""
    return [s.text for s in english_sentences(text)] or ([text.strip()] if text.strip() else [])


def join_translations(sentences: Sequence[str], translated: Mapping[str, str]) -> str:
    return " ".join(unicodedata.normalize("NFC", translated[s]).strip() for s in sentences)


def to_record(
    r: RTResponse,
    lang: str,
    split: Split,
    question: str,
    passages: Sequence[str],
    answer: Assembled,
) -> Record:
    """A schema record (D-047): every passage is the context the response was written from
    (``is_gold`` true, rank = passage order, no retrieval score); spans are untyped and keep
    RAGTruth's relation. A response with no span that opens by refusing is a refusal."""
    if answer.spans:
        labels = {
            "response": "hallucinated",
            "spans": [
                {"start": a, "end": b, "type": None, "relation": rel} for a, b, rel in answer.spans
            ],
        }
    elif is_refusal(r.response):
        labels = {"response": "refusal", "spans": []}
    else:
        labels = {"response": "faithful", "spans": []}
    return Record.model_validate(
        {
            "id": f"{lang}-rt{r.response_id}",
            "lang": lang,
            "split": split.value,
            "source": Source.TRANSLATED.value,
            "question": question,
            "retrieved": [
                {
                    "passage_id": f"rt{r.source_id}-p{n}",
                    "text": text,
                    "score": None,
                    "rank": n,
                    "is_gold": True,
                }
                for n, text in enumerate(passages, start=1)
            ],
            "answer": answer.answer,
            "labels": labels,
        }
    )
