"""Typed ENTITY / LOCATION verifier (PLAN T49, contribution C2, DECISIONS D-034).

A named entity in a claim (a person, an organisation, a place) is supported when the
evidence names it too. Names are found in the claim by a NER model (IndicNER, MIT, gated
"auto"; :class:`HFNERModel`); the evidence is not tagged, its text is searched instead, so a
name the NER model misses in a long passage still counts as present.

Matching is **transliteration-aware**, because the same name is spelt many ways:

* every Indic script is transliterated to Devanagari first (IndicNLP), so a Bengali
  কলকাতা and a Hindi कलकाता compare;
* spelling variants are folded (:func:`indichallu.detection.typed.numeric.fold`: nukta,
  chandrabindu, nasal + virama), then reduced to a consonant **skeleton**: vowel signs,
  virama, anusvara and visarga are dropped. मुंबई / मुम्बई and कलकत्ता / कोलकाता then have
  equal skeletons;
* Latin-script names compare case-insensitively.

A claim name matches when some run of evidence tokens of about its length names the same
thing (:func:`same_name`): a skeleton at least :data:`SIMILARITY` similar for names of 4+
skeleton characters, the same spelling (vowels included) for shorter ones. A name in Latin
script is only compared with Latin text (no romanisation yet).

NER labels map to the error taxonomy: LOC → LOCATION, PER / ORG → ENTITY.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Protocol

from indichallu.data.schema import SpanType
from indichallu.detection.typed.numeric import fold
from indichallu.text.sentseg import tokens

SIMILARITY = 0.85
LABEL_TYPES = {"LOC": SpanType.LOCATION, "PER": SpanType.ENTITY, "ORG": SpanType.ENTITY}
# Unicode script name (first word of a letter's name) -> IndicNLP language code of that script
_SCRIPT_LANG = {
    "DEVANAGARI": "hi",
    "BENGALI": "bn",
    "GURMUKHI": "pa",
    "GUJARATI": "gu",
    "ORIYA": "or",
    "TAMIL": "ta",
    "TELUGU": "te",
    "KANNADA": "kn",
    "MALAYALAM": "ml",
}


@dataclass(frozen=True)
class NERSpan:
    """A name found by the NER model: original offsets, text and label (PER/LOC/ORG)."""

    start: int
    end: int
    text: str
    label: str

    @property
    def type(self) -> SpanType:
        return LABEL_TYPES[self.label]


class NERModel(Protocol):
    def predict(self, texts: Sequence[str]) -> list[list[NERSpan]]:
        """Names in each text, with offsets into that text."""
        ...


class HFNERModel:
    """A Hugging Face token-classification model at a pinned revision (IndicNER).

    Uses the ``simple`` aggregation, so a multi-token name is one span with character
    offsets into the input text. Labels outside PER/LOC/ORG are dropped.
    """

    def __init__(
        self,
        model_id: str,
        revision: str,
        device: str | None = None,
        batch_size: int = 16,
        build=None,
    ):
        import torch

        from indichallu.detection.align import resolve_device

        self.device = resolve_device(device, torch.cuda.is_available())
        # the resolved device is passed as is: "cpu", "cuda" or an explicit "cuda:1" (Codex
        # on #43); ``build`` replaces the Hugging Face loader in tests
        self.pipe = (build or hf_token_classifier)(model_id, revision, self.device)
        self.batch_size = batch_size

    def predict(self, texts: Sequence[str]) -> list[list[NERSpan]]:
        if not texts:
            return []
        out = self.pipe(list(texts), batch_size=self.batch_size)
        if texts and out and isinstance(out[0], dict):  # a single text returns a flat list
            out = [out]
        return [to_spans(text, found) for text, found in zip(texts, out, strict=True)]


def hf_token_classifier(model_id: str, revision: str, device: str):
    """A token-classification pipeline at a pinned revision with ``simple`` aggregation."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

    return pipeline(
        "token-classification",
        model=AutoModelForTokenClassification.from_pretrained(model_id, revision=revision),
        tokenizer=AutoTokenizer.from_pretrained(model_id, revision=revision),
        aggregation_strategy="simple",
        device=device,
    )


def _word_char(ch: str) -> bool:
    return ch.isalnum() or unicodedata.category(ch)[0] == "M"  # vowel signs, virama, nukta


def to_spans(text: str, found: Sequence[dict]) -> list[NERSpan]:
    """Pipeline output -> name spans on ``text``, on word boundaries.

    The ``simple`` aggregation returns sub-word pieces when a word's tokens get different
    tags (स and शील कोइरा for सुशील कोइराला). A piece never equals a whole evidence word, so
    the first entity-pilot run flagged most faithful answers (PROGRESS 2026-12-05). Each piece
    is therefore widened to the whole words it touches, and pieces that overlap, or that
    have the same label with only whitespace between them, are merged into one name (the
    label of the longest piece wins). Labels other than PER/LOC/ORG are dropped.
    """
    pieces = []
    for e in found:
        label = str(e.get("entity_group", "")).upper().removeprefix("B-").removeprefix("I-")
        if label not in LABEL_TYPES or e.get("start") is None:
            continue
        s, t = int(e["start"]), int(e["end"])
        while s < t and not _word_char(text[s]):
            s += 1
        while t > s and not _word_char(text[t - 1]):
            t -= 1
        if s >= t:
            continue
        while s > 0 and _word_char(text[s - 1]):
            s -= 1
        while t < len(text) and _word_char(text[t]):
            t += 1
        pieces.append((s, t, label))
    merged: list[list] = []  # [start, end, {label: characters}]
    for s, t, label in sorted(pieces):
        if merged:
            ps, pt, labels = merged[-1]
            gap = text[pt:s]
            if s <= pt or (gap.strip() == "" and label in labels):
                merged[-1][1] = max(pt, t)
                labels[label] = labels.get(label, 0) + (t - s)
                continue
        merged.append([s, t, {label: t - s}])
    return [
        NERSpan(s, t, text[s:t], max(labels, key=lambda k: (labels[k], k)))
        for s, t, labels in merged
    ]


def _script_lang(text: str) -> str | None:
    for ch in text:
        if ch.isalpha() and ord(ch) > 0x7F:
            return _SCRIPT_LANG.get(unicodedata.name(ch, "").split(" ")[0])
    return None


@lru_cache(maxsize=1)
def _transliterator():
    from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator

    return UnicodeIndicTransliterator


def spelling(name: str) -> str:
    """A name as compared: in Devanagari, folded, letters, digits and marks only (no spaces
    or punctuation); Latin lower-cased."""
    src = _script_lang(name)
    if src and src != "hi":
        name = _transliterator().transliterate(name, src, "hi")
    return "".join(
        ch.lower() for ch in fold(name) if ch.isalnum() or unicodedata.category(ch)[0] == "M"
    )


def skeleton(name: str) -> str:
    """The consonant skeleton of :func:`spelling`: vowel signs, virama, nukta, anusvara and
    visarga dropped, so मुंबई / मुम्बई and कलकत्ता / कोलकाता come close or equal."""
    return "".join(ch for ch in spelling(name) if not unicodedata.category(ch).startswith("M"))


def name_key(name: str) -> str:
    """A grouping key consistent with :func:`same_name`'s exact cases: the skeleton for names
    of 4+ skeleton characters, the full spelling (vowels included) for shorter ones."""
    key = skeleton(name)
    return key if len(key) >= 4 else spelling(name)


def same_name(a: str, b: str) -> bool:
    """Do two spellings name the same thing? Names with a skeleton of 4+ characters match on
    a skeleton at least :data:`SIMILARITY` similar; shorter ones must be spelt the same up to
    folding, vowels included, so राम (Ram) and रोम (Rome) stay apart."""
    ka, kb = skeleton(a), skeleton(b)
    if min(len(ka), len(kb)) < 4:
        return spelling(a) == spelling(b)
    return ka == kb or SequenceMatcher(None, ka, kb).ratio() >= SIMILARITY


def name_in(name: str, evidence: Sequence[str]) -> bool:
    """Does any evidence text contain ``name``, up to spelling and script? Runs of evidence
    tokens one shorter, as long and one longer than the name are compared."""
    if not skeleton(name):
        return True  # nothing checkable (punctuation): never a mismatch
    width = max(1, len(tokens(name)))
    for text in evidence:
        toks = [t for t in tokens(text) if any(c.isalnum() for c in t.text)]
        for n in sorted({width - 1, width, width + 1} - {0}):
            for i in range(len(toks) - n + 1):
                if same_name(name, text[toks[i].start : toks[i + n - 1].end]):
                    return True
    return False


@dataclass(frozen=True)
class EntityCheck:
    """Claim names found / not found in the evidence."""

    matched: tuple[NERSpan, ...]
    mismatched: tuple[NERSpan, ...]

    @property
    def result(self) -> str | None:
        """The schema's ``TypedCheckResult``: None if the claim names nothing."""
        if self.mismatched:
            return "mismatch"
        return "match" if self.matched else None


def check_entities(
    claim: str,
    evidence: Sequence[str],
    names: Sequence[NERSpan] | None = None,
    ner: NERModel | None = None,
) -> EntityCheck:
    """Which names in ``claim`` the evidence does not contain. Pass the claim's ``names``
    when already tagged, or a ``ner`` model to tag it."""
    if names is None:
        if ner is None:
            raise ValueError("check_entities needs the claim's names or a NER model")
        names = ner.predict([claim])[0]
    matched = tuple(n for n in names if name_in(n.text, evidence))
    return EntityCheck(matched, tuple(n for n in names if n not in matched))
