"""Claim decomposition: answer -> atomic, independently checkable claims (deck slide 17).

A rule-based splitter (DECISIONS D-024, per language D-044) with rules in
``configs/detection/decompose.yaml``:

1. sentences of the ORIGINAL answer (:func:`indichallu.text.sentseg.sentences`);
2. in ``split`` languages, each sentence is split at the language's coordinating
   conjunctions (Hindi: और, तथा, एवं, लेकिन, परंतु/परन्तु, किंतु/किन्तु, जबकि) and at ``;``,
   but only where BOTH sides keep at least ``MIN_TOKENS`` words (punctuation does not
   count), so a noun phrase like
   "राम और श्याम" stays whole; ``sentence`` languages (D-037: bn, kn, ml) keep whole
   sentences;
3. each piece is trimmed of whitespace, sentence-final punctuation and a leading
   demonstrative (Hindi यह / वह / ये / वे) when enough of the claim remains;
4. a piece with no letter, combining mark or number (a lone quotation mark after a sentence end,
   say) is dropped: it says nothing, and nothing in the evidence can support it.

Every claim is a :class:`Segment` of the original answer, so its offsets go straight into
the record (``claim.text == answer[start:end]``). Languages without rules (not in the
config) fall back to one claim per sentence.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from indichallu.text.sentseg import Segment, sentences, tokens

MIN_TOKENS = 3
TRAILING = "।॥.?!;:,"
RULES = Path(__file__).resolve().parents[3] / "configs" / "detection" / "decompose.yaml"
MODES = ("split", "sentence")
REVIEW_STATUSES = ("approved", "pending", "unreviewed")


@dataclass(frozen=True)
class Rules:
    """One language's decomposition rules (``configs/detection/decompose.yaml``)."""

    mode: str
    conjunctions: tuple[str, ...] = ()
    leading_demonstratives: tuple[str, ...] = ()
    review: str = "unreviewed"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {self.mode!r}")
        if self.review not in REVIEW_STATUSES:
            raise ValueError(f"review status must be one of {REVIEW_STATUSES}")
        if self.mode == "sentence" and (self.conjunctions or self.leading_demonstratives):
            raise ValueError("a 'sentence' language has no conjunctions or demonstratives")
        if self.mode == "split" and not self.conjunctions:
            raise ValueError("a 'split' language needs conjunctions")
        for word in self.conjunctions + self.leading_demonstratives:
            if word != unicodedata.normalize("NFC", word) or len(tokens(word)) != 1:
                raise ValueError(f"{word!r} must be one NFC word")


SENTENCES = Rules("sentence")


@lru_cache(maxsize=4)
def load_rules(path: str = str(RULES)) -> dict[str, Rules]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {
        lang: Rules(
            mode=entry["mode"],
            conjunctions=tuple(entry.get("conjunctions", ())),
            leading_demonstratives=tuple(entry.get("leading_demonstratives", ())),
            review=entry.get("review", {}).get("status", "unreviewed"),
        )
        for lang, entry in raw.items()
    }


def rules_for(lang: str) -> Rules:
    """The language's rules; one claim per sentence for a language not in the config."""
    return load_rules().get(lang, SENTENCES)


@lru_cache(maxsize=32)
def _separator(conjunctions: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(r"\s+(?:" + "|".join(map(re.escape, conjunctions)) + r")\s+|\s*;\s*")


def _words(text: str, start: int, end: int) -> int:
    """Tokens of ``text[start:end]`` that are not punctuation, so a sentence-final ``।``
    or ``.`` does not count towards ``MIN_TOKENS`` (CodeRabbit on #80)."""
    return sum(1 for t in tokens(text, start, end) if not all(c in TRAILING for c in t.text))


def _has_content(text: str) -> bool:
    """Whether ``text`` holds a letter, a combining mark (Indic vowel signs and the virama are
    marks) or a number (any digit), in any script."""
    return any(unicodedata.category(c)[0] in "LMN" for c in text)


def _trim(text: str, start: int, end: int, rules: Rules) -> tuple[int, int]:
    while start < end and (text[start].isspace() or text[start] in TRAILING):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in TRAILING):
        end -= 1
    toks = tokens(text, start, end)
    if len(toks) > MIN_TOKENS and toks[0].text in rules.leading_demonstratives:
        start = toks[1].start
    return start, end


def _split_points(text: str, start: int, end: int, rules: Rules) -> list[tuple[int, int]]:
    """(cut_start, cut_end) of separators inside [start, end) that may split a claim."""
    if rules.mode != "split":
        return []
    pattern = _separator(rules.conjunctions)
    return [(m.start() + start, m.end() + start) for m in pattern.finditer(text[start:end])]


def decompose(answer: str, lang: str) -> list[Segment]:
    """Claims of ``answer`` as spans of the original answer text."""
    rules = rules_for(lang)
    claims: list[Segment] = []
    for sent in sentences(answer, lang):
        pieces = [(sent.start, sent.end)]
        for cut_start, cut_end in _split_points(answer, sent.start, sent.end, rules):
            head_start, _ = pieces[-1]
            left, right = (head_start, cut_start), (cut_end, sent.end)
            if all(_words(answer, a, b) >= MIN_TOKENS for a, b in (left, right)):
                pieces[-1] = left
                pieces.append(right)
        for a, b in pieces:
            s, e = _trim(answer, a, b, rules)
            if s < e and _has_content(answer[s:e]):
                claims.append(Segment(s, e, answer[s:e]))
    return claims
