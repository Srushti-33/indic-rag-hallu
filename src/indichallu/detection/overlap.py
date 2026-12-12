"""Evidence-overlap guard (PLAN T65, DECISIONS D-038).

The NLI aligner can give a claim high entailment from passages that have nothing to do with
it: "Facebook के CEO Sundar Pichai हैं।" was entailed at 0.93-0.99 by three Hindi passages
that never mention Facebook (PROGRESS 2026-12-12). That breaks the contract of CLAUDE.md §1
("does the retrieved evidence say this?"), so a lexical check runs beside the NLI scores:

* a claim's **evidence overlap** is the share of its information, weighted by inverse
  document frequency (IDF), whose words occur somewhere in the retrieved passages;
* a claim whose overlap is below ``thresholds.overlap`` cannot be SUPPORTED
  (:func:`indichallu.detection.aggregate.decide`).

IDF comes from a corpus of passages in the claim's language (the TRAIN split in the
evaluation scripts, so no val or test text shapes it). Function words such as के, है or
और occur in nearly every passage and weigh almost nothing, so no stop-word list is needed
for any language. A word the corpus never saw gets the highest weight.

Words are compared as the entity verifier compares names
(:mod:`indichallu.detection.typed.entity`): Indic digits as ASCII, every Indic script
transliterated to Devanagari, spelling variants folded, Latin lower-cased. A claim word
matches an evidence word when their spellings are equal, or, for words with a consonant
skeleton of 4+ characters, when the skeletons are equal, one is a prefix of the other
(inflection and agglutinated suffixes: सरकार / सरकारों, சென்னை / சென்னையில்) or they are at
least :data:`SIMILARITY` similar. Latin-script words only match Latin text (no
romanisation yet), so an answer that writes "ISRO" against a passage that writes "इसरो"
loses that word; D-038 records this limitation.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache

from indichallu.detection.typed.entity import SIMILARITY, skeleton, spelling
from indichallu.text.numerals import to_ascii_digits
from indichallu.text.sentseg import tokens

MIN_SKELETON = 4  # shorter words must be spelt the same (राम vs रोम), as for names


@dataclass(frozen=True)
class Word:
    """A comparable word: its spelling key and consonant skeleton."""

    key: str
    skel: str


@lru_cache(maxsize=65536)
def word(text: str) -> Word | None:
    """The comparable form of one token, or None if it has no letters or digits."""
    key = spelling(to_ascii_digits(text).text)
    if not key:
        return None
    return Word(key, skeleton(key) if not key.isascii() else key)


def words(text: str) -> list[tuple[int, int, Word]]:
    """Comparable words of ``text`` with their offsets."""
    out = []
    for t in tokens(text):
        w = word(t.text)
        if w is not None:
            out.append((t.start, t.end, w))
    return out


class IdfTable:
    """Inverse document frequency of word keys over a corpus of passages.

    ``idf(key) = log((n + 1) / (df + 1))``: 0 for a word in every passage, ``log(n + 1)`` for
    a word in none (smoothed, never negative)."""

    def __init__(self, df: dict[str, int], n_docs: int):
        if n_docs < 1:
            raise ValueError("an IDF table needs at least one passage")
        self.df, self.n_docs = dict(df), n_docs

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> IdfTable:
        df: dict[str, int] = defaultdict(int)
        n = 0
        for text in texts:
            n += 1
            for key in {w.key for _, _, w in words(text)}:
                df[key] += 1
        return cls(df, n)

    def idf(self, key: str) -> float:
        return math.log((self.n_docs + 1) / (self.df.get(key, 0) + 1))


class _Evidence:
    """The words of the evidence, indexed for the match rules."""

    def __init__(self, texts: Sequence[str]):
        self.keys: set[str] = set()
        self.skels: set[str] = set()
        self.by_len: dict[int, set[str]] = defaultdict(set)
        for text in texts:
            for _, _, w in words(text):
                self.keys.add(w.key)
                if len(w.skel) >= MIN_SKELETON:
                    self.skels.add(w.skel)
                    self.by_len[len(w.skel)].add(w.skel)

    def has(self, w: Word) -> bool:
        if w.key in self.keys:
            return True
        s = w.skel
        if len(s) < MIN_SKELETON:
            return False
        if s in self.skels:
            return True
        for length, group in self.by_len.items():
            for e in group:
                shorter, longer = (s, e) if len(s) <= len(e) else (e, s)
                if longer.startswith(shorter):
                    return True
                # 2·min/(a+b) bounds SequenceMatcher's ratio for these lengths, so this skips
                # only pairs that cannot reach SIMILARITY (CodeRabbit on #58)
                bound = 2 * min(length, len(s)) / (length + len(s))
                if bound >= SIMILARITY and SequenceMatcher(None, s, e).ratio() >= SIMILARITY:
                    return True
        return False


@lru_cache(maxsize=256)
def _evidence(texts: tuple[str, ...]) -> _Evidence:
    return _Evidence(texts)


@dataclass(frozen=True)
class Overlap:
    """A claim's evidence overlap: ``score`` in [0, 1] and the claim words (answer offsets)
    that no passage contains, heaviest first."""

    score: float
    missing: tuple[tuple[int, int], ...]


def evidence_overlap(claim: str, evidence: Sequence[str], idf: IdfTable, start: int = 0) -> Overlap:
    """IDF-weighted share of ``claim``'s words found in ``evidence``. A claim with no
    weighted word (only function words, or none at all) has nothing to check: score 1."""
    ev = _evidence(tuple(evidence))
    total = found = 0.0
    missing = []
    for s, e, w in words(claim):
        weight = idf.idf(w.key)
        total += weight
        if ev.has(w):
            found += weight
        elif weight > 0:
            missing.append((weight, start + s, start + e))
    score = 1.0 if total == 0 else found / total
    missing.sort(key=lambda m: (-m[0], m[1]))
    return Overlap(score, tuple((s, e) for _, s, e in missing))
