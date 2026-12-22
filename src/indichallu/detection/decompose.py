"""Claim decomposition: answer -> atomic, independently checkable claims (deck slide 17).

A rule-based splitter (DECISIONS D-024, per language D-044) with rules in
``configs/detection/decompose.yaml``:

1. sentences of the ORIGINAL answer (:func:`indichallu.text.sentseg.sentences`);
2. in ``split`` languages, each sentence is split at the language's coordinating
   conjunctions (Hindi: और, तथा, एवं, लेकिन, परंतु/परन्तु, किंतु/किन्तु, जबकि) and at ``;``,
   but only where BOTH sides keep at least ``MIN_TOKENS`` words (punctuation does not
   count), so a noun phrase like
   "राम और श्याम" stays whole; ``sentence`` languages (D-037: bn, kn, ml) keep whole
   sentences. A conjunction listed in ``list_guard`` is NOT a cut point when the clause
   before it ends in the last item of a comma-separated list ("गेंहू, जौ, राई, मटर और ज्वार",
   D-070): the words after the last comma are at most ``max_item_tokens``, and a comma inside
   a number ("1,000") is not a list comma. Without this, a list is cut in two and the first
   half ("… गेंहू, जौ, राई, मटर") is a fragment that no passage supports. A conjunction
   listed in ``verb_cut`` IS a cut point only when the last word before it is a finite verb
   (Marathi D-073, Hindi D-077: "… केली आणि …", not "शिव और वरुण"), found by a list of forms and, in
   Marathi, a few word endings, not by a parser;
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
    list_guard: tuple[str, ...] = ()  # conjunctions not cut after a comma-separated list
    list_item_tokens: int = 2  # longest last list item (words after the last comma)
    verb_cut: tuple[str, ...] = ()  # conjunctions cut only right after a finite verb
    verb_forms: tuple[str, ...] = ()  # whole words that are finite verbs
    verb_endings: tuple[str, ...] = ()  # endings that make a longer word a finite verb
    not_verbs: tuple[str, ...] = ()  # words with such an ending that are not verbs

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {self.mode!r}")
        if self.review not in REVIEW_STATUSES:
            raise ValueError(f"review status must be one of {REVIEW_STATUSES}")
        if self.mode == "sentence" and (self.conjunctions or self.leading_demonstratives):
            raise ValueError("a 'sentence' language has no conjunctions or demonstratives")
        if self.mode == "split" and not self.conjunctions:
            raise ValueError("a 'split' language needs conjunctions")
        if self.list_guard and self.mode != "split":
            raise ValueError("only a 'split' language has a list guard")
        if not set(self.list_guard) <= set(self.conjunctions):
            raise ValueError("list_guard words must be conjunctions of the language")
        if self.list_item_tokens < 1:
            raise ValueError("list_item_tokens must be at least 1")
        if self.verb_cut and self.mode != "split":
            raise ValueError("only a 'split' language has a verb cut")
        if not set(self.verb_cut) <= set(self.conjunctions):
            raise ValueError("verb_cut words must be conjunctions of the language")
        if set(self.verb_cut) & set(self.list_guard):
            raise ValueError("a conjunction is in list_guard or in verb_cut, not in both")
        if self.verb_cut and not self.verb_forms:
            raise ValueError("a verb cut needs verb forms")
        if not self.verb_cut and (self.verb_forms or self.verb_endings or self.not_verbs):
            raise ValueError("verb forms, endings and exceptions need verb_cut words")
        if not all(w.endswith(self.verb_endings) for w in self.not_verbs):
            raise ValueError("a not_verbs word must have one of the verb endings")
        if set(self.not_verbs) & set(self.verb_forms):
            raise ValueError("a word is in verb_forms or in not_verbs, not in both")
        for word in (
            self.conjunctions
            + self.leading_demonstratives
            + self.verb_forms
            + self.verb_endings
            + self.not_verbs
        ):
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
            **_list_guard(lang, entry.get("list_guard")),
            **_verb_cut(lang, entry.get("verb_cut")),
        )
        for lang, entry in raw.items()
    }


def _list_guard(lang: str, block: object) -> dict:
    """The ``list_guard`` block of a language as ``Rules`` arguments; a mapping with only
    ``words`` (a list of strings, no repeats) and ``max_item_tokens`` (an integer)."""
    if block is None:
        return {}
    if not isinstance(block, dict) or set(block) - {"words", "max_item_tokens"}:
        raise ValueError(f"{lang}: list_guard must hold only 'words' and 'max_item_tokens'")
    words = block.get("words", [])
    if not isinstance(words, list) or len(set(words)) != len(words):
        raise ValueError(f"{lang}: list_guard words must be a list without repeats")
    out: dict = {"list_guard": tuple(words)}
    if "max_item_tokens" in block:
        n = block["max_item_tokens"]
        if not isinstance(n, int) or isinstance(n, bool):
            raise ValueError(f"{lang}: max_item_tokens must be an integer")
        out["list_item_tokens"] = n
    return out


def _verb_cut(lang: str, block: object) -> dict:
    """The ``verb_cut`` block of a language as ``Rules`` arguments: a mapping of ``words``,
    ``forms``, ``endings`` and ``not_verbs``, each a list of strings without repeats."""
    if block is None:
        return {}
    names = {
        "words": "verb_cut",
        "forms": "verb_forms",
        "endings": "verb_endings",
        "not_verbs": "not_verbs",
    }
    if not isinstance(block, dict) or set(block) - set(names):
        raise ValueError(f"{lang}: verb_cut must hold only {', '.join(names)}")
    if not block.get("words"):
        raise ValueError(f"{lang}: verb_cut needs words")
    for key, words in block.items():
        if (
            not isinstance(words, list)
            or not all(isinstance(w, str) for w in words)
            or len(set(words)) != len(words)
        ):
            raise ValueError(f"{lang}: verb_cut {key} must be a list of words without repeats")
    return {names[key]: tuple(words) for key, words in block.items()}


def rules_for(lang: str) -> Rules:
    """The language's rules; one claim per sentence for a language not in the config."""
    return load_rules().get(lang, SENTENCES)


@lru_cache(maxsize=32)
def _separator(conjunctions: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile(r"\s+(?P<word>" + "|".join(map(re.escape, conjunctions)) + r")\s+|\s*;\s*")


def _words(text: str, start: int, end: int) -> int:
    """Tokens of ``text[start:end]`` that are not punctuation, so a sentence-final ``।``
    or ``.`` does not count towards ``MIN_TOKENS`` (CodeRabbit on #80)."""
    return sum(1 for t in tokens(text, start, end) if not all(c in TRAILING for c in t.text))


def _content_words(text: str, start: int, end: int) -> int:
    """Tokens of ``text[start:end]`` that hold a letter, mark or number, so a bracket or quote
    standing alone ("(जौ)" is three tokens) is not an item word (CodeRabbit on #150)."""
    return sum(1 for t in tokens(text, start, end) if _has_content(t.text))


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


def _split_points(
    text: str, start: int, end: int, rules: Rules
) -> list[tuple[int, int, str | None]]:
    """(cut_start, cut_end, conjunction) of separators inside [start, end) that may split a
    claim; the conjunction is ``None`` for a ``;``."""
    if rules.mode != "split":
        return []
    pattern = _separator(rules.conjunctions)
    return [
        (m.start() + start, m.end() + start, m.group("word"))
        for m in pattern.finditer(text[start:end])
    ]


def _last_list_comma(text: str, start: int, end: int) -> int:
    """Position of the last comma in ``text[start:end]`` that is not a thousands separator
    (a comma with a digit on both sides: 1,000 and 1,00,000, in any script), or -1."""
    comma = text.rfind(",", start, end)
    while comma >= 0:
        between_digits = (
            comma > start
            and text[comma - 1].isdigit()
            and comma + 1 < end
            and text[comma + 1].isdigit()
        )
        if not between_digits:
            return comma
        comma = text.rfind(",", start, comma)
    return -1


def _ends_in_list(text: str, start: int, end: int, rules: Rules) -> bool:
    """Whether ``text[start:end]`` ends in the last item of a comma-separated list: there is a
    comma, an item before it, and at most ``list_item_tokens`` words after it."""
    comma = _last_list_comma(text, start, end)
    if comma < 0:
        return False
    last = _content_words(text, comma + 1, end)
    return 1 <= last <= rules.list_item_tokens and _content_words(text, start, comma) >= 1


def _ends_in_verb(text: str, start: int, end: int, rules: Rules) -> bool:
    """Whether the last word of ``text[start:end]`` is a finite verb by the language's
    ``verb_cut`` lists. An ending counts only on a longer word: "ते" alone is a pronoun."""
    words = [t.text for t in tokens(text, start, end) if _has_content(t.text)]
    if not words:
        return False
    word = unicodedata.normalize("NFC", words[-1])
    if word in rules.verb_forms:
        return True
    return word not in rules.not_verbs and any(
        word.endswith(ending) and word != ending for ending in rules.verb_endings
    )


def decompose(answer: str, lang: str, rules: Rules | None = None) -> list[Segment]:
    """Claims of ``answer`` as spans of the original answer text. ``rules`` replaces the
    language's configured rules, to compare rule sets."""
    rules = rules_for(lang) if rules is None else rules
    claims: list[Segment] = []
    for sent in sentences(answer, lang):
        pieces = [(sent.start, sent.end)]
        for cut_start, cut_end, word in _split_points(answer, sent.start, sent.end, rules):
            head_start, _ = pieces[-1]
            if word in rules.list_guard and _ends_in_list(answer, head_start, cut_start, rules):
                continue  # "A, B और C": one list, not two clauses (D-070)
            if word in rules.verb_cut and not _ends_in_verb(answer, head_start, cut_start, rules):
                continue  # no clause ends here: "A आणि B" is a pair of nouns (D-073)
            left, right = (head_start, cut_start), (cut_end, sent.end)
            if all(_words(answer, a, b) >= MIN_TOKENS for a, b in (left, right)):
                pieces[-1] = left
                pieces.append(right)
        for a, b in pieces:
            s, e = _trim(answer, a, b, rules)
            if s < e and _has_content(answer[s:e]):
                claims.append(Segment(s, e, answer[s:e]))
    return claims
