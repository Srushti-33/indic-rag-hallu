"""Typed error injection with known spans (M0 task T28; CLAUDE.md §4.4 "typed injection").

Each injector takes a faithful sentence and returns a changed sentence plus the exact span
(on the NEW sentence) and the error type, or ``None`` if it doesn't apply:

* :func:`inject_temporal`: a year (1000-2099) shifted by 1-30 years, or a month name
  swapped for another month of the same language -> TEMPORAL;
* :func:`inject_numerical`: a non-year integer changed to a different positive value ->
  NUMERICAL.

* :func:`inject_entity`: a name found by the NER model (IndicNER) swapped for another name
  of the same label from a pool built over other passages (:func:`entity_pool`) and absent
  from the evidence -> LOCATION for places, ENTITY for people and organisations (T49).

Numbers keep their digit script: "२१" becomes e.g. "२७", never "27". Numbers written with
separators (``1,00,000``, ``3.5``) are left alone in M0. Everything is driven by a seeded
``random.Random``.

Month names by language (T54, DECISIONS D-046):

* **Hindi** keeps the M0 table and matching (:data:`MONTHS`), so the Hindi pilots of M0 and
  M1 are rebuilt byte for byte;
* every **other language** uses its Unicode CLDR month names (``configs/dates/<lang>.yaml``),
  found where the TEMPORAL verifier finds them (``temporal.extract_dates``).
  Only a month written as a whole word is swapped: with a case suffix in the same word
  (Marathi "जानेवारीत", Tamil "ஆகஸ்ட்டில்", where the suffix doubles the last consonant)
  a swapped name would make a word the language doesn't have. A name shorter than
  :data:`SHORT_MONTH` characters, i.e. "May" in most of these languages (मे, মে, મે, ਮਈ, மே),
  counts only inside a date, next to a day or a year: Gujarati મે is also a common spelling
  of મેં ("I"), so a short word that only looks like a month is never relabelled TEMPORAL.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path

import yaml

from indichallu.data.schema import SpanType
from indichallu.detection.aggregate import HINDI_MONTHS
from indichallu.detection.typed.entity import NERSpan, name_in, name_key, same_name
from indichallu.detection.typed.numeric import fold
from indichallu.detection.typed.temporal import DATES, extract_dates
from indichallu.text.numerals import indic_digit_table, to_ascii_digits

PLAIN_INT = re.compile(r"(?<![\d.,])\d+(?![\d.,]*\d)")
MONTHS = tuple(m for m in HINDI_MONTHS if m not in ("फ़रवरी", "सितम्बर", "अक्तूबर", "नवम्बर", "दिसम्बर"))
CANONICAL_MONTH = {
    "फ़रवरी": "फरवरी",
    "सितम्बर": "सितंबर",
    "अक्तूबर": "अक्टूबर",
    "नवम्बर": "नवंबर",
    "दिसम्बर": "दिसंबर",
}
SHORT_MONTH = 3  # month names shorter than this (folded) are months only inside a date


@dataclass(frozen=True)
class Injection:
    text: str  # the changed sentence
    start: int  # span of the injected value in ``text``
    end: int
    type: SpanType
    original: str  # the value it replaced
    replacement: str


def _numbers(text: str) -> list[tuple[int, int, int]]:
    """(start, end, value) of plain integers in any digit script (offsets are 1:1)."""
    ascii_text = to_ascii_digits(text).text
    return [(m.start(), m.end(), int(m.group())) for m in PLAIN_INT.finditer(ascii_text)]


def _in_script_of(value: int, original: str) -> str:
    """Write ``value`` in the digit script of ``original`` (ASCII if it was ASCII)."""
    table = indic_digit_table()
    native = next((ch for ch in original if ch in table), None)
    digits = str(value)
    if native is None:
        return digits
    zero = ord(native) - int(table[native])
    return "".join(chr(zero + int(d)) for d in digits)


def _replace(text: str, start: int, end: int, new: str, typ: SpanType) -> Injection:
    out = text[:start] + new + text[end:]
    return Injection(out, start, start + len(new), typ, text[start:end], new)


def is_year(value: int, width: int) -> bool:
    return width == 4 and 1000 <= value <= 2099


@lru_cache(maxsize=16)
def month_forms(lang: str, root: str = str(DATES)) -> dict[int, tuple[str, ...]]:
    """CLDR month names of ``lang`` by month (1-12), as written in its date lexicon; the
    first name of a month is the one an injection writes. Empty without a lexicon."""
    path = Path(root) / f"{lang}.yaml"
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {int(m): tuple(names) for m, names in raw["months"].items()}


def month_mentions(text: str, lang: str) -> list[tuple[int, int, int]]:
    """(start, end, month) of the month names an injection may swap in a non-Hindi ``text``:
    whole words only, and short names only next to a day or a year (module docstring)."""
    exact = {fold(n): m for m, names in month_forms(lang).items() for n in names}
    out = []
    for date in extract_dates(text, lang):
        for f in date.fields:
            if f.name != "month":
                continue
            key = fold(text[f.start : f.end])
            if exact.get(key) != f.value:
                continue  # a case suffix in the same word
            if len(key) < SHORT_MONTH and not {"day", "year"} & date.names:
                continue
            out.append((f.start, f.end, f.value))
    return list(dict.fromkeys(out))  # a span once, whatever extract_dates returns


def inject_temporal(text: str, rng: random.Random, lang: str = "hi") -> Injection | None:
    years = [(s, e, v) for s, e, v in _numbers(text) if is_year(v, e - s)]
    if lang == "hi":  # the M0 table, unchanged (module docstring)
        months = [
            (m.start(), m.end(), m.group())
            for m in re.finditer("|".join(sorted(HINDI_MONTHS, key=len, reverse=True)), text)
        ]
    else:
        months = month_mentions(text, lang)
    options = [("year", y) for y in years] + [("month", m) for m in months]
    if not options:
        return None
    kind, (s, e, v) = rng.choice(options)
    if kind == "year":
        shift = rng.choice([d for d in range(-30, 31) if d != 0])
        return _replace(text, s, e, _in_script_of(v + shift, text[s:e]), SpanType.TEMPORAL)
    if lang == "hi":
        current = CANONICAL_MONTH.get(v, v)
        new = rng.choice([m for m in MONTHS if m != current])
    else:
        forms = month_forms(lang)
        new = forms[rng.choice([m for m in sorted(forms) if m != v])][0]
    return _replace(text, s, e, new, SpanType.TEMPORAL)


def inject_numerical(text: str, rng: random.Random) -> Injection | None:
    nums = [(s, e, v) for s, e, v in _numbers(text) if not is_year(v, e - s)]
    if not nums:
        return None
    s, e, v = rng.choice(nums)
    return _replace(text, s, e, _in_script_of(_other_value(v, rng), text[s:e]), SpanType.NUMERICAL)


def _other_value(v: int, rng: random.Random) -> int:
    """A value in [max(1, v - spread), v + spread], spread = max(2, v // 2), other than v.

    Drawn as an index into that range with ``v`` skipped, never by listing the range: a
    long digit string (an ID or phone number in a passage) would otherwise build a list of
    billions of ints (T63 hit this). ``rng.choice`` over a range draws the same index as over
    a list of the same length, and ``rng.randrange(n)`` draws that same index without
    ``len()``, which overflows past 2**63 (a 20-digit number; CodeRabbit on #102). So every
    pilot built with the list is rebuilt byte for byte.
    """
    spread = max(2, v // 2)
    lo, hi = max(1, v - spread), v + spread
    skip = lo <= v <= hi
    x = lo + rng.randrange(hi - lo + 1 - skip)
    return x + 1 if skip and x >= v else x


def inject(
    text: str, rng: random.Random, prefer: SpanType | None = None, lang: str = "hi"
) -> Injection | None:
    """Try the preferred type first, then the other; None if neither applies."""
    order = [partial(inject_temporal, lang=lang), inject_numerical]
    if prefer is SpanType.NUMERICAL:
        order.reverse()
    for fn in order:
        result = fn(text, rng)
        if result is not None:
            return result
    return None


def entity_pool(names: Iterable[NERSpan]) -> dict[str, list[str]]:
    """Replacement names by NER label, one per :func:`name_key` (so short names that differ
    only in their vowels, राम and रोम, both stay), in first-seen order (so a seeded choice is
    reproducible)."""
    pool: dict[str, list[str]] = {}
    seen: set[tuple[str, str]] = set()
    for n in names:
        key = (n.label, name_key(n.text))
        if key[1] and key not in seen:
            seen.add(key)
            pool.setdefault(n.label, []).append(n.text)
    return pool


def inject_entity(
    text: str,
    rng: random.Random,
    names: Sequence[NERSpan],
    pool: Mapping[str, Sequence[str]],
    evidence: Sequence[str] = (),
) -> Injection | None:
    """Swap one name in ``text`` (``names``: NER spans on ``text``) for a pool name of the
    same label that the ``evidence`` does not contain, so the answer is unsupported by
    construction. None if no name has such a replacement."""
    options = []
    for n in names:
        candidates = [  # not the same name by the verifier's own rule (Codex on #43)
            c
            for c in pool.get(n.label, ())
            if not same_name(c, n.text) and not name_in(c, evidence)
        ]
        if candidates:
            options.append((n, candidates))
    if not options:
        return None
    n, candidates = rng.choice(options)
    return _replace(text, n.start, n.end, rng.choice(candidates), n.type)
