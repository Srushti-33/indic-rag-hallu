"""Typed NUMERICAL verifier (PLAN T46, contribution C2, DECISIONS D-030).

The M0 pilot showed off-the-shelf NLI entails most answers whose number was changed. This
module reads *values*, not strings, so "२१", "21", "इक्कीस" and "1,00,000" vs "एक लाख"
compare by value:

* digits in any Indic script (via :func:`indichallu.text.numerals.to_ascii_digits`, which
  keeps offsets 1:1), Western (100,000) and Indian (1,00,000) grouping, decimals;
* a digit number followed by scale words: "3 लाख" = 300000, "1.5 करोड़" = 15000000;
* number words from the language's CLDR lexicon (``configs/numbers/<lang>.yaml``, built by
  ``scripts/build_number_lexicon.py``): "दो लाख पचास हज़ार", "तीन सौ बारह".

Words are compared after :func:`fold` (no nukta, chandrabindu → anusvara, nasal consonant
+ virama → anusvara) so CLDR's पाँच / हज़ार / पन्द्रह also match पांच / हजार / पंद्रह.
A bare word for one is not a number: it is usually the article "a" (एक व्यक्ति); "एक लाख"
is. This holds in every language with a lexicon (the lexicon's word for 1: এক, એક, ਇੱਕ).

Lexicons exist for all nine languages (T54). :func:`fold` only folds Devanagari
spelling variants, so Bengali, Gujarati and Gurmukhi words must match the CLDR spelling.

Tamil, Telugu, Kannada and Malayalam number words are joined from pieces (Malayalam
ഇരുപത്തിയഞ്ച് = 25), so their lexicons carry CLDR's spell-out rules, which are run
(:mod:`indichallu.text.rbnf`, D-039): a phrase is read as a number only if CLDR spells that
number exactly so. Spellings CLDR does not produce (Tamil இருபத்தைந்து, where CLDR writes
இருபத்து ஐந்து) are not read.

:func:`check_numbers` lists the claim's numbers whose value appears in none of the evidence
texts. Every mention keeps its offsets into the original claim, for token-level spans.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

import yaml

from indichallu.text.numerals import to_ascii_digits
from indichallu.text.rbnf import Speller
from indichallu.text.sentseg import Segment, tokens

NUMBERS = Path(__file__).resolve().parents[4] / "configs" / "numbers"
_PLAIN = re.compile(r"^\d+(?:\.\d+)?$")
_WESTERN = re.compile(r"^\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_INDIAN = re.compile(r"^\d{1,2}(?:,\d{2})*,\d{3}(?:\.\d+)?$")
# Inside a longer token, a grouped number stays one value ("1,000kg" = 1000, Codex on #36);
# anything else that is not a full group ("1,2", "1,0005") is read as separate runs.
_DIGIT_RUN = re.compile(
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!,?\d)"  # Western: 1,000 / 1,000,000.5
    r"|\d{1,2}(?:,\d{2})*,\d{3}(?:\.\d+)?(?!,?\d)"  # Indian: 1,00,000
    r"|\d+(?:\.\d+)?"
)
_NASALS = "ङञणनम"
_VIRAMA, _NUKTA, _ANUSVARA, _CHANDRABINDU = "्", "़", "ं", "ँ"
_JOINERS = str.maketrans("", "", chr(0x200C) + chr(0x200D))  # ZWNJ, ZWJ
# Malayalam atomic chillu letters -> consonant + virama, the older encoding of the same
# letters (CLDR writes അൻപത്; older text ന + virama + ZWJ, whose ZWJ is dropped above)
_CHILLUS = {"ൺ": "ണ്", "ൻ": "ന്", "ർ": "ര്", "ൽ": "ല്", "ൾ": "ള്", "ൿ": "ക്"}
_CHILLU = str.maketrans(_CHILLUS)
MAX_SPELLED_WORDS = 24  # longest number phrase tried with CLDR rules (10 digits in words)


def fold(word: str) -> str:
    """Spelling-variant key for number, month and weekday words (applied to lexicon and text).

    Zero-width (non-)joiners only change how a word is rendered and are written
    inconsistently (Malayalam CLDR has ഒക്<ZWNJ>ടോബർ, running text often has none), so they
    are dropped, and Malayalam chillu letters are written as consonant + virama; the rest
    folds Devanagari variants.
    """
    w = unicodedata.normalize("NFC", word).translate(_JOINERS).translate(_CHILLU)
    w = w.replace(_NUKTA, "")
    w = unicodedata.normalize("NFD", w).replace(_NUKTA, "")  # NFC may precompose nukta
    w = w.replace(_CHANDRABINDU, _ANUSVARA)
    return re.sub(f"[{_NASALS}]{_VIRAMA}(?=[क-ह])", _ANUSVARA, w)


@dataclass(frozen=True)
class Lexicon:
    units: dict[str, int]  # folded word -> value
    scales: dict[str, int]
    decimal: str | None = None  # folded CLDR decimal word, e.g. दशमलव
    negative: str | None = None  # folded CLDR negative word, e.g. ऋण
    speller: Speller | None = None  # CLDR spell-out rules (ta, te, kn, ml; D-039)
    rulesets: tuple[str, ...] = ()


@lru_cache(maxsize=16)
def lexicon(lang: str, root: str = str(NUMBERS)) -> Lexicon | None:
    path = Path(root) / f"{lang}.yaml"
    if not path.exists():
        return None  # digits only for this language
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Lexicon(
        units={fold(w): v for w, v in raw["units"].items()},
        scales={fold(w): v for w, v in raw["scales"].items()},
        decimal=fold(raw["decimal"]) if raw.get("decimal") else None,
        negative=fold(raw["negative"]) if raw.get("negative") else None,
        speller=Speller(raw["rbnf"]["rules"], fold) if raw.get("rbnf") else None,
        rulesets=tuple(raw["rbnf"]["rulesets"]) if raw.get("rbnf") else (),
    )


_MINUS = {"-", "−"}  # hyphen-minus, minus sign


@dataclass(frozen=True)
class NumberMention:
    """A number in a text: original offsets, the text it covers, and its value."""

    start: int
    end: int
    text: str
    value: Decimal
    words: bool  # written (at least partly) in words


def _whole_number(tok: Segment) -> Decimal | None:
    """The value of a token that is exactly one well-formed number (any Indic digits)."""
    ascii_text = to_ascii_digits(tok.text, scope="all").text  # 1 char -> 1 char
    if _PLAIN.match(ascii_text) or _WESTERN.match(ascii_text) or _INDIAN.match(ascii_text):
        return Decimal(ascii_text.replace(",", ""))
    return None


def _digit_runs(tok: Segment) -> list[tuple[int, int, Decimal]]:
    """Digit runs inside a token that isn't a single number, e.g. "20वीं", "1,000kg", "1,2"."""
    ascii_text = to_ascii_digits(tok.text, scope="all").text
    out = []
    for m in _DIGIT_RUN.finditer(ascii_text):
        try:
            value = Decimal(m.group().replace(",", ""))
            out.append((tok.start + m.start(), tok.start + m.end(), value))
        except InvalidOperation:  # pragma: no cover - the regex only yields valid decimals
            continue
    return out


def _parse_amount(
    toks: list[Segment], i: int, lex: Lexicon | None, signed: bool = False
) -> tuple[int, Decimal, bool] | None:
    """Longest Indian-system amount starting at token ``i``: (tokens used, value, words?).

    A digit number may stand wherever a unit word can, so mixed forms compose: "3 लाख 50
    हज़ार" = 350000, "दो लाख 50 हज़ार" = 250000, "1.5 करोड़" = 15000000. A scale with no
    coefficient means one (लाख = 100000) but an explicit zero stays zero (0 लाख = 0). The
    CLDR decimal word reads the fraction digit by digit: "तीन दशमलव एक चार" = 3.14.
    ``signed``: a sign comes before the amount, so a bare एक is the number ("ऋण एक" = -1),
    not the article. (Codex on #35.)
    """
    total = Decimal(0)
    current: Decimal | None = None  # None = no coefficient yet (not the same as zero)
    prev, words, j = None, False, i
    while j < len(toks):
        digits = _whole_number(toks[j])
        w = fold(toks[j].text) if lex else ""
        # a scale word after a pending coefficient multiplies it ("5 ನೂರು ಸಾವಿರ" = 500000), so
        # the rules do not read it as a number of its own (CodeRabbit on #60)
        pending_scale = current is not None and lex is not None and w in lex.scales
        if digits is None and prev != "unit" and lex and lex.speller and not pending_scale:
            # a whole spelled amount, scales included ("இரண்டு லட்சத்து ஐம்பதாயிரம்")
            spelled = lex.speller.longest(
                [t.text for t in toks[j : j + MAX_SPELLED_WORDS]], lex.rulesets
            )
            if spelled:
                used, v = spelled
                current = Decimal(v) if current is None else current + Decimal(v)
                words, prev, j = True, "unit", j + used
                continue
        if digits is not None or (lex and w in lex.units):
            if prev == "unit":
                break  # "दो तीन" / "2 3" are two numbers (or an approximation), not 23
            v = digits if digits is not None else Decimal(lex.units[w])
            current = v if current is None else current + v
            words |= digits is None
            prev = "unit"
        elif lex and w in lex.scales:
            coefficient = Decimal(1) if current is None else current
            scale = lex.scales[w]
            if scale == 100:
                current = coefficient * 100
                prev = "hundred"
            else:
                total += coefficient * scale
                current, prev = None, "scale"
            words = True
        else:
            break
        j += 1
    if j == i:
        return None
    # CLDR "x.x: << दशमलव >>": the whole part is any amount, scales included, so the
    # decimal may follow a unit or a scale: "तीन सौ दशमलव पाँच" = 300.5 (Codex on #35).
    if lex and lex.decimal and j + 1 < len(toks):
        if fold(toks[j].text) == lex.decimal:
            fraction, k = "", j + 1
            while k < len(toks):
                wk = fold(toks[k].text)
                ascii_k = to_ascii_digits(toks[k].text, scope="all").text
                if wk in lex.units:
                    fraction += str(lex.units[wk])
                elif ascii_k.isdigit():
                    fraction += ascii_k
                else:
                    break
                k += 1
            if fraction:
                current = (current or Decimal(0)) + Decimal(f"0.{fraction}")
                j, words = k, True
    if not signed and j == i + 1 and lex and lex.units.get(fold(toks[i].text)) == 1:
        return None  # a bare word for one (एक, এক, એક, ਇੱਕ) is the article "a", not a number
    return j - i, total + (current if current is not None else Decimal(0)), words


def _sign_at(toks: list[Segment], i: int, text: str, lex: Lexicon | None) -> bool:
    """Is token ``i`` a minus sign (or the CLDR negative word) for the number after it?

    A hyphen counts only when it touches the number and nothing word-like touches it from
    the left, so the range "1990-1995" stays two positive years (Codex on #35).
    """
    if i + 1 >= len(toks):
        return False
    tok, nxt = toks[i], toks[i + 1]
    if tok.text in _MINUS:
        touches_number = nxt.start == tok.end
        glued_left = tok.start > 0 and text[tok.start - 1].isalnum()
        return touches_number and not glued_left
    return bool(lex and lex.negative and fold(tok.text) == lex.negative)


def extract_numbers(text: str, lang: str) -> list[NumberMention]:
    """Every number in ``text`` with its value and original offsets, in order."""
    toks = tokens(text)
    lex = lexicon(lang)
    out: list[NumberMention] = []
    i = 0
    while i < len(toks):
        if _sign_at(toks, i, text, lex):
            parsed = _parse_amount(toks, i + 1, lex, signed=True)
            if parsed:  # "-5", "−5", "ऋण पाँच": the sign is kept and is part of the span
                n, value, words = parsed
                start, end = toks[i].start, toks[i + n].end
                out.append(NumberMention(start, end, text[start:end], -value, words))
                i += n + 1
                continue
            runs = _digit_runs(toks[i + 1])
            if runs and runs[0][0] == toks[i + 1].start:  # "-5kg": digits glued to a unit
                s, e, v = runs[0]
                start = toks[i].start
                out.append(NumberMention(start, e, text[start:e], -v, False))
                out.extend(NumberMention(s, e, text[s:e], v, False) for s, e, v in runs[1:])
                i += 2
                continue
        parsed = _parse_amount(toks, i, lex)
        if parsed:
            n, value, words = parsed
            start, end = toks[i].start, toks[i + n - 1].end
            out.append(NumberMention(start, end, text[start:end], value, words))
            i += n
            continue
        for s, e, v in _digit_runs(toks[i]):
            out.append(NumberMention(s, e, text[s:e], v, False))
        i += 1
    return out


@dataclass(frozen=True)
class NumericCheck:
    """Claim numbers found / not found (by value) in the evidence."""

    matched: tuple[NumberMention, ...]
    mismatched: tuple[NumberMention, ...]

    @property
    def result(self) -> str | None:
        """The schema's ``TypedCheckResult``: None if the claim has no numbers."""
        if self.mismatched:
            return "mismatch"
        return "match" if self.matched else None


def check_numbers(claim: str, evidence: Sequence[str], lang: str) -> NumericCheck:
    """Which numbers of ``claim`` have a value that appears in none of ``evidence``."""
    seen = {m.value for text in evidence for m in extract_numbers(text, lang)}
    nums = extract_numbers(claim, lang)
    return NumericCheck(
        matched=tuple(m for m in nums if m.value in seen),
        mismatched=tuple(m for m in nums if m.value not in seen),
    )
