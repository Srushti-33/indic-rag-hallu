"""Typed TEMPORAL verifier (PLAN T47, contribution C2, DECISIONS D-030).

Reads dates as *fields*, so "10 मई 1857" vs evidence "10 जून 1857" is a month mismatch even
though every number in the claim appears in the evidence (which the NUMERICAL verifier cannot
see). A date mention has some of these fields, each with its offsets in the original text:

* ``day`` (1-31) and ``month`` (1-12): "10 मई, 1857", "24 जनवरी सन 1950", "15/08/1947",
  "1947-08-15" (numeric dates are read day-first, the Indian convention, or ISO);
* ``year``, from context: a number after a month name or a year marker (सन् 1947), a number
  followed by an era (300 ई.पू.), or a plain four-digit number 1000-2099 with a date cue: a
  year follower (1857 में) or a month name after it, or brackets around it ((1857),
  (1067-1070)); a noun, a comma or a sentence end is no cue (1500 लोग, कुल संख्या 1500।);
* ``era`` (``bce`` / ``ce``), only when written; a year without one is compatible with either;
* ``century``: an ordinal before a century word, "17वीं सदी", "१७ वीं सदी", "अठारहवीं सदी";
* ``weekday`` (0 = Sunday), part of the date next to it when one is: "सोमवार, 10 मई 2020".
  The weekday is never computed from the calendar; like every field, it must be in the
  evidence.

Month, weekday and era names and the Hindi ordinals come from Unicode CLDR
(``configs/dates/<lang>.yaml``); the few forms CLDR lacks are in ``configs/dates/manual.yaml``.
Numbers (any digit script, Hindi number words) come from the NUMERICAL verifier's parser.

:func:`check_dates`: a claim date is supported when one evidence date agrees on every field
the claim states (a year also agrees with a century that contains it). Otherwise the mismatch
span covers only the fields that disagree with the closest evidence date, so a swapped month
flags the month, not the whole date.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from indichallu.detection.typed.numeric import NumberMention, extract_numbers, fold
from indichallu.detection.typed.numeric import lexicon as number_lexicon
from indichallu.text.numerals import to_ascii_digits
from indichallu.text.sentseg import tokens

DATES = Path(__file__).resolve().parents[4] / "configs" / "dates"
WEEKDAYS = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")
_ERA_SEPARATORS = r"[\s.॰\-]"
_NUMERIC_DMY = re.compile(r"(?<![\d.,/-])(\d{1,2})([/.-])(\d{1,2})\2(\d{4})(?![\d])")
_NUMERIC_ISO = re.compile(r"(?<![\d.,/-])(\d{4})-(\d{1,2})-(\d{1,2})(?![\d])")
_RANGE_AFTER = re.compile(r"\s*[-–—]\s*\d{4}(?![\d,.])")  # "1067-1070": the partner after
_RANGE_BEFORE = re.compile(r"(?<![\d,.])\d{4}\s*[-–—]\s*$")  # ... and the one before


def _nasal_free(word: str) -> str:
    """Ordinal key: folded, without anusvara. CLDR spells the ordinal suffix वी / वीँ and the
    corpus has both बीसवी and अठारहवीं, so nasalisation is ignored for ordinals only."""
    return fold(word).replace("ं", "")


def _is_word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "LMN"


def _era_pattern(form: str) -> re.Pattern[str]:
    parts = [p for p in re.split(f"{_ERA_SEPARATORS}+", form) if p]
    body = f"{_ERA_SEPARATORS}*".join(re.escape(p) for p in parts)
    return re.compile(body + "[.॰]?")


@dataclass(frozen=True)
class DateLexicon:
    months: dict[str, int]  # folded name -> 1..12
    weekdays: dict[str, int]  # folded name -> 0 (Sunday)..6
    eras: tuple[tuple[re.Pattern[str], str], ...]  # (pattern, "bce" | "ce")
    year_markers: frozenset[str] = frozenset()  # folded
    century_words: frozenset[str] = frozenset()  # folded
    year_followers: frozenset[str] = frozenset()  # folded
    year_coordinators: frozenset[str] = frozenset()  # folded, e.g. और: the next number decides
    genitives: frozenset[str] = frozenset()  # folded का/की/के: a cue only before a period word
    period_words: frozenset[str] = frozenset()  # folded, e.g. बाद, दशक
    # folded follower -> folded words after it that make a count: से -> अधिक, के -> करीब
    comparatives: dict[str, frozenset[str]] = field(default_factory=dict)
    comparative_particles: frozenset[str] = frozenset()  # folded, e.g. भी
    ordinal_words: dict[str, int] | None = None  # nasal-free key -> n
    ordinal_suffixes: tuple[str, ...] = ()  # nasal-free, after a spelled cardinal
    digit_suffixes: tuple[str, ...] = ()  # nasal-free, after digits
    suffixing: bool = True


def _longest_first(suffixes: list[str]) -> tuple[str, ...]:
    return tuple(sorted({_nasal_free(x) for x in suffixes}, key=len, reverse=True))


@lru_cache(maxsize=16)
def date_lexicon(lang: str, root: str = str(DATES)) -> DateLexicon | None:
    path = Path(root) / f"{lang}.yaml"
    if not path.exists():
        return None  # numeric dates and four-digit years only
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    manual_path = Path(root) / "manual.yaml"
    manual = {}
    if manual_path.exists():
        manual = (yaml.safe_load(manual_path.read_text(encoding="utf-8")) or {}).get(lang) or {}
    eras = []
    for era in ("bce", "ce"):
        for form in raw["eras"][era] + manual.get("eras", {}).get(era, []):
            eras.append((_era_pattern(form), era))
    ordinals = raw.get("ordinals") or {}
    comp = manual.get("comparatives") or {}
    return DateLexicon(
        months={fold(n): int(m) for m, names in raw["months"].items() for n in names},
        weekdays={
            fold(n): WEEKDAYS.index(d) for d, names in raw["weekdays"].items() for n in names
        },
        eras=tuple(eras),
        year_markers=frozenset(fold(w) for w in manual.get("year_markers", [])),
        century_words=frozenset(fold(w) for w in manual.get("century_words", [])),
        year_followers=frozenset(fold(w) for w in manual.get("year_followers", [])),
        year_coordinators=frozenset(fold(w) for w in manual.get("year_coordinators", [])),
        genitives=frozenset(fold(w) for w in manual.get("genitives", [])),
        period_words=frozenset(fold(w) for w in manual.get("period_words", [])),
        comparatives={
            fold(f): frozenset(fold(w) for w in words)
            for f, words in (comp.get("followers") or {}).items()
        },
        comparative_particles=frozenset(fold(w) for w in comp.get("particles", [])),
        ordinal_words={_nasal_free(w): n for w, n in ordinals.get("words", {}).items()},
        ordinal_suffixes=_longest_first(ordinals.get("suffixes", [])),
        digit_suffixes=_longest_first(ordinals.get("digit_suffixes", [])),
        suffixing=bool(manual.get("suffixing", True)),
    )


@dataclass(frozen=True)
class DateField:
    name: str  # day | month | year | era | century | weekday
    value: int | str
    start: int
    end: int


@dataclass(frozen=True)
class DateMention:
    """A date in a text: original offsets, the text it covers, and its fields."""

    start: int
    end: int
    text: str
    fields: tuple[DateField, ...]

    def get(self, name: str) -> int | str | None:
        return next((f.value for f in self.fields if f.name == name), None)

    @property
    def names(self) -> frozenset[str]:
        return frozenset(f.name for f in self.fields)


def _mention(text: str, fields: list[DateField], end: int | None = None) -> DateMention:
    start = min(f.start for f in fields)
    stop = max([f.end for f in fields] + ([end] if end is not None else []))
    return DateMention(start, stop, text[start:stop], tuple(sorted(fields, key=lambda f: f.start)))


def _lookup(word: str, names: dict[str, int], suffixing: bool) -> int | None:
    """The month or weekday a word names, if any.

    With ``suffixing``, a name of four or more characters may carry a case suffix in the
    same word: "जानेवारीत", "मार्चमध्ये", Tamil "ஆகஸ்ட்டில்". The suffix must start a new
    syllable, i.e. not with a combining mark (vowel sign, virama, nukta, anusvara): in
    "मार्चिंग" (marching) the vowel sign ि changes the name's last syllable, so it is
    another word, not मार्च + suffix (Codex on #37).
    """
    key = fold(word)
    if key in names:
        return names[key]
    if suffixing:
        for name, value in sorted(names.items(), key=lambda kv: -len(kv[0])):
            if (
                len(name) >= 4
                and key.startswith(name)
                and unicodedata.category(key[len(name)])[0] != "M"
            ):
                return value
    return None


def _era_at(text: str, pos: int, lex: DateLexicon | None) -> DateField | None:
    """An era written right after ``pos`` (spaces allowed): "300 ई.पू.", "1804 ई॰"."""
    if lex is None:
        return None
    p = pos
    while p < len(text) and text[p].isspace():
        p += 1
    best: DateField | None = None
    for pattern, era in lex.eras:
        m = pattern.match(text, p)
        if not m or (m.end() < len(text) and _is_word_char(text[m.end()])):
            continue  # "ई" must not be the start of "ईसाई"
        if best is None or m.end() > best.end:
            best = DateField("era", era, m.start(), m.end())
    return best


def _int(m: NumberMention) -> int | None:
    v = m.value
    return int(v) if v == v.to_integral_value() and v > 0 else None


def _plain_year(m: NumberMention) -> int | None:
    v = _int(m)
    ascii_text = to_ascii_digits(m.text, scope="all").text
    if v is not None and not m.words and ascii_text.isdigit() and len(ascii_text) == 4:
        return v if 1000 <= v <= 2099 else None
    return None


def _ordinal_word(word: str, lex: DateLexicon, units: dict[str, int]) -> int | None:
    """ "अठारहवीं" -> 18, "पहली" -> 1 (CLDR %spellout-ordinal), else None."""
    key = _nasal_free(word)
    if lex.ordinal_words and key in lex.ordinal_words:
        return lex.ordinal_words[key]
    for suffix in lex.ordinal_suffixes:
        if key.endswith(suffix) and key[: -len(suffix)] in units:
            return units[key[: -len(suffix)]]
    return None


def extract_dates(text: str, lang: str) -> list[DateMention]:
    """Every date mention in ``text`` with its fields and original offsets, in order."""
    lex = date_lexicon(lang)
    toks = tokens(text)
    starts = [t.start for t in toks]
    ascii_text = to_ascii_digits(text, scope="all").text  # offsets are 1:1
    out: list[DateMention] = []

    # Numeric dates first; numbers inside them are not read again.
    taken: list[tuple[int, int]] = []
    for pattern, order in ((_NUMERIC_DMY, (1, 3, 4)), (_NUMERIC_ISO, (3, 2, 1))):
        for m in pattern.finditer(ascii_text):
            d, mo, y = (int(m.group(g)) for g in order)
            if not (1 <= d <= 31 and 1 <= mo <= 12):
                continue
            if any(s < m.end() and m.start() < e for s, e in taken):
                continue
            names = ("day", "month", "year")
            fields = [
                DateField(n, v, m.start(g), m.end(g))
                for n, v, g in zip(names, (d, mo, y), order, strict=True)
            ]
            out.append(_mention(text, fields))
            taken.append((m.start(), m.end()))

    nums = [
        n
        for n in extract_numbers(text, lang)
        if not any(s < n.end and n.start < e for s, e in taken)
    ]
    used: set[int] = set()
    starts_at = {n.start: i for i, n in enumerate(nums)}
    ends_at = {n.end: i for i, n in enumerate(nums)}

    def token_index(pos: int) -> int:
        return bisect_right(starts, pos) - 1

    def number_starting(ti: int) -> int | None:
        return starts_at.get(toks[ti].start) if 0 <= ti < len(toks) else None

    def year_context(n: NumberMention) -> bool:
        """Is a plain four-digit number a year? Only with a date cue (Codex on #37): a year
        follower after it ("1857 में", glued "1857में"), a month name after it (Malayalam
        writes "1947 ഒക്ടോബർ"), or brackets around it alone ("(1857)"). A range is one unit,
        judged by what surrounds the whole range: "(1067-1070)" and "1990-1995 में" are years,
        "1400-1500 लोग" is a count. A noun ("1500 लोग"), a comma or a sentence end ("कुल
        संख्या 1500।") is no cue: counts end clauses as often as years do."""
        start, end = n.start, n.end
        if m := _RANGE_AFTER.match(ascii_text, end):
            end = m.end()
        if m := _RANGE_BEFORE.search(ascii_text, 0, start):
            start = m.start()
        p = end
        while p < len(text) and text[p].isspace():
            p += 1
        b = start
        while b > 0 and text[b - 1].isspace():
            b -= 1
        if b > 0 and text[b - 1] == "(" and p < len(text) and text[p] == ")":
            return True
        if lex is None or p == len(text) or not _is_word_char(text[p]):
            return False
        ti = token_index(p)
        word = text[p : toks[ti].end]  # the next word, or the glued remainder
        if fold(word) in lex.year_followers:
            return not comparative_after(fold(word), ti + 1)
        if fold(word) in lex.genitives:
            # "1857 के बाद", "1990 के दशक" are years; "1500 की आबादी" is a count (Codex on #37)
            nxt = ti + 1
            return nxt < len(toks) and fold(toks[nxt].text) in lex.period_words
        if fold(word) in lex.year_coordinators:
            # "1947 और 1950 में": coordinated items share a kind, so the number after the
            # coordinator decides; "1500 और 3000 लोग" are counts (Codex on #37)
            k = number_starting(ti + 1)
            return k is not None and _plain_year(nums[k]) is not None and year_context(nums[k])
        return p > end and _lookup(word, lex.months, lex.suffixing) is not None

    def comparative_after(follower: str, ti: int) -> bool:
        """A follower that builds a quantity phrase makes a count (Codex on #37, twice):
        "1500 से अधिक लोग", "1500 से भी कम" (than), "1500 के करीब लोग" (about). "1857 से
        पहले", "1990 से 1995 तक" and "1857 के बाद" stay years."""
        words = lex.comparatives.get(follower) if lex is not None else None
        if not words:
            return False
        while ti < len(toks) and fold(toks[ti].text) in lex.comparative_particles:
            ti += 1
        return ti < len(toks) and fold(toks[ti].text) in words

    if lex is not None:
        units = {
            _nasal_free(w): v
            for w, v in (number_lexicon(lang).units.items() if number_lexicon(lang) else [])
        }
        for ti, tok in enumerate(toks):
            month = _lookup(tok.text, lex.months, lex.suffixing)
            if month is not None:
                fields = [DateField("month", month, tok.start, tok.end)]
                ni = ends_at.get(toks[ti - 1].end) if ti > 0 else None
                year_first = False
                if ni is not None and ni not in used and (d := _int(nums[ni])) and d <= 31:
                    fields.insert(0, DateField("day", d, nums[ni].start, nums[ni].end))
                    used.add(ni)
                elif ni is not None and ni not in used and _plain_year(nums[ni]) is not None:
                    # year first: "১৯৪৭ আগস্ট", "1947 ഒക്ടോബർ 26" - one date, so the year and
                    # month must be supported together (Codex on #37)
                    y = _int(nums[ni])
                    fields.insert(0, DateField("year", y, nums[ni].start, nums[ni].end))
                    used.add(ni)
                    year_first = True
                if year_first:  # a day may follow the month: "1947 ഒക്ടോബർ 26"
                    ni = number_starting(ti + 1)
                    if ni is not None and ni not in used and (d := _int(nums[ni])) and d <= 31:
                        fields.append(DateField("day", d, nums[ni].start, nums[ni].end))
                        used.add(ni)
                    out.append(_mention(text, fields))
                    continue
                j = ti + 1
                if all(f.name != "day" for f in fields):
                    # month first: "আগস্ট ১৫, ১৯৪৭", "अगस्त 15, 1947": 1-31 right after the
                    # month is the day, unless an era makes it a year (Codex on #37)
                    ni = number_starting(j)
                    if (
                        ni is not None
                        and ni not in used
                        and (d := _int(nums[ni]))
                        and d <= 31
                        and _era_at(text, nums[ni].end, lex) is None
                    ):
                        fields.append(DateField("day", d, nums[ni].start, nums[ni].end))
                        used.add(ni)
                        j = token_index(nums[ni].end - 1) + 1
                if j < len(toks) and toks[j].text == ",":
                    j += 1
                if j < len(toks) and fold(toks[j].text) in lex.year_markers:
                    j += 1
                ni = number_starting(j)
                if ni is not None and ni not in used and (y := _int(nums[ni])) and y <= 9999:
                    fields.append(DateField("year", y, nums[ni].start, nums[ni].end))
                    used.add(ni)
                    if era := _era_at(text, nums[ni].end, lex):
                        fields.append(era)
                out.append(_mention(text, fields))
                continue
            weekday = _lookup(tok.text, lex.weekdays, lex.suffixing)
            if weekday is not None:
                out.append(_mention(text, [DateField("weekday", weekday, tok.start, tok.end)]))
                continue
            # A spelled ordinal before a century word: "अठारहवीं सदी".
            if ti + 1 < len(toks) and fold(toks[ti + 1].text) in lex.century_words:
                n = _ordinal_word(tok.text, lex, units)
                if n is not None and number_starting(ti) is None:
                    fields = [DateField("century", n, tok.start, tok.end)]
                    if era := _era_at(text, toks[ti + 1].end, lex):
                        fields.append(era)
                    out.append(_mention(text, fields, end=toks[ti + 1].end))

    for ni, n in enumerate(nums):
        if ni in used or _int(n) is None:
            continue
        v = _int(n)
        ti = token_index(n.end - 1)
        # A digit ordinal before a century word: "17वीं सदी", "१७ वीं सदी".
        if lex is not None and lex.digit_suffixes and not n.words:
            rest, nxt = text[n.end : toks[ti].end], ti + 1
            if not rest and nxt < len(toks) and _nasal_free(toks[nxt].text) in lex.digit_suffixes:
                rest, nxt = toks[nxt].text, nxt + 1
            if (
                rest
                and _nasal_free(rest) in lex.digit_suffixes
                and nxt < len(toks)
                and fold(toks[nxt].text) in lex.century_words
            ):
                fields = [DateField("century", v, n.start, n.end)]
                if era := _era_at(text, toks[nxt].end, lex):
                    fields.append(era)
                out.append(_mention(text, fields, end=toks[nxt].end))
                continue
        first = token_index(n.start)
        marked = lex is not None and first > 0 and fold(toks[first - 1].text) in lex.year_markers
        era = _era_at(text, n.end, lex)
        plain = _plain_year(n) is not None and year_context(n)
        if marked or era is not None or plain:
            if v > 9999:
                continue
            fields = [DateField("year", v, n.start, n.end)] + ([era] if era else [])
            out.append(_mention(text, fields))
    return _bind_weekdays(text, out)


_TIGHT_GAP = re.compile(r"[\s()]*")  # "10 मई 2020 मंगलवार", "15/08/1947 (शुक्रवार)"
_LOOSE_GAP = re.compile(r"[\s,()\-–—]*")  # "सोमवार, 10 मई 2020"


def _bind_weekdays(text: str, mentions: list[DateMention]) -> list[DateMention]:
    """Join a weekday to the dated day next to it, so the two must be supported together.

    Checked apart, "सोमवार, 10 मई 2020" would pass against evidence that has सोमवार somewhere
    and "10 मई 2020 मंगलवार था" (Codex on #37). Only spaces, brackets, a comma or a dash may
    separate them, and the date must have a day and no weekday yet. A weekday between two dates
    goes to the one it is closest bound to: a date before it with no comma first ("10 मई
    सोमवार, 11 मई मंगलवार"), then a date after it, then a date before it across a comma.
    """
    ms = sorted(mentions, key=lambda m: m.start)

    def free_day(m: DateMention | None) -> bool:
        return m is not None and "day" in m.names and "weekday" not in m.names

    def gap(pattern: re.Pattern[str], a: int, b: int) -> bool:
        return a <= b and pattern.fullmatch(text, a, b) is not None

    out: list[DateMention] = []
    i = 0
    while i < len(ms):
        m = ms[i]
        if m.names == {"weekday"}:
            prev = out[-1] if out and free_day(out[-1]) else None
            nxt = ms[i + 1] if i + 1 < len(ms) and free_day(ms[i + 1]) else None
            if prev and gap(_TIGHT_GAP, prev.end, m.start):
                out[-1] = _mention(text, [*prev.fields, *m.fields])
                i += 1
                continue
            if nxt and gap(_LOOSE_GAP, m.end, nxt.start):
                out.append(_mention(text, [*m.fields, *nxt.fields]))
                i += 2
                continue
            if prev and gap(_LOOSE_GAP, prev.end, m.start):
                out[-1] = _mention(text, [*prev.fields, *m.fields])
                i += 1
                continue
        out.append(m)
        i += 1
    return out


def _century_of(year: int) -> int:
    """The century of a year, in either era: there is no year 0, so CE centuries are 1-100,
    101-200, ... and BCE centuries count back the same way (the 3rd century BCE is 300-201
    BCE). The era itself is compared separately, in :func:`_agreeing`."""
    return (year - 1) // 100 + 1


def _agreeing(c: DateMention, e: DateMention) -> set[str]:
    """The claim fields that the evidence date ``e`` agrees with."""
    ok = {n for n in ("day", "month", "weekday") if c.get(n) is not None and c.get(n) == e.get(n)}
    year, century = c.get("year"), c.get("century")
    if year is not None and e.get("year") == year:
        ok.add("year")
    if century is not None:
        e_year = e.get("year")
        if e.get("century") == century or (e_year is not None and _century_of(e_year) == century):
            ok.add("century")
    c_era, e_era = c.get("era"), e.get("era")
    comparable = e.get("year") is not None or e.get("century") is not None
    if c_era is not None and comparable and (c_era == "bce") == (e_era == "bce"):
        ok.add("era")  # an unwritten evidence era counts as CE
    return ok


@dataclass(frozen=True)
class DateMismatch:
    """A claim date no evidence date supports; the span covers the disagreeing fields."""

    mention: DateMention
    fields: tuple[str, ...]
    start: int
    end: int


@dataclass(frozen=True)
class TemporalCheck:
    matched: tuple[DateMention, ...]
    mismatched: tuple[DateMismatch, ...]

    @property
    def result(self) -> str | None:
        """The schema's ``TypedCheckResult``: None if the claim has no dates."""
        if self.mismatched:
            return "mismatch"
        return "match" if self.matched else None


def check_dates(claim: str, evidence: Sequence[str], lang: str) -> TemporalCheck:
    """Which dates of ``claim`` no evidence date supports, field by field."""
    seen = [m for text in evidence for m in extract_dates(text, lang)]
    matched: list[DateMention] = []
    mismatched: list[DateMismatch] = []
    for c in extract_dates(claim, lang):
        best: set[str] = set()
        for e in seen:
            ok = _agreeing(c, e)
            if ok >= c.names:
                matched.append(c)
                break
            if len(ok) > len(best):
                best = ok  # ties keep the earliest evidence date
        else:
            bad = [f for f in c.fields if f.name not in best]
            mismatched.append(
                DateMismatch(
                    c,
                    tuple(f.name for f in bad),
                    min(f.start for f in bad),
                    max(f.end for f in bad),
                )
            )
    return TemporalCheck(tuple(matched), tuple(mismatched))
