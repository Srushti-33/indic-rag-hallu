"""A small interpreter for CLDR rule-based number formatting (RBNF) spell-out rules (T54).

Tamil, Telugu, Kannada and Malayalam number words are built by joining pieces: Tamil
``20: இருபத[்த>%%spellout-cardinal-tens-compound>|ு];`` gives இருபது for 20 and
இருபத்தொரு for 21, Malayalam gives ഇരുപത്തിയഞ്ച് for 25. A table of single words, as for
Hindi, cannot hold them, so the language's CLDR rules are run instead:

* :meth:`Speller.format` writes a whole number out with a rule set, as CLDR defines it;
* :meth:`Speller.longest` reads the longest number phrase at the start of a word list back
  into its value. Every candidate is checked by spelling the value out again and comparing,
  so a phrase is read as ``n`` only if CLDR spells ``n`` exactly that way.

Supported syntax, which covers the four languages' ``%spellout-cardinal`` and
``%spellout-numbering`` rule sets in CLDR release 49: literal text; ``<<`` and ``>>``
(quotient and remainder by the rule's divisor, in the same rule set) and their
``<%rs<`` / ``>%%rs>`` forms in another rule set; ``=%rs=`` (the whole value in another rule
set); optional text ``[a]`` and ``[a|b]`` (``a`` when the remainder is not zero, else ``b``).
Rules for negatives, fractions, infinity and decimal patterns (``=#,##0=``) are skipped:
the numeric verifier reads signs and decimals itself.

Text and rules are compared after :func:`indichallu.detection.typed.numeric.fold`-style
keys supplied by the caller, in canonical decomposition (NFD), so pieces join the same way
whichever composition the text uses.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache

MAX_VALUE = 10**15  # larger values are written with CLDR's decimal-pattern rules (skipped)
_DEPTH = 24
_HEADER = re.compile(r"^(%%?[\w-]+):$")
_SUB = re.compile(r"([<>=])(%%?[\w-]+)?\1")


@dataclass(frozen=True)
class Sub:
    kind: str  # "<" quotient, ">" remainder, "=" whole value
    ruleset: str | None  # None: the rule's own rule set


@dataclass(frozen=True)
class Opt:
    then: tuple  # parts when the remainder is not zero
    otherwise: tuple  # parts when it is zero


@dataclass(frozen=True)
class Rule:
    base: int
    divisor: int
    parts: tuple
    upper: int  # the next rule's base (exclusive), or MAX_VALUE + 1

    def has(self, kind: str) -> bool:
        return any(_has(p, kind) for p in self.parts)


def _has(part, kind: str) -> bool:
    if isinstance(part, Sub):
        return part.kind == kind
    if isinstance(part, Opt):
        return any(_has(p, kind) for p in (*part.then, *part.otherwise))
    return False


def _template(text: str, key: Callable[[str], str]) -> tuple:
    """Parse a rule's text into literal strings, :class:`Sub` and :class:`Opt` parts."""

    def parse(i: int, stop: str) -> tuple[list, int]:
        parts: list = []
        lit = ""
        while i < len(text) and text[i] not in stop:
            c = text[i]
            if c == "[":
                if lit:
                    parts.append(lit)
                    lit = ""
                then, i = parse(i + 1, "|]")
                otherwise: list = []
                if text[i] == "|":
                    otherwise, i = parse(i + 1, "]")
                parts.append(Opt(tuple(then), tuple(otherwise)))
                i += 1  # "]"
                continue
            m = _SUB.match(text, i) if c in "<>=" else None
            if m:
                if lit:
                    parts.append(lit)
                    lit = ""
                parts.append(Sub(m.group(1), m.group(2)))
                i = m.end()
                continue
            lit += c
            i += 1
        if lit:
            parts.append(lit)
        return [key(re.sub(r"\s+", " ", p)) if isinstance(p, str) else p for p in parts], i

    parts, _ = parse(0, "")
    return tuple(parts)


def parse_rules(text: str, key: Callable[[str], str] = lambda s: s) -> dict[str, list[Rule]]:
    """Rule sets of a CLDR ``<rbnfRules>`` block: name -> rules sorted by base value."""
    raw: dict[str, list[tuple[int, tuple]]] = {}
    current = None
    for line in (ln.strip() for ln in text.splitlines()):
        if not line:
            continue
        if h := _HEADER.match(line):
            current = h.group(1)
            raw[current] = []
            continue
        if current is None or ":" not in line or not line.endswith(";"):
            continue
        base, body = line[:-1].split(":", 1)
        body = body.strip()
        if not base.strip().isdigit() or "#" in body or "0.0" in body:
            continue  # -x, x.x, Inf, NaN and decimal-pattern rules
        value = int(base)
        if value > MAX_VALUE:
            continue
        raw[current].append((value, _template(body, key)))
    out: dict[str, list[Rule]] = {}
    for name, rules in raw.items():
        rules.sort(key=lambda r: r[0])
        out[name] = [
            Rule(
                base=b,
                divisor=10 ** (len(str(b)) - 1) if b else 1,
                parts=parts,
                upper=rules[k + 1][0] if k + 1 < len(rules) else MAX_VALUE + 1,
            )
            for k, (b, parts) in enumerate(rules)
        ]
    return out


class Speller:
    """Spell numbers out with CLDR rules and read spelled numbers back."""

    def __init__(self, rules_text: str, key: Callable[[str], str] = lambda s: s):
        self.key = key
        self.rules = parse_rules(rules_text, key)
        self._format = lru_cache(maxsize=65536)(self._format_uncached)

    def rule(self, ruleset: str, n: int) -> Rule:
        rules = self.rules[ruleset]
        lo, hi = 0, len(rules)
        while lo < hi:  # last rule whose base <= n
            mid = (lo + hi) // 2
            if rules[mid].base <= n:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            raise ValueError(f"{ruleset} has no rule for {n}")
        return rules[lo - 1]

    def format(self, n: int, ruleset: str = "%spellout-cardinal") -> str:
        """``n`` (0 <= n <= MAX_VALUE) spelled out, in the caller's key form."""
        if not 0 <= n <= MAX_VALUE:
            raise ValueError(f"{n} is out of range")
        return self._format(ruleset, n)

    def _format_uncached(self, ruleset: str, n: int) -> str:
        rule = self.rule(ruleset, n)
        q, r = divmod(n, rule.divisor)
        return "".join(self._render(p, ruleset, n, q, r) for p in rule.parts)

    def _render(self, part, ruleset: str, n: int, q: int, r: int) -> str:
        if isinstance(part, str):
            return part
        if isinstance(part, Opt):
            return "".join(
                self._render(p, ruleset, n, q, r) for p in (part.then if r else part.otherwise)
            )
        value = {"<": q, ">": r, "=": n}[part.kind]
        return self._format(part.ruleset or ruleset, value)

    # -- reading ------------------------------------------------------------------------

    def match(self, text: str, ruleset: str) -> dict[int, int]:
        """Every prefix of ``text`` that spells a number with ``ruleset``: end -> value
        (the smallest value, if two spell the same)."""
        memo: dict = {}
        out: dict[int, int] = {}
        for end, value in self._match(text, 0, ruleset, MAX_VALUE, memo, 0):
            if end not in out or value < out[end]:
                out[end] = value
        return out

    def _match(self, text: str, pos: int, ruleset: str, maxval: int, memo: dict, depth: int):
        k = (pos, ruleset, maxval)
        if k in memo:
            return memo[k]
        if depth > _DEPTH:
            return set()
        memo[k] = set()  # a cycle back to this state finds nothing
        found: set[tuple[int, int]] = set()
        for rule in self.rules.get(ruleset, ()):
            if rule.base > maxval:
                break
            for end, q, r, w in self._parts(
                text, pos, rule.parts, rule, ruleset, maxval, memo, depth
            ):
                n = self._value(rule, q, r, w)
                if n is None or not rule.base <= n < rule.upper or n > maxval:
                    continue
                try:
                    if self._format(ruleset, n) == text[pos:end]:
                        found.add((end, n))
                except (ValueError, KeyError, RecursionError):  # pragma: no cover - bad rules
                    continue
        memo[k] = found
        return found

    @staticmethod
    def _value(rule: Rule, q: int | None, r: int | None, w: int | None) -> int | None:
        if w is not None:
            return w
        if q is not None:
            return q * rule.divisor + (r or 0)
        if r is not None:
            return rule.base // rule.divisor * rule.divisor + r
        return rule.base  # literal text only

    def _parts(self, text, pos, parts, rule, ruleset, maxval, memo, depth):
        """States (end, quotient, remainder, whole) after matching ``parts`` from ``pos``."""
        states = {(pos, None, None, None)}
        for part in parts:
            nxt = set()
            for p, q, r, w in states:
                if isinstance(part, str):
                    if text.startswith(part, p):
                        nxt.add((p + len(part), q, r, w))
                elif isinstance(part, Opt):
                    for branch in (part.then, part.otherwise):
                        for state in self._parts(
                            text, p, branch, rule, ruleset, maxval, memo, depth
                        ):
                            e, q2, r2, w2 = state
                            nxt.add(
                                (
                                    e,
                                    q if q2 is None else q2,
                                    r if r2 is None else r2,
                                    w if w2 is None else w2,
                                )
                            )
                else:
                    sub_rs = part.ruleset or ruleset
                    if part.kind == "<":
                        bound = (min(rule.upper - 1, maxval)) // rule.divisor
                    elif part.kind == ">":
                        bound = rule.divisor - 1
                    else:
                        bound = min(rule.upper - 1, maxval)
                    for e, v in self._match(text, p, sub_rs, bound, memo, depth + 1):
                        if part.kind == "<":
                            nxt.add((e, v, r, w))
                        elif part.kind == ">":
                            nxt.add((e, q, v, w))
                        else:
                            nxt.add((e, q, r, v))
            states = nxt
            if not states:
                break
        return states

    def longest(self, words: Sequence[str], rulesets: Sequence[str]) -> tuple[int, int] | None:
        """The longest number phrase at the start of ``words`` (already split into words):
        (words used, value), or None."""
        keys = [self.key(w) for w in words]
        if not keys or not keys[0] or keys[0][0] not in self._initials:
            return None
        text = " ".join(keys)
        ends = {}
        pos = 0
        for i, k in enumerate(keys):
            pos += len(k)
            ends[pos] = i + 1
            pos += 1
        best: tuple[int, int] | None = None
        for rs in rulesets:
            for end, value in self.match(text, rs).items():
                if end in ends and (best is None or ends[end] > best[0]):
                    best = (ends[end], value)
        return best

    @property
    def _initials(self) -> frozenset[str]:
        """First characters a spelled number can start with: a number's text starts with
        the text of its highest rule, whose leading part is a literal or a smaller number."""
        cached = getattr(self, "_initials_cache", None)
        if cached is None:
            sample = set(range(1000))
            sample |= {k * 10**e for k in range(1, 10) for e in range(3, 16)}
            found: set[str] = set()
            for rs in self.rules:
                for n in sample:
                    try:
                        found.add(self._format(rs, n)[:1])
                    except (ValueError, KeyError):  # a helper rule set with no rule for n
                        continue
                    except RecursionError:  # rule sets that refer to each other: skip the set
                        break
            cached = frozenset(found - {""})
            self._initials_cache = cached
        return cached
