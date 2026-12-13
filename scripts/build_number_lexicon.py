"""Build a number-word lexicon from a Unicode CLDR spell-out file (T46, DECISIONS D-030).

    curl -o hi.xml https://raw.githubusercontent.com/unicode-org/cldr/release-49/common/rbnf/hi.xml
    python scripts/build_number_lexicon.py --xml hi.xml --lang hi --release release-49

Reads the ``%spellout-cardinal`` rules: ``N: word;`` gives the word for N (0-99 in Hindi),
``N: << word[ >>];`` gives a scale word (सौ, हज़ार, लाख, ...). Writes
``configs/numbers/<lang>.yaml`` with the source URL, release, SHA-256 and licence, so the
lexicon is reproducible and never typed by hand.

``--rbnf`` (Tamil, Telugu, Kannada, Malayalam: number words joined from pieces, D-039)
stores the CLDR spell-out rules themselves, which the numeric verifier runs
(:mod:`indichallu.text.rbnf`), and derives the single words for 0-99, the scale words,
and the decimal and negative words from them.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_date_lexicon import dump  # noqa: E402  (invisible characters as escapes, D-015)

from indichallu.text.rbnf import Speller  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/unicode-org/cldr/{release}/common/rbnf/{lang}.xml"
WORD = re.compile(r"^(\d+):\s*([^<>=%;\[\]]+?);$")
SCALE = re.compile(r"^(\d+):\s*<<\s*([^<>=%;\[\]]+?)\[\s*>>\];$")
SPECIAL = {"x.x": "decimal", "-x": "negative"}


def parse_cardinal(xml: str) -> dict:
    """Units, scales and the decimal/negative words of ``%spellout-cardinal``."""
    m = re.search(r"%spellout-cardinal:\n(.*?)(?:\n%|\]\]>)", xml, re.S)
    if not m:
        raise ValueError("no %spellout-cardinal rule set")
    units: dict[str, int] = {}
    scales: dict[str, int] = {}
    special: dict[str, str] = {}
    for line in (ln.strip() for ln in m.group(1).splitlines()):
        if w := WORD.match(line):
            units[w.group(2).strip()] = int(w.group(1))
        elif s := SCALE.match(line):
            scales[s.group(2).strip()] = int(s.group(1))
        else:
            key = line.split(":", 1)[0]
            if key in SPECIAL:  # e.g. "x.x: << दशमलव >>;"  "-x: ऋण >>;"
                special[SPECIAL[key]] = re.sub(r"[<>;]", "", line.split(":", 1)[1]).strip()
    return {"units": units, "scales": scales, **special}


RULESETS = ("%spellout-cardinal", "%spellout-numbering")
SCALES = (100, 1000, 100_000, 10_000_000, 10**9, 10**11)  # ..., crore, arab, kharab


def spellout_rules(xml: str) -> str:
    m = re.search(r'type="SpelloutRules">\s*<rbnfRules><!\[CDATA\[\n?(.*?)\]\]>', xml, re.S)
    if not m:
        raise ValueError("no SpelloutRules block")
    return m.group(1)


def parse_rbnf(xml: str) -> dict:
    """Units, scales and special words derived from the rules, plus the rules themselves.

    Units: every value 0-99 that a rule set spells as one word. Scales (hundred to kharab):
    the last word of "2 x scale" when the words before it spell 2 (Telugu రెండు వేల -> వేల),
    and the last word of "1 x scale" when it is one word (Tamil ஆயிரம்) or follows one word
    for "one" (Telugu ఒక లక్ష -> లక్ష), so "5 லட்சம்" with digits still reads as 500000.
    The words are written as CLDR writes them (NFC), not as folded keys.
    """
    import unicodedata

    rules = spellout_rules(xml)
    nfc = lambda s: unicodedata.normalize("NFC", s)  # noqa: E731
    sp = Speller(rules)
    rulesets = [rs for rs in RULESETS if rs in sp.rules]
    if "%spellout-cardinal" not in rulesets:
        raise ValueError("no %spellout-cardinal rule set")
    units: dict[str, int] = {}
    for rs in rulesets:
        for n in range(100):
            word = nfc(sp.format(n, rs))
            if " " not in word and units.setdefault(word, n) != n:
                raise ValueError(f"{word} spells both {units[word]} and {n}")
    scales: dict[str, int] = {}
    for rs in rulesets:
        for s in SCALES:
            for k in (1, 2):
                words = nfc(sp.format(k * s, rs)).split(" ")
                # one x scale: the scale word alone, or after the rules' word for "one", which
                # need not be the standalone one (Telugu ఒక లక్ష, ఒకటి; CodeRabbit on #60)
                if (k == 1 and len(words) <= 2) or (
                    len(words) > 1 and " ".join(words[:-1]) == nfc(sp.format(k, rs))
                ):
                    if words[-1] not in units:
                        scales.setdefault(words[-1], s)
    special = parse_cardinal(xml)
    return {
        "units": units,
        "scales": scales,
        **{k: special[k] for k in ("decimal", "negative") if k in special},
        "rbnf": {"rulesets": rulesets, "rules": rules},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--xml", type=Path, required=True)
    p.add_argument("--lang", required=True)
    p.add_argument("--release", required=True, help="CLDR git tag, e.g. release-49")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--rbnf", action="store_true", help="store and run the CLDR rules (D-039)")
    args = p.parse_args(argv)
    raw = args.xml.read_bytes()
    lex = (parse_rbnf if args.rbnf else parse_cardinal)(raw.decode("utf-8"))
    if args.rbnf:
        if not set(range(10)) <= set(lex["units"].values()):
            raise SystemExit("the rules spell some digit 0-9 with more than one word")
    elif sorted(lex["units"].values()) != list(range(len(lex["units"]))):
        raise SystemExit(f"units are not 0..n-1: {sorted(lex['units'].values())[:5]}...")
    doc = {
        "source": f"Unicode CLDR {args.release}, common/rbnf/{args.lang}.xml, %spellout-cardinal",
        "url": URL.format(release=args.release, lang=args.lang),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "licence": "Unicode-DFS-2016",
        **lex,
    }
    out = args.out or ROOT / "configs" / "numbers" / f"{args.lang}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = "# Generated by scripts/build_number_lexicon.py; do not edit by hand.\n"
    out.write_text(header + dump(doc), "utf-8")  # e.g. ZWJ in Marathi CLDR words (D-015)
    print(f"wrote {out}: {len(lex['units'])} unit words, {len(lex['scales'])} scale words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
