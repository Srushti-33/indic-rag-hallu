"""Build a date lexicon from Unicode CLDR locale data (T47, DECISIONS D-030).

    curl -o hi.xml https://raw.githubusercontent.com/unicode-org/cldr/release-49/common/main/hi.xml
    curl -o hi-rbnf.xml https://raw.githubusercontent.com/unicode-org/cldr/release-49/common/rbnf/hi.xml
    python scripts/build_date_lexicon.py --xml hi.xml --rbnf hi-rbnf.xml --lang hi \
        --release release-49

From ``common/main/<lang>.xml`` (Gregorian calendar) it takes:

* month names: format and stand-alone, **wide** width only (abbreviations such as "अग॰" and
  one-letter narrow forms are too ambiguous to match in running text);
* weekday names: wide width only (the abbreviations बुध, गुरु, शुक्र are also ordinary words);
* era names and abbreviations, including ``alt="variant"`` forms: type 0 -> ``bce``,
  type 1 -> ``ce``.

``↑↑↑`` (CLDR's "inherit from the parent") and aliased widths are skipped. With ``--rbnf``
it also reads the spelled-out ordinals (``%spellout-ordinal-*``: irregular words such as
पहली, and the suffix after a cardinal such as वीं) and the digit-ordinal suffixes, used for
centuries ("अठारहवीं सदी", "17वीं सदी").

Writes ``configs/dates/<lang>.yaml`` with each source's URL, SHA-256 and the SPDX licence
read from the file itself, so the lexicon is reproducible and never typed by hand. Forms that
CLDR lacks (e.g. ई.पू., सदी) live in the hand-maintained ``configs/dates/manual.yaml``.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/unicode-org/cldr/{release}/common/{kind}/{lang}.xml"
INHERIT = "↑↑↑"
WEEKDAYS = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")
ERAS = {"0": "bce", "1": "ce"}
SPDX = re.compile(r"SPDX-License-Identifier:\s*(\S+)")


def _invisible(ch: str) -> bool:
    return unicodedata.category(ch) == "Cf"  # e.g. ZWNJ in Malayalam CLDR names


class _Dumper(yaml.SafeDumper):
    """Double-quotes strings that hold an invisible character, so it can be escaped."""


_Dumper.add_representer(
    str,
    lambda d, s: d.represent_scalar(
        "tag:yaml.org,2002:str", s, style='"' if any(map(_invisible, s)) else None
    ),
)


def dump(doc: dict) -> str:
    """YAML with invisible characters written as \\uXXXX escapes (tests/test_source_hygiene)."""
    text = yaml.dump(doc, Dumper=_Dumper, allow_unicode=True, sort_keys=False)
    return "".join(f"\\u{ord(c):04X}" if _invisible(c) else c for c in text)


def spdx(raw: str) -> str:
    m = SPDX.search(raw[:2000])
    if not m:
        raise ValueError("no SPDX-License-Identifier in the file header")
    return m.group(1)


def _add(bucket: list[str], text: str | None) -> None:
    text = (text or "").strip()
    if text and text != INHERIT and text not in bucket:
        bucket.append(text)


def parse_calendar(xml: str) -> dict:
    """Wide month and weekday names and era names of the Gregorian calendar."""
    root = ET.fromstring(xml)
    cal = root.find(".//calendars/calendar[@type='gregorian']")
    if cal is None:
        raise ValueError("no Gregorian calendar")
    months: dict[int, list[str]] = {n: [] for n in range(1, 13)}
    for width in cal.findall("months/monthContext/monthWidth[@type='wide']"):
        for m in width.findall("month"):
            _add(months[int(m.get("type"))], m.text)
    weekdays: dict[str, list[str]] = {d: [] for d in WEEKDAYS}
    for width in cal.findall("days/dayContext/dayWidth[@type='wide']"):
        for d in width.findall("day"):
            _add(weekdays[d.get("type")], d.text)
    eras: dict[str, list[str]] = {"bce": [], "ce": []}
    for tag in ("eraNames", "eraAbbr"):
        for e in cal.findall(f"eras/{tag}/era"):
            if e.get("type") in ERAS:
                _add(eras[ERAS[e.get("type")]], e.text)
    if not all(months.values()) or not all(weekdays.values()):
        raise ValueError("missing wide month or weekday names")
    return {"months": months, "weekdays": weekdays, "eras": eras}


_IRREGULAR = re.compile(r"^(\d+):\s*([^<>=%;$\[\]{}]+?);$")
_SUFFIX = re.compile(r"^\d+:\s*=%spellout-cardinal=([^;]+);$")
_DIGIT_SUFFIXES = re.compile(r"\$\(ordinal,([^)]*)\)\$")


def parse_ordinals(xml: str) -> dict:
    """Irregular ordinal words (1-6 in Hindi), the suffix after a spelled-out cardinal
    (अठारह + वाँ/वें/वी) and the suffixes after digits (1ला, 17वीँ)."""
    words: dict[str, int] = {}
    suffixes: list[str] = []
    digit_suffixes: list[str] = []
    for block in re.findall(r"%spellout-ordinal[\w-]*:\n(.*?)(?=\n%|\]\]>)", xml, re.S):
        for line in (ln.strip() for ln in block.splitlines()):
            if s := _SUFFIX.match(line):
                _add(suffixes, s.group(1))
            elif w := _IRREGULAR.match(line):
                if int(w.group(1)) > 0:  # skip the "zeroth" form
                    words[w.group(2).strip()] = int(w.group(1))
    for group in _DIGIT_SUFFIXES.findall(xml):  # one{ला}two{रा}...other{वाँ}
        for suffix in re.findall(r"\{([^}]*)\}", group):
            _add(digit_suffixes, suffix)
    if not words or not suffixes or not digit_suffixes:
        raise ValueError("no %spellout-ordinal / %digits-ordinal rules")
    return {"words": words, "suffixes": suffixes, "digit_suffixes": digit_suffixes}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--xml", type=Path, required=True, help="CLDR common/main/<lang>.xml")
    p.add_argument("--rbnf", type=Path, default=None, help="CLDR common/rbnf/<lang>.xml")
    p.add_argument("--lang", required=True)
    p.add_argument("--release", required=True, help="CLDR git tag, e.g. release-49")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    raw = args.xml.read_bytes()
    text = raw.decode("utf-8")
    sources = [
        {
            "url": URL.format(release=args.release, kind="main", lang=args.lang),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "licence": spdx(text),
        }
    ]
    doc: dict = {"lang": args.lang, "release": args.release, "sources": sources}
    doc.update(parse_calendar(text))
    if args.rbnf:
        rraw = args.rbnf.read_bytes()
        rtext = rraw.decode("utf-8")
        sources.append(
            {
                "url": URL.format(release=args.release, kind="rbnf", lang=args.lang),
                "sha256": hashlib.sha256(rraw).hexdigest(),
                "licence": spdx(rtext),
            }
        )
        doc["ordinals"] = parse_ordinals(rtext)

    out = args.out or ROOT / "configs" / "dates" / f"{args.lang}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = "# Generated by scripts/build_date_lexicon.py; do not edit by hand.\n"
    out.write_text(header + dump(doc), "utf-8")
    n_months = sum(len(v) for v in doc["months"].values())
    print(f"wrote {out}: {n_months} month names, {sum(map(len, doc['eras'].values()))} era names")
    return 0


if __name__ == "__main__":
    sys.exit(main())
