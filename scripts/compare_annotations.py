"""Compare two annotators' saves of the same items: a sheet to discuss, and the agreement.

    python scripts/compare_annotations.py --items data/annotations/pilot-hi.jsonl \
        --saves data/annotations/pilot-hi.a1.jsonl data/annotations/pilot-hi.a2.jsonl

Writes next to the items (``data/annotations/``, private): ``<items>.compare.md``, every item
the two label differently, flagged or wrote a note on, with space for the cause (guidelines
§10), and
``<items>.compare.json``, the counts and the D-052 agreement. An existing file is never
replaced, since the sheet is filled in by hand: move it away first.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from indichallu.annotate import core
from indichallu.annotate.compare import comparison_markdown
from indichallu.eval.agreement import agreement

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "data" / "annotations"


def load_saves(path: Path, records: dict) -> tuple[str, dict, dict]:
    """One annotator's pseudonym, latest saves and labelled records by item id."""
    if not path.is_file():
        raise ValueError(f"saves file not found: {path}")
    saves = core.Store(path).latest
    names = {a.annotator for a in saves.values()}
    if len(names) != 1:
        raise ValueError(f"{path}: expected one annotator's saves, found {sorted(names)}")
    if unknown := sorted(set(saves) - set(records)):
        raise ValueError(f"{path}: items not in the items file: {unknown[:5]}")
    return names.pop(), saves, {r.id: r for r in core.labelled_records(records, saves)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--items", type=Path, required=True, help="the items both annotators labelled")
    p.add_argument("--saves", type=Path, nargs=2, required=True, metavar=("A", "B"))
    args = p.parse_args(argv)
    # resolved first: the sheet goes next to the real file, never next to a link to it
    args.items = args.items.resolve()
    if not args.items.is_relative_to(PRIVATE.resolve()):
        p.error(f"the items must be in {PRIVATE}: the sheet is written next to them, private")
    sheet = args.items.with_suffix(".compare.md")
    report = args.items.with_suffix(".compare.json")
    if existing := [str(f) for f in (sheet, report) if f.exists()]:
        p.error(f"{existing} exist and may hold your notes; move them away first")
    try:
        _, records = core.load_items(args.items)
        (name_a, saves_a, a), (name_b, saves_b, b) = (load_saves(f, records) for f in args.saves)
        if name_a == name_b:
            raise ValueError(f"both files are by annotator {name_a!r}")
        text, counts = comparison_markdown(records, (a, b), (saves_a, saves_b), (name_a, name_b))
        result = {
            "items_file": args.items.name,
            "annotators": {"A": name_a, "B": name_b},
            "guidelines": sorted({s.guidelines for s in [*saves_a.values(), *saves_b.values()]}),
            "counts": counts,
            "agreement": agreement(list(a.values()), list(b.values())),
        }
    except (OSError, ValueError) as err:
        p.error(str(err))
    report_text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    for path, content in ((sheet, text), (report, report_text)):
        with path.open("x", encoding="utf-8", newline="\n") as f:  # "x": never replaces a file
            f.write(content)
    print(f"wrote {sheet.name} and {report.name}: {json.dumps(counts, ensure_ascii=False)}")
    if len(result["guidelines"]) > 1:
        print(f"warning: labelled under different guidelines versions: {result['guidelines']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
