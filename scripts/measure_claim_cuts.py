"""How a language's claim rules cut stored val answers, for three rule sets (D-073, D-077).

Compares, on the distinct answers of a language's T56 **val** runs: every and-word is a cut
point (the rules before D-070), the list guard (D-070), and the verb cut in
``configs/detection/decompose.yaml``. Writes counts only; whether a cut is right needs a
native speaker, so ``--review`` writes a sheet for one: every cut that the verb cut keeps and a
seeded sample of those it removes.

    python scripts/measure_claim_cuts.py --lang hi --out results/m1/claim_cuts_hi.json \
        --review docs/claim_cuts_hi.md --sample 39

Hindi has 39 removed cuts, so ``--sample 39`` shows all; Marathi's sheet uses the default.
``--review`` overwrites the sheet: do not run it on one that somebody has started to fill in.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import unicodedata
from pathlib import Path

from indichallu.detection.decompose import Rules, decompose, rules_for
from indichallu.languages import load_languages
from indichallu.text.sentseg import Segment, sentences

SEED = 73
CONTEXT = 200  # characters shown on each side of a cut; model answers can repeat endlessly
SHEETS = {  # language -> decision, the demonstratives whose dropping the sheet explains
    "hi": ("D-077", "यह or वह"),
    "mr": ("D-073", "तो or ते"),
}
Cut = tuple[str, int, int]  # answer, end of the claim before the cut, start of the one after


def rule_sets(configured: Rules) -> dict[str, Rules]:
    """The three rule sets; they differ only in how the and-words cut."""
    words = configured.verb_cut
    plain = dataclasses.replace(
        configured, verb_cut=(), verb_forms=(), verb_endings=(), not_verbs=()
    )
    return {
        "every_and_word": plain,
        "list_guard": dataclasses.replace(plain, list_guard=words),
        "verb_cut": configured,
    }


def cuts(answer: str, rules: Rules, lang: str) -> list[Cut]:
    """The cuts inside a sentence (a sentence end is not a cut)."""
    claims = decompose(answer, lang, rules)
    spans = [(s.start, s.end) for s in sentences(answer, lang)]
    return [
        (answer, a.end, b.start)
        for a, b in zip(claims, claims[1:], strict=False)
        if any(start <= a.start and b.end <= end for start, end in spans)
    ]


def missing(cuts_a: list[Cut], cuts_b: list[Cut]) -> list[Cut]:
    """The cuts of ``cuts_a`` that ``cuts_b`` does not make. A cut is known by where the claim
    before it ends: the start of the claim after it can move, because a leading demonstrative
    is dropped only from a long enough claim (CodeRabbit on #165)."""
    places = {(answer, left) for answer, left, _ in cuts_b}
    return [c for c in cuts_a if c[:2] not in places]


def load_answers(runs: Path, lang: str) -> tuple[list[str], list[str]]:
    """Distinct answers of the language's val runs, sorted, and the run folder names."""
    folders = sorted(p for p in runs.glob(f"*-t56-*-{lang}-val-*") if p.is_dir())
    if not folders:
        raise SystemExit(f"no T56 {lang} val run under {runs}")
    answers = set()
    for folder in folders:
        for line in (folder / "records.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["lang"] != lang or record["split"] != "val":
                raise SystemExit(f"{folder.name}: {record['id']} is not a {lang} val record")
            answers.add(record["answer"])
    return sorted(answers), [p.name for p in folders]


def measure(
    answers: list[str], sets: dict[str, Rules], lang: str
) -> tuple[dict, dict[str, list[Cut]]]:
    found = {name: [c for a in answers for c in cuts(a, r, lang)] for name, r in sets.items()}
    before = {a: decompose(a, lang, sets["every_and_word"]) for a in answers}
    counts = {
        name: {
            "cuts": len(found[name]),
            "claims": sum(len(decompose(a, lang, r)) for a in answers),
            "answers_changed": sum(decompose(a, lang, r) != before[a] for a in answers),
            "cuts_removed": len(missing(found["every_and_word"], found[name])),
            "cuts_added": len(missing(found[name], found["every_and_word"])),
        }
        for name, r in sets.items()
    }
    return counts, found


def context(answer: str, sent: Segment, left: int, right: int) -> tuple[int, int]:
    """The part of the sentence shown around a cut: at most ``CONTEXT`` characters on each side,
    and no word cut in two."""
    a, b = max(sent.start, left - CONTEXT), min(sent.end, right + CONTEXT)
    while sent.start < a < left and not answer[a - 1].isspace():
        a += 1
    while right < b < sent.end and not answer[b].isspace():
        b -= 1
    return a, b


def visible(text: str) -> str:
    """Zero-width characters as HTML entities: a sheet shows them the same, and the repository
    holds no invisible characters."""
    return "".join(f"&#x{ord(c):04X};" if unicodedata.category(c) == "Cf" else c for c in text)


def review_sheet(found: dict[str, list[Cut]], sample: int, lang: str) -> str:
    decision, dropped = SHEETS[lang]
    kept = found["verb_cut"]
    removed = missing(found["every_and_word"], kept)
    shown = random.Random(SEED).sample(removed, min(sample, len(removed)))

    part = f"{len(shown)} of {len(removed)}, random sample"
    if len(shown) == len(removed):
        shown, part = removed, f"all {len(removed)}"

    def rows(items: list[Cut]) -> list[str]:
        out = []
        for i, (answer, left, right) in enumerate(items, 1):
            sent = next(s for s in sentences(answer, lang) if s.start <= left <= s.end)
            word = answer[left:right].strip()
            a, b = context(answer, sent, left, right)
            before = "… " * (a > sent.start) + answer[a:left]
            after = answer[right:b] + " …" * (b < sent.end)
            text = f"{before} **[{word}]** {after}"
            text = visible(" ".join(text.split()).replace("|", "\\|"))
            out.append(f"| {i} | {text} | |")
        return out

    head = ["| # | Sentence | right / wrong / unsure |", "|---|---|---|"]
    return "\n".join(
        [
            f"# {load_languages()[lang].name} claim cuts: sheet for a native speaker ({decision})",
            "",
            "Generated by `scripts/measure_claim_cuts.py` from stored validation answers; the",
            "answers are model output, so some are ungrammatical or false. That does not matter",
            "here. The only question is whether the sentence states two separate facts, one on",
            f"each side of the word (or `;`) in **[ ]**. A {dropped} inside the brackets is",
            "dropped from the start of the second claim.",
            "",
            f"## A. The rule cuts here (all {len(kept)})",
            "",
            "Right = two separate facts. Wrong = one fact, a list or a pair.",
            "",
            *head,
            *rows(kept),
            "",
            f"## B. The rule no longer cuts here ({part})",
            "",
            "Right = correct not to cut. Wrong = these are two separate facts.",
            "",
            *head,
            *rows(shown),
            "",
        ]
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lang", choices=sorted(SHEETS), required=True)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review", type=Path, help="write the native speaker's sheet here")
    parser.add_argument("--sample", type=int, default=30, help="removed cuts on the sheet")
    args = parser.parse_args(argv)

    answers, folders = load_answers(args.runs, args.lang)
    counts, found = measure(answers, rule_sets(rules_for(args.lang)), args.lang)
    summary = {
        "lang": args.lang,
        "split": "val",
        "runs": folders,
        "distinct_answers": len(answers),
        "rule_sets": counts,
    }
    args.out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    if args.review:
        args.review.write_text(
            review_sheet(found, args.sample, args.lang), encoding="utf-8", newline="\n"
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
