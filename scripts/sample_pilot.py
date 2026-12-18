"""T66 guideline pilot: 20 val answers per language for two annotators (PLAN T66, D-066).

    python scripts/sample_pilot.py --lang hi --runs results/runs/<qwen3> <qwen25> <llama31>

The runs are one language's T56 **val** runs, one per generator. Val, never test: the pilot's
items are discussed openly, and must not overlap the gold set (D-058).

The pilot finds rules that two people read differently; it measures nothing. So the 20
answers are not a natural mix: ``configs/annotation/pilot.yaml`` fixes how many are refusals,
answers given although the passages had no gold answer (where unsupported text is likely) and
answers with the gold passage shown. Within a kind the generators take turns, and no question
is used twice. The order is a sha256 ranking of the seed and the answer's generator and
question id: the same runs give the same pilot.

Writes to ``data/annotations/`` (git-ignored, private), with ``sample_gold.py``'s rules (blind
files, nothing overwritten):

* ``pilot-<lang>.jsonl``: the blind items, the same file for both annotators;
* ``pilot-<lang>-key.json``: which run, generator and question each item came from, for the
  maintainer. Do not open it before both annotators are done.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from itertools import cycle
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sample_gold import OUT_DIR, Answer, blind_copy, check_runs, load_run, rank, write  # noqa: E402

from indichallu.data.download import REPO_ROOT  # noqa: E402
from indichallu.data.schema import Record, record_to_json  # noqa: E402
from indichallu.detection.refusal import refusal_sentences  # noqa: E402
from indichallu.eval.refusals import answer_available  # noqa: E402
from indichallu.text.sentseg import sentences  # noqa: E402

CONFIG = REPO_ROOT / "configs" / "annotation" / "pilot.yaml"
KINDS = ("refusal", "answer_unavailable", "answer_available")


def load_config(path: Path = CONFIG) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if sorted(cfg["items"]) != sorted(KINDS):
        raise ValueError(f"items must give a number for each of {KINDS}")
    return cfg


def kind(record: Record) -> str | None:
    """Which part of the pilot an answer can fill; None for an empty answer."""
    all_sentences = sentences(record.answer, record.lang)
    if not all_sentences:
        return None
    if len(refusal_sentences(record.answer, record.lang)) == len(all_sentences):
        return "refusal"
    return "answer_available" if answer_available(record) else "answer_unavailable"


def draw(answers: list[Answer], items: dict[str, int], seed: int, lang: str) -> list[Answer]:
    """The pilot's answers: the generators take turns within each kind, every question once."""
    generators = sorted({a.generator for a in answers})
    ranked = sorted(answers, key=lambda a: rank(seed, lang, a.generator, a.record.id))
    kinds = {id(a): kind(a.record) for a in ranked}
    used: set[str] = set()
    out: list[Answer] = []
    # one cycle over all kinds, so that the generators' totals differ by at most one
    turns = cycle(generators)
    for name in KINDS:
        for _ in range(items[name]):
            g = next(turns)
            pick = next(
                (
                    a
                    for a in ranked
                    if a.generator == g and kinds[id(a)] == name and a.record.id not in used
                ),
                None,
            )
            if pick is None:
                raise ValueError(f"{g}: not enough {name!r} answers on unused questions")
            used.add(pick.record.id)
            out.append(pick)
    return out


def build(lang: str, run_dirs: list[Path], cfg: dict) -> dict[str, str]:
    """Both output files' name and text."""
    runs = sorted(
        (load_run(d, lang, split="val") for d in run_dirs), key=lambda r: r[1]["generator"]
    )
    check_runs(runs, cfg["generators"])
    chosen = draw([a for got, _ in runs for a in got], cfg["items"], cfg["seed"], lang)
    chosen.sort(key=lambda a: rank(cfg["seed"], lang, "order", a.generator, a.record.id))
    rows, lines = [], []
    for i, a in enumerate(chosen, start=1):
        item_id = f"{lang}-pilot{i:02d}"
        lines.append(record_to_json(blind_copy(a.record.model_copy(update={"id": item_id}))) + "\n")
        rows.append(
            {
                "item_id": item_id,
                "kind": kind(a.record),
                "generator": a.generator,
                "run_id": a.run_id,
                "question_id": a.record.id,
                "gold_shown": a.gold_shown,
                "answerable": a.record.answerable,
            }
        )
    key = {
        "task": "T66",
        "decision": "D-066",
        "lang": lang,
        "config": cfg,
        "runs": [info for _, info in runs],
        "kinds": dict(Counter(r["kind"] for r in rows)),
        "generators": dict(Counter(r["generator"] for r in rows)),
        "items": rows,
    }
    return {
        f"pilot-{lang}.jsonl": "".join(lines),
        f"pilot-{lang}-key.json": json.dumps(key, indent=2, ensure_ascii=False) + "\n",
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lang", required=True)
    p.add_argument("--runs", nargs="+", type=Path, required=True, help="T56 val run folders")
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.lang not in cfg["langs"]:
        p.error(f"--lang {args.lang}: the pilot covers {cfg['langs']} ({args.config})")
    files = build(args.lang, args.runs, cfg)
    wrote = write(files, args.out)
    key = json.loads(files[f"pilot-{args.lang}-key.json"])
    print(f"{'wrote' if wrote else 'unchanged'}: {args.out}/pilot-{args.lang}*")
    print("kinds:", json.dumps(key["kinds"]), "generators:", json.dumps(key["generators"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
