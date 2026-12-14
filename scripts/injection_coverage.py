"""How many val answers each language's typed injection can change (PLAN T54, DECISIONS D-046).

    python scripts/injection_coverage.py --require-clean

For every in-scope language, the val questions the pilot would use (answerable, with a
verified answer offset, the answer inside one sentence of its gold passage; as
``data/synth/pilot.py``) and, among their answer sentences, how many have a year, a month
name, a non-year number, and how many TEMPORAL / NUMERICAL injection can change. Months are
counted twice: the month names the TEMPORAL verifier reads, and those injection may swap
(whole words only, short names only inside a date; D-046), so the gap shows what those
rules cost.

This bounds each language's typed pilot set before the GPU run: the pilot also drops
questions whose gold passage is not retrieved. CPU only, no model: entity coverage needs
IndicNER and is reported by ``run_val_eval.py --pilot entity``. Val only, so test questions
stay untouched (D-028).

Writes ``results/runs/<run_id>/injection_coverage.json`` and the summary
``results/m1/injection_coverage.json``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter

from indichallu.data.download import load_pinned_dataset, verified_local_path
from indichallu.data.loaders.indicqa import IndicQA, load_indicqa
from indichallu.data.schema import Split
from indichallu.data.split import split_dataset
from indichallu.data.synth.inject import (
    _numbers,
    inject_temporal,
    is_year,
    month_mentions,
)
from indichallu.data.synth.pilot import answer_sentence
from indichallu.detection.aggregate import HINDI_MONTHS
from indichallu.detection.typed.temporal import extract_dates
from indichallu.languages import load_languages
from indichallu.retrieval.embed import REPO_ROOT
from indichallu.runs import start_run

SUMMARY = REPO_ROOT / "results" / "m1" / "injection_coverage.json"
HINDI_MONTH = re.compile("|".join(sorted(HINDI_MONTHS, key=len, reverse=True)))


def swappable_months(sentence: str, lang: str) -> int:
    """Month names injection may swap (Hindi: the M0 table, as inject_temporal)."""
    if lang == "hi":
        return len(HINDI_MONTH.findall(sentence))
    return len(month_mentions(sentence, lang))


def coverage(ds: IndicQA, seed: int) -> dict:
    """Counts over the val questions of one language; see the module docstring."""
    split = split_dataset(ds)
    rng = random.Random(seed)
    c: Counter = Counter()
    for q in sorted(ds.questions, key=lambda q: q.qa_id):
        if split.of_passage(q.gold_passage_id) is not Split.VAL:
            continue
        c["val questions"] += 1
        if not q.answerable or q.answer_start is None:
            c["skipped: no verified answer"] += 1
            continue
        sentence = answer_sentence(
            ds.passage(q.gold_passage_id).text, ds.lang, q.answer_start, q.answer_end
        )
        if sentence is None:
            c["skipped: answer crosses a sentence boundary"] += 1
            continue
        c["answer sentences"] += 1
        numbers = _numbers(sentence)
        read = sum(  # month names; a numeric date's month (1765-08-30) has nothing to swap
            f.name == "month" and not any(ch.isdigit() for ch in sentence[f.start : f.end])
            for d in extract_dates(sentence, ds.lang)
            for f in d.fields
        )
        swappable = swappable_months(sentence, ds.lang)
        # inject_numerical applies exactly when there is a non-year number; counted directly,
        # without building a replacement (its candidate list grows with the value; CodeRabbit)
        numerical = any(not is_year(v, e - s) for s, e, v in numbers)
        c["with a year"] += any(is_year(v, e - s) for s, e, v in numbers)
        c["with a non-year number"] += numerical
        c["months read by the verifier"] += read
        c["months injection may swap"] += swappable
        c["with a month injection may swap"] += swappable > 0
        temporal = inject_temporal(sentence, rng, ds.lang) is not None
        c["TEMPORAL injectable"] += temporal
        c["NUMERICAL injectable"] += numerical
        c["injectable (either)"] += temporal or numerical
    return dict(c)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--langs", nargs="*", default=None, help="default: every in-scope language")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--require-clean", action="store_true", help="refuse a dirty git tree")
    args = p.parse_args(argv)
    languages = load_languages()
    langs = args.langs or list(languages)
    unknown = sorted(set(langs) - set(languages))
    if unknown:
        p.error(f"not in configs/languages.yaml: {', '.join(unknown)}")
    config = {"seed": args.seed, "langs": langs}

    with start_run(config, name="t54-coverage", require_clean=args.require_clean) as run:
        dataset = load_pinned_dataset()
        per_language = {}
        for lang in langs:
            ds = load_indicqa(verified_local_path(dataset, lang), lang)
            per_language[lang] = coverage(ds, args.seed)
            row = per_language[lang]
            print(
                f"{lang}: {row.get('injectable (either)', 0)} of "
                f"{row.get('answer sentences', 0)} answer sentences injectable "
                f"(TEMPORAL {row.get('TEMPORAL injectable', 0)}, "
                f"NUMERICAL {row.get('NUMERICAL injectable', 0)}; months swappable "
                f"{row.get('months injection may swap', 0)} of "
                f"{row.get('months read by the verifier', 0)})",
                flush=True,
            )
        summary = {
            "label": "val — typed-injection coverage of answer sentences, before retrieval "
            "(T54, D-046)",
            "run_id": run.id,
            "git_commit": run.meta["git"]["commit"],
            "dirty": run.meta["git"]["dirty"],
            "dataset": {"repo": dataset.repo, "revision": dataset.revision},
            "seed": args.seed,
            "per_language": per_language,
        }
        text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        run.path("injection_coverage.json").write_text(text, "utf-8")
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY.write_text(text, "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
