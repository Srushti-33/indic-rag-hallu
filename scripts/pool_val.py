"""Combine the per-language M1 val runs: per language, pooled, macro and worst (T64, D-065).

    python scripts/pool_val.py            # write results/m1/val_pooled.json
    python scripts/pool_val.py --check    # recompute and compare, write nothing

``run_val_eval.py`` evaluates one language per run and writes ``results/m1/val_<lang>.json``.
This script reads those summaries and the decided records of their runs
(``results/runs/<run_id>/<system>.val.*.jsonl``) and reports every system over all the
languages. No model runs and nothing is tuned: the records keep the decisions of their own
language's run, so a pooled number uses each language's own thresholds.

Two checks guard the result:

* the summaries must come from the same setup (protocol, folds, models, typed checks, dataset)
  and from clean commits; a difference stops the script and names the field;
* each language's metrics are recomputed from its records and must equal its summary, so a
  wrong or edited run folder cannot be pooled.

A system that ran in some languages only is kept and lists its languages: its macro average is
over those, and cannot be compared with a system that covers all of them.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_val_eval import LANGUAGES, metrics, untyped  # noqa: E402

from indichallu.data.schema import Record, Split, read_jsonl  # noqa: E402
from indichallu.eval.fairness import by_language, summarize_languages  # noqa: E402
from indichallu.eval.offtopic import flagged  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUMMARIES = ROOT / "results" / "m1"
RUNS = ROOT / "results" / "runs"
OUT = "val_pooled.json"
BLOCKS = {"cross_validated": "cv", "zero_shot": "zero_shot"}  # summary key -> records file


def load_summaries(folder: Path) -> dict[str, dict]:
    """``val_<lang>.json`` of every language that has one, in the order of languages.yaml."""
    found = {}
    for lang in LANGUAGES:
        path = folder / f"val_{lang}.json"
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))
            if summary["dataset"]["lang"] != lang:
                raise ValueError(f"{path.name} holds {summary['dataset']['lang']!r} results")
            found[lang] = summary
    if len(found) < 2:
        raise ValueError(
            f"need val_<lang>.json for at least two languages in {folder}, found {list(found)}"
        )
    return found


def block_of(system: dict) -> str:
    """The reported block: k-fold CV (D-032), or zero-shot for an untuned baseline."""
    return next(name for name in BLOCKS if name in system)


def setup(summary: dict) -> dict[str, Any]:
    """What must be the same in every language for their numbers to be pooled."""
    nli = {k: v for k, v in summary["nli"].items() if k in ("model_id", "revision")}
    return {
        "pilot": summary["pilot"],
        "protocol": summary["protocol"],
        "embedder": summary["embedder"],
        "nli": nli,
        "typed": summary["typed"],
        "dataset": {k: v for k, v in summary["dataset"].items() if k != "lang"},
        "folds": sorted(
            {
                s["cross_validated"]["k"]
                for s in summary["detection_val"].values()
                if "cross_validated" in s
            }
        ),
    }


def check_same_setup(summaries: dict[str, dict]) -> dict[str, Any]:
    """The common setup; raises if a language differs, or ran on uncommitted code."""
    dirty = [lang for lang, s in summaries.items() if s["dirty"]]
    if dirty:
        raise ValueError(f"runs with uncommitted changes cannot be pooled: {dirty}")
    (first, reference), *rest = ((lang, setup(s)) for lang, s in summaries.items())
    for lang, other in rest:
        for field, value in reference.items():
            if other[field] != value:
                raise ValueError(
                    f"{field} differs between {first} and {lang}: {value} and {other[field]}"
                )
    return reference


def differences(stored: Any, computed: Any, path: str = "") -> list[str]:
    """Where two metric trees differ (floats up to rounding in the JSON)."""
    if isinstance(stored, dict) and isinstance(computed, dict):
        out = [f"{path}{k}: only on one side" for k in stored.keys() ^ computed.keys()]
        for k in stored.keys() & computed.keys():
            out += differences(stored[k], computed[k], f"{path}{k}.")
        return sorted(out)
    if isinstance(stored, float) and isinstance(computed, float | int):
        same = math.isclose(stored, computed, rel_tol=1e-9, abs_tol=1e-12)
    else:
        same = stored == computed
    return [] if same else [f"{path.rstrip('.')}: {stored} and {computed}"]


def system_metrics(records: Sequence[Record], stored: dict) -> dict:
    """``run_val_eval``'s metrics; per error type only where the stored results have them
    (a baseline with untyped spans has none, D-035)."""
    out = metrics(records)
    return untyped(out) if set(stored["spans_by_type"]) == {"ALL"} else out


def load_records(path: Path, lang: str) -> list[Record]:
    if not path.exists():
        raise ValueError(f"missing {path}: unpack the run's folder into results/runs/")
    records = list(read_jsonl(path))
    if any(r.lang != lang or r.split is not Split.VAL for r in records):
        raise ValueError(f"{path}: expected only {lang} val records")
    return records


def pool_system(name: str, summaries: dict[str, dict], runs: Path) -> dict:
    """One system over the languages that ran it, from its decided records."""
    pooled: list[Record] = []
    blocks = set()
    for lang, summary in summaries.items():
        system = summary["detection_val"][name]
        block = block_of(system)
        blocks.add(block)
        path = runs / summary["run_id"] / f"{name}.val.{BLOCKS[block]}.jsonl"
        records = load_records(path, lang)
        stored = system[block]
        computed = system_metrics(records, stored)
        diff = differences({k: stored[k] for k in computed}, computed)
        if diff:
            raise ValueError(f"{path} does not give the numbers of val_{lang}.json: {diff[:3]}")
        pooled += records
    if len(blocks) > 1:
        raise ValueError(f"{name} is tuned in one language and zero-shot in another")
    # typed or untyped spans: a property of the system, so any language's block tells
    return {"languages": list(summaries), blocks.pop(): system_metrics(pooled, stored)}


def pool_offtopic(summaries: dict[str, dict], runs: Path) -> dict | None:
    """Share of off-topic records flagged (D-038), over the languages run with ``--guard``."""
    having = {lang: s for lang, s in summaries.items() if "offtopic" in s}
    if not having:
        return None
    systems = {}
    for name in sorted({n for s in having.values() for n in s["offtopic"]["systems"]}):
        pooled: list[Record] = []
        langs = [lang for lang, s in having.items() if name in s["offtopic"]["systems"]]
        for lang in langs:
            path = runs / having[lang]["run_id"] / f"{name}.offtopic.cv.jsonl"
            records = load_records(path, lang)
            stored = having[lang]["offtopic"]["systems"][name]["cross_validated"]
            if diff := differences(stored, by_language(records, flagged)):
                raise ValueError(f"{path} does not give the numbers of val_{lang}.json: {diff[:3]}")
            pooled += records
        systems[name] = {"languages": langs, "cross_validated": by_language(pooled, flagged)}
    return {"languages": list(having), "systems": systems}


def flag_everything(summaries: dict[str, dict]) -> dict:
    """The scale reference (response F1 of flagging every answer) over all languages."""
    per_language = {
        lang: s["flag_everything"]["per_language"][lang] for lang, s in summaries.items()
    }
    n = sum(m["n"] for m in per_language.values())
    pos = sum(m["positives"] for m in per_language.values())
    f1 = 2 * pos / (n + pos) if pos else None
    return summarize_languages(per_language, {"n": n, "positives": pos, "f1": f1})


def pool(folder: Path, runs: Path) -> dict:
    summaries = load_summaries(folder)
    common = check_same_setup(summaries)
    names = sorted({n for s in summaries.values() for n in s["detection_val"]})
    provisional = [lang for lang in summaries if not LANGUAGES[lang].enabled]
    label = "val — synthetic data (injected errors), M1 protocol (D-028, D-032)"
    if provisional:
        label += f"; provisional, not yet enabled (T51): {', '.join(provisional)}"
    return {
        "label": label,
        "languages": list(summaries),
        "runs": {
            lang: {"run_id": s["run_id"], "git_commit": s["git_commit"]}
            for lang, s in summaries.items()
        },
        "setup": common,
        "pilot_records": {lang: s["pilot_records"] for lang, s in summaries.items()},
        "flag_everything": flag_everything(summaries),
        "detection_val": {
            name: pool_system(
                name, {lang: s for lang, s in summaries.items() if name in s["detection_val"]}, runs
            )
            for name in names
        },
        "offtopic": pool_offtopic(summaries, runs),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--summaries", type=Path, default=SUMMARIES)
    p.add_argument("--runs", type=Path, default=RUNS)
    p.add_argument("--check", action="store_true", help="compare with the file, write nothing")
    args = p.parse_args(argv)
    try:
        result = pool(args.summaries, args.runs)
    except ValueError as err:
        print(f"pool_val: {err}", file=sys.stderr)
        return 2
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    out = args.summaries / OUT
    if args.check:
        fresh = out.exists() and not differences(
            json.loads(out.read_text(encoding="utf-8")), json.loads(text)
        )
        print(f"{out.name} is {'up to date' if fresh else 'out of date'}")
        return 0 if fresh else 1
    out.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {out} ({', '.join(result['languages'])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
