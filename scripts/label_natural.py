"""T62: natural answers under degraded retrieval, auto-labelled by the B3 judge (D-059).

    python scripts/label_natural.py --runs results/runs/<generation run> ... --name t62-label-hi

Each run is a ``generate_answers.py`` run on **train** questions, under any C4 condition
(D-054). Every answer gets a response label and, if hallucinated, spans, by the rules the
human annotators follow (``docs/annotation_guidelines.md``), with the judge in place of
the annotator:

* every sentence is a refusal (``configs/refusals.yaml``): ``refusal``, without the judge;
* otherwise the judge (Gemma 3 12B, D-048; the same prompt and parsing as baseline B3)
  reads the passages the generator was shown, the question and the answer:
  * ``NO``: ``faithful``;
  * ``YES``: ``hallucinated``, with the judge's copied spans located in the original
    answer, widened to whole words like the annotation tool's spans (D-050), and never
    inside a refusal sentence (guidelines §3). Spans are untyped, and their relation is
    unknown;
* dropped, with the reason counted: an empty answer, a reply with no readable verdict, or
  a ``YES`` whose spans match nothing in the answer. Unlike B3, which scores such a reply
  as one span over the whole answer, training labels need a located span.

Labels on val or test questions are refused: those splits are for evaluation (T56, T72).
GPU (the judge is 4-bit). Writes to ``results/runs/<run_id>/``:

* ``labelled.jsonl``: schema records with ``labels``; id ``<question id>-<generator>-
  <condition>``, so one question's answers under several generators and conditions stay
  apart;
* ``dropped.jsonl``: id and reason of every dropped answer;
* ``judge_replies.jsonl``: every judge reply, with its first-token probabilities;
Use the outputs only if the run's ``meta.json`` says ``completed``: an interrupted run
stays ``running`` and may have written nothing or part of them.

* ``summary.json``: labels per generator and condition, drops by reason, judge parsing
  counts, cache hits, and the judge's speed over the replies not from the cache (None if
  all were) and peak GPU memory (the T62 sizes are planned from it).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from indichallu.annotate.core import snap
from indichallu.data.download import REPO_ROOT
from indichallu.data.schema import Record, read_jsonl, write_jsonl
from indichallu.detection.baselines.judge import (
    judge_prompt,
    load_prompt,
    locate,
    parse_reply,
    response_score,
)
from indichallu.detection.detector import load_detection_config
from indichallu.detection.refusal import refusal_sentences
from indichallu.generation.generate import Generator, load_generator_config
from indichallu.runs import Run, start_run
from indichallu.text.sentseg import sentences

DROP_REASONS = ("empty_answer", "no_verdict", "unlocated")


@dataclass
class LabelStats:
    labels: Counter = field(default_factory=Counter)  # "<generator>/<condition>/<label>"
    dropped: Counter = field(default_factory=Counter)  # reason
    unlocated_lines: int = 0
    length_stops: int = 0  # judge replies cut at max_new_tokens
    low_mass: int = 0  # P(YES) + P(NO) < 0.5 at the first token
    judged: int = 0
    cache_hits: int = 0  # replies from the cache: no inference, so not in the speed
    wordless_lines: int = 0  # span lines with no word in them (only punctuation)
    fresh_seconds: float = 0.0  # judge time of the replies not from the cache


def load_run(run_dir: Path) -> tuple[str, str, list[Record]]:
    """A completed train-split generation run: its generator, condition and records."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    if meta["status"] != "completed":
        raise ValueError(f"{run_dir}: run status {meta['status']!r}, not completed")
    if cfg["split"] != "train":
        raise ValueError(f"{run_dir}: a {cfg['split']} run; T62 labels train answers only")
    return (
        cfg["generator"],
        cfg.get("condition", "natural"),
        list(read_jsonl(run_dir / "records.jsonl")),
    )


def is_refusal(answer: str, lang: str) -> bool:
    """Every sentence of the answer declines to answer (guidelines §3)."""
    parts = sentences(answer, lang)
    refusals = refusal_sentences(answer, lang)
    return bool(parts) and len(refusals) == len(parts)


def label_record(
    record: Record,
    generator: str,
    condition: str,
    judge: Callable[[str], tuple[object, bool]],
    template: str,
    stats: LabelStats,
) -> tuple[Record | None, str | None, dict | None]:
    """``(labelled record, None, reply)`` or ``(None, drop reason, reply)``. ``judge(prompt)``
    returns ``(Generation, from_cache)``, as :meth:`Generator.generate` does."""
    new_id = f"{record.id}-{generator}-{condition}"
    base = {**record.model_dump(), "id": new_id, "claims": [], "response_score": None}

    def done(response: str, spans: list[tuple[int, int]] = ()) -> Record:
        stats.labels[f"{generator}/{condition}/{response}"] += 1
        labels = {
            "response": response,
            "spans": [{"start": s, "end": e, "type": None, "relation": None} for s, e in spans],
        }
        return Record.model_validate({**base, "labels": labels})

    if not record.answer.strip():
        stats.dropped["empty_answer"] += 1
        return None, "empty_answer", None
    if is_refusal(record.answer, record.lang):
        return done("refusal"), None, None

    start = time.perf_counter()
    gen, cached = judge(judge_prompt(template, record))
    stats.judged += 1
    if cached:
        stats.cache_hits += 1
    else:
        stats.fresh_seconds += time.perf_counter() - start
    probs = gen.extra.get("first_token_probs")
    reply = {"id": new_id, "raw": gen.raw, "extra": gen.extra, "cached": cached}
    if gen.extra.get("finish_reason") == "length":
        stats.length_stops += 1
    if probs is not None and probs.get("YES", 0.0) + probs.get("NO", 0.0) < 0.5:
        stats.low_mass += 1
    verdict = parse_reply(gen.raw)
    if verdict.hallucinated is None:  # no first-token fallback: a label must be read
        stats.dropped["no_verdict"] += 1
        return None, "no_verdict", reply
    reply["score"] = response_score(probs, verdict.hallucinated)
    if not verdict.hallucinated:
        return done("faithful"), None, reply

    # a refusal sentence is never part of a span (guidelines §3): its range is excluded
    # from the search, so a later occurrence outside it can still be found (CodeRabbit, #114)
    refusals = [(r.start, r.end) for r in refusal_sentences(record.answer, record.lang)]
    spans: list[tuple[int, int]] = []
    for text in verdict.span_texts:
        found = locate(record.answer, text, spans + refusals)
        if found is None:
            stats.unlocated_lines += 1
            continue
        try:
            s, e = snap(record.answer, *found)
        except ValueError:  # only punctuation, e.g. a danda: nothing to label
            stats.wordless_lines += 1
            continue
        if any(s < b and a < e for a, b in spans + refusals):
            continue  # widened into an earlier span (already covered) or a refusal
        spans.append((s, e))
    if not spans:
        stats.dropped["unlocated"] += 1
        return None, "unlocated", reply
    return done("hallucinated", sorted(spans)), None, reply


def label_runs(run_dirs: list[Path], judge, template: str, run: Run | None) -> dict:
    """Label every answer of every run; writes the outputs into ``run`` if given."""
    stats = LabelStats()
    labelled, dropped, replies = [], [], []
    for d in run_dirs:
        generator, condition, records = load_run(d)
        for i, r in enumerate(records, start=1):
            rec, reason, reply = label_record(r, generator, condition, judge, template, stats)
            if rec is not None:
                labelled.append(rec)
            else:
                dropped.append({"id": f"{r.id}-{generator}-{condition}", "reason": reason})
            if reply is not None:
                replies.append(reply)
            if i % 25 == 0 or i == len(records):
                print(f"{generator}/{condition}: {i}/{len(records)}", flush=True)
    ids = [r.id for r in labelled] + [x["id"] for x in dropped]
    if len(set(ids)) != len(ids):
        raise ValueError("two runs share a generator, condition and question")
    summary = {
        "answers": len(ids),
        "labelled": len(labelled),
        "labels": dict(sorted(stats.labels.items())),
        "dropped": {k: stats.dropped[k] for k in DROP_REASONS},
        "judge": {
            k: v
            for k, v in asdict(stats).items()
            if k not in ("labels", "dropped", "fresh_seconds")
        },
        # inference speed from fresh replies only; None if every reply came from the cache
        "judge_fresh_replies": stats.judged - stats.cache_hits,
        "judge_seconds_per_answer": (
            round(stats.fresh_seconds / (stats.judged - stats.cache_hits), 2)
            if stats.judged > stats.cache_hits
            else None
        ),
    }
    if run is not None:
        write_jsonl(labelled, run.path("labelled.jsonl"))
        for name, rows in (("dropped.jsonl", dropped), ("judge_replies.jsonl", replies)):
            run.path(name).write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), "utf-8"
            )
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", nargs="+", type=Path, required=True, help="train generation runs")
    p.add_argument("--judge", default="b3_judge", help="configs/detection/<name>.yaml (D-048)")
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--require-clean", action="store_true")
    args = p.parse_args(argv)
    for d in args.runs:  # refuse val/test runs before loading the judge
        load_run(d)

    cfg = {"seed": args.seed, "runs": [str(d) for d in args.runs], "judge": args.judge}
    with start_run(cfg, name=args.name, require_clean=args.require_clean) as run:
        gen_cfg = load_generator_config(load_detection_config(args.judge)["b3"]["generator"])
        run.add_model("judge", gen_cfg.model, revision=gen_cfg.hf_revision)
        template = load_prompt(
            REPO_ROOT / "configs" / "detection" / f"{gen_cfg.prompt_template}.txt"
        )
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        generator = Generator(gen_cfg)
        summary = label_runs(args.runs, generator.generate, template, run)
        summary["stop_ids"] = getattr(generator.backend, "stop_ids", None)
        summary["sdpa_repeat_kv"] = getattr(generator.backend, "sdpa_repeat_kv", None)  # D-057
        summary["gpu_max_memory_gb"] = (
            round(torch.cuda.max_memory_allocated() / 2**30, 2)
            if torch.cuda.is_available()
            else None
        )
        run.path("summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
        print("summary:", json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
