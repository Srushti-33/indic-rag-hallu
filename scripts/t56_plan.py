"""T56 speed pilot -> the per-language plan at a cap (PLAN T56, DECISIONS D-051).

    python scripts/t56_plan.py --cap 150 --runs results/runs/<qwen3-4b> <qwen25-7b> <llama31-8b>

Each pilot run is one generator on the same 20 Hindi val questions (``generate_answers.py
--sample 20``). From each it takes the seconds per answer, the prompt lengths, the
degenerate-output counts of ``summary.json``, the answers that are refusals, and its
overhead: the run's wall time minus its generation time, i.e. loading the embedder, the
corpus embeddings and the generator, including that session's first download.

For each language it then counts the val and test questions (split D-018), capped at
``--cap`` per split, and the mean length of its IndicQA passages in the Qwen3 tokenizer
(the M0 generator's, pinned) relative to Hindi. A generator's estimate for a language is
questions x its Hindi seconds per answer x that ratio. Scaling the whole time with the
prompt is a planning approximation: the answers' own decoding time does not grow with the
prompt, so long-prompt languages are somewhat overestimated, and Llama's tokenizer is not
Qwen's. The numbers plan Kaggle sessions; they are not results.

CPU only. Writes ``results/m1/t56_pilot.json``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path

import yaml

from indichallu.data.download import REPO_ROOT, load_pinned_dataset, verified_local_path
from indichallu.data.loaders.indicqa import load_indicqa
from indichallu.data.schema import Split
from indichallu.data.split import split_dataset
from indichallu.detection.refusal import refusal_sentences
from indichallu.generation.generate import load_generator_config
from indichallu.languages import load_languages

OUT = REPO_ROOT / "results" / "m1" / "t56_pilot.json"
SPLITS = (Split.VAL, Split.TEST)


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x]


def pilot_summary(run_dir: Path) -> dict:
    """One pilot run: its generator, speed, prompt lengths, output checks and overhead."""
    run_dir = Path(run_dir)
    meta = _read_json(run_dir / "meta.json")
    if meta["status"] != "completed":
        raise ValueError(f"{run_dir}: run status {meta['status']!r}, not completed")
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    if cfg["split"] != "val":  # the summary is committed; test answers stay private (D-051)
        raise ValueError(f"{run_dir}: a {cfg['split']} run; the pilot reads val runs only")
    summary = _read_json(run_dir / "summary.json")
    gens = _jsonl(run_dir / "generations.jsonl")
    records = _jsonl(run_dir / "records.jsonl")
    if any(g["cached"] for g in gens):
        raise ValueError(f"{run_dir}: a cached answer has no speed to measure")
    wall = (
        datetime.fromisoformat(meta["finished_at"]) - datetime.fromisoformat(meta["started_at"])
    ).total_seconds()
    refusals = sum(bool(refusal_sentences(r["answer"], r["lang"])) for r in records)
    return {
        "run_id": meta["run_id"],
        "commit": meta["git"]["commit"],
        "dirty": meta["git"]["dirty"],
        "generator": cfg["generator"],
        "lang": cfg["lang"],
        "split": cfg["split"],
        "condition": cfg.get("condition", "natural"),
        "question_ids": [g["id"] for g in gens],
        "seconds_per_answer": summary["seconds_mean"],
        "seconds_max": summary["seconds_max"],
        "seconds_median": statistics.median(g["seconds"] for g in gens),
        "prompt_tokens_mean": summary["prompt_tokens_mean"],
        "prompt_tokens_max": summary["prompt_tokens_max"],
        "answer_tokens_mean": statistics.mean(g["completion_tokens"] for g in gens),
        "cut_at_max_new_tokens": summary["cut_at_max_new_tokens"],
        "empty_answers": summary["empty_answers"],
        "answers_without_letters": summary["answers_without_letters"],
        "answers_with_a_refusal": refusals,
        "sdpa_repeat_kv": summary.get("sdpa_repeat_kv"),
        # answerable questions whose gold answer string is in the shown passages (D-054)
        "answer_in_evidence": summary.get("answer_in_evidence"),
        "answerable": sum(r.get("answerable") is not False for r in records),
        "overhead_seconds": round(wall - summary["seconds_total"], 1),
    }


def check_pilots(pilots: list[dict]) -> None:
    """The pilots compare generators only if everything else is the same."""
    if not pilots:
        raise ValueError("no pilot runs")
    names = [p["generator"] for p in pilots]
    if len(set(names)) != len(names):
        raise ValueError(f"a generator has more than one pilot run: {names}")
    for key in ("lang", "split", "condition", "question_ids"):
        if len({json.dumps(p[key]) for p in pilots}) != 1:
            raise ValueError(f"the pilot runs differ in {key}")


def estimate(
    pilots: list[dict],
    counts: dict[str, dict[str, int]],
    ratios: dict[str, float],
    cap: int,
) -> dict:
    """Questions per language and split at ``cap``, and each generator's estimated hours:
    questions x its seconds per answer in the pilot x the language's prompt-length ratio."""
    if cap < 1:
        raise ValueError("the cap must be positive")
    langs: dict[str, dict] = {}
    exact: dict[str, float] = {}
    for lang, by_split in counts.items():
        questions = {s: min(n, cap) for s, n in by_split.items()}
        n = sum(questions.values())
        hours = {p["generator"]: n * p["seconds_per_answer"] * ratios[lang] / 3600 for p in pilots}
        exact[lang] = sum(hours.values())
        langs[lang] = {
            "questions": questions,
            "available": dict(by_split),
            "prompt_ratio_vs_pilot": round(ratios[lang], 3),
            "hours": {g: round(v, 2) for g, v in hours.items()},
            "hours_all_generators": round(exact[lang], 2),
        }
    return {
        "cap_per_split": cap,
        "langs": langs,
        "questions_total": sum(sum(v["questions"].values()) for v in langs.values()),
        "hours_total": round(sum(exact.values()), 2),  # rounded once, from unrounded hours
        "processes": len(langs) * len(SPLITS) * len(pilots),
    }


def corpus_figures(langs: list[str], pilot_lang: str) -> tuple[dict, dict]:
    """Questions per split, and mean passage length (Qwen3 tokens) relative to the pilot's
    language, for each language."""
    from transformers import AutoTokenizer

    m0 = load_generator_config("m0_hf")
    tok = AutoTokenizer.from_pretrained(m0.model, revision=m0.hf_revision)
    pinned = load_pinned_dataset()
    counts, lengths = {}, {}
    for lang in sorted(set(langs) | {pilot_lang}):
        ds = load_indicqa(verified_local_path(pinned, lang), lang)
        split = split_dataset(ds)
        counts[lang] = {
            s.value: sum(split.of_passage(q.gold_passage_id) is s for q in ds.questions)
            for s in SPLITS
        }
        lengths[lang] = statistics.mean(
            len(tok(p.text, add_special_tokens=False)["input_ids"]) for p in ds.passages
        )
        print(f"{lang}: {counts[lang]} questions, {lengths[lang]:.0f} tokens per passage")
    ratios = {lang: lengths[lang] / lengths[pilot_lang] for lang in lengths}
    return {lang: counts[lang] for lang in langs}, ratios


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="pilot run folders")
    parser.add_argument("--cap", type=int, required=True, help="questions per split per language")
    parser.add_argument("--langs", nargs="+", help="default: every language in the config")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    langs = args.langs or list(load_languages())
    unknown = sorted(set(langs) - set(load_languages()))
    if unknown or len(set(langs)) != len(langs):
        parser.error(f"unknown or repeated languages: {langs}")
    pilots = [pilot_summary(d) for d in args.runs]
    check_pilots(pilots)
    counts, ratios = corpus_figures(langs, pilots[0]["lang"])
    result = {
        "task": "T56 speed pilot and per-language plan (D-051)",
        "pilot": {p["generator"]: p for p in pilots},
        "pilot_questions": len(pilots[0]["question_ids"]),
        "prompt_ratio": "mean IndicQA passage length in Qwen3 tokens, relative to the pilot",
        "estimate": estimate(pilots, counts, ratios, args.cap),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", "utf-8")
    est = result["estimate"]
    for lang, v in est["langs"].items():
        print(f"{lang}: {v['questions']} -> {v['hours_all_generators']} h")
    print(f"total {est['questions_total']} questions, {est['hours_total']} h -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
