"""Retrieve and generate answers for IndicQA questions (M0 tasks T19/T31).

    python scripts/generate_answers.py --lang hi --split test --sample 60 --embedder me5-small

For each question: retrieve the top-k passages from the whole language corpus, build the
source-language prompt from the top ``context_passages`` of them, and generate an answer
under the fixed decoding config (``configs/generation/m0.yaml``), with every generation
cached. Writes to ``results/runs/<run_id>/``:

* ``records.jsonl``: schema-valid records (``source: natural``, no claims or labels yet)
  whose ``retrieved`` is exactly the evidence the generator was shown (scores, ranks and
  is_gold kept), so detection and annotation never credit a passage the model never saw;
* ``retrieval.jsonl``: the full top-k ranking per question, for retrieval metrics;
* ``generations.jsonl``: per question, whether the answer came from the cache, seconds,
  prompt and answer tokens, and why generation stopped ("length" = cut at max_new_tokens);
* ``summary.json``: totals of the above, the speed a per-language cap is planned from
  (T56, D-051);
* ``conditions.jsonl``: per question, the condition, the gold passage's rank in the
  whole corpus, the passages shown, the gold passage's slot, and whether the gold answer
  string occurs in what was shown.

``--condition`` sets the evidence (C4, DECISIONS D-054): ``natural`` (default, the
retriever's top passages), ``gold_only``, ``gold_distractors``, ``distractors_only`` or
``gold_english`` (the gold passage translated by B5's IndicTrans2, which needs
``scripts/setup_translate_env.sh``). The same ``--seed`` and ``--sample`` give the same
questions under every condition.

``--sample N`` takes a deterministic sample: questions ranked by sha256("<seed>:<qa_id>").
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Sequence

from indichallu.data.download import load_pinned_dataset, verified_local_path
from indichallu.data.loaders.indicqa import load_indicqa
from indichallu.data.schema import Condition, Record, RetrievedPassage, Split, write_jsonl
from indichallu.data.split import split_dataset
from indichallu.detection.detector import load_detection_config
from indichallu.generation.conditions import (
    answer_in_evidence,
    condition_evidence,
    translate_passages,
    trim_ranking,
)
from indichallu.generation.generate import Generator, load_generator_config
from indichallu.generation.prompts import build_prompt
from indichallu.retrieval.embed import REPO_ROOT, Embedder, load_embedder_config
from indichallu.retrieval.retrieve import Retriever, gold_rank
from indichallu.runs import Run, start_run
from indichallu.translation import SubprocessTranslator

EMBEDDING_CACHE = REPO_ROOT / "data" / "interim" / "embeddings"  # git-ignored
RETRIEVE_CHUNK = 64  # questions ranked against the whole corpus at once (C4 conditions)


def sample_ids(ids: list[str], n: int | None, seed: int) -> list[str]:
    if n is not None and n < 0:
        raise ValueError(f"sample size must be >= 0, got {n}")
    ranked = sorted(ids, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
    return ranked if n is None else ranked[:n]


def retrieval_row(qa_id: str, gold_passage_id: str, hits: Sequence[RetrievedPassage]) -> dict:
    """One line of retrieval.jsonl: the full top-k ranking for a question."""
    return {
        "id": qa_id,
        "gold_passage_id": gold_passage_id,
        "gold_rank": gold_rank(hits),
        "hits": [h.model_dump(mode="json", exclude={"text"}) for h in hits],
    }


def timing_row(qa_id: str, gen, cached: bool) -> dict:
    """One line of generations.jsonl. A cached answer keeps the timings of the run that
    generated it (``cached: true`` marks it); they do not enter this run's speed."""
    extra = gen.extra or {}
    return {
        "id": qa_id,
        "cached": cached,
        "seconds": None if gen.seconds is None else round(gen.seconds, 3),
        "prompt_tokens": gen.prompt_tokens,
        "completion_tokens": gen.completion_tokens,
        # HF and OpenAI-compatible backends report finish_reason, Ollama done_reason;
        # both say "length" for an answer cut at max_new_tokens
        "finish_reason": extra.get("finish_reason") or extra.get("done_reason"),
    }


def summarise(rows: list[dict], answers: list[str]) -> dict:
    """Speed and length totals over the answers generated in this run (cached answers
    took no time here, so they count only in ``questions`` and ``cached``).

    ``empty_answers`` and ``answers_without_letters`` count over ALL answers, cached ones
    included: they flag broken data, wherever it came from. An answer with characters but
    no letter at all ("!!!!", "....") is what a float16 overflow typically produces (D-051).
    """
    fresh = [r for r in rows if not r["cached"]]
    seconds = [r["seconds"] for r in fresh if r["seconds"] is not None]
    prompts = [r["prompt_tokens"] for r in fresh if r["prompt_tokens"] is not None]
    return {
        "questions": len(rows),
        "cached": len(rows) - len(fresh),
        "generated": len(fresh),
        "seconds_total": round(sum(seconds), 1),
        "seconds_mean": round(sum(seconds) / len(seconds), 2) if seconds else None,
        "seconds_max": round(max(seconds), 2) if seconds else None,
        "prompt_tokens_mean": round(sum(prompts) / len(prompts), 1) if prompts else None,
        "prompt_tokens_max": max(prompts) if prompts else None,
        "cut_at_max_new_tokens": sum(r["finish_reason"] == "length" for r in fresh),
        "empty_answers": sum(not a.strip() for a in answers),
        "answers_without_letters": sum(
            bool(a.strip()) and not any(ch.isalpha() for ch in a) for a in answers
        ),
    }


def build_parser(description: str = __doc__.splitlines()[0]) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--lang", default="hi")
    p.add_argument("--split", default="test", choices=[s.value for s in Split])
    p.add_argument("--sample", type=int, default=None, help="number of questions (default: all)")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--embedder", default="bge-m3")
    p.add_argument("--k", type=int, default=10, help="passages retrieved (for retrieval metrics)")
    p.add_argument("--generator", default="m0", help="configs/generation/<name>.yaml")
    p.add_argument(
        "--condition",
        default=Condition.NATURAL.value,
        choices=[c.value for c in Condition],
        help="the evidence shown (C4, D-054)",
    )
    p.add_argument(
        "--translator",
        default="b5_translate",
        help="configs/detection/<name>.yaml whose b5.translator does gold_english",
    )
    p.add_argument("--name", default="generate")
    p.add_argument("--require-clean", action="store_true", help="refuse a dirty git tree")
    return p


def check_args(p: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.sample is not None and args.sample < 1:
        p.error("--sample must be a positive number of questions")
    if load_generator_config(args.generator).context_passages > args.k:
        p.error("--k must be >= the generator's context_passages")


def make_translator(name: str, seed: int, run: Run) -> SubprocessTranslator:
    """B5's IndicTrans2 (indic -> en), with its disk cache, for ``gold_english``."""
    tcfg = load_detection_config(name)["b5"]["translator"]
    run.add_model("translator", tcfg["model_id"], revision=tcfg["revision"])
    return SubprocessTranslator(
        tcfg["model_id"],
        tcfg["revision"],
        python=REPO_ROOT / tcfg["python"],
        device=None if tcfg.get("device") in (None, "auto") else tcfg["device"],
        batch_size=tcfg.get("batch_size", 16),
        num_beams=tcfg.get("num_beams", 5),
        max_length=tcfg.get("max_length", 256),
        seed=seed,
    )


def run_config(args: argparse.Namespace) -> dict:
    return {"seed": args.seed, **{k: v for k, v in vars(args).items() if k != "seed"}}


def generate(args: argparse.Namespace, run: Run) -> list[Record]:
    """Retrieve and generate inside ``run``; writes records.jsonl and retrieval.jsonl."""
    gen_cfg = load_generator_config(args.generator).for_language(args.lang)  # D-062
    dataset = load_pinned_dataset()
    ds = load_indicqa(verified_local_path(dataset, args.lang), args.lang)
    split = split_dataset(ds)
    questions = {
        q.qa_id: q for q in ds.questions if split.of_passage(q.gold_passage_id) == Split(args.split)
    }
    chosen = [questions[i] for i in sample_ids(list(questions), args.sample, args.seed)]

    emb_cfg = load_embedder_config(args.embedder)
    run.add_model("embedder", emb_cfg.model_id, revision=emb_cfg.revision, config=args.embedder)
    run.add_model(
        "generator",
        gen_cfg.model,
        revision=gen_cfg.ollama_digest or gen_cfg.hf_revision,
        backend=gen_cfg.backend,
        hf_source=gen_cfg.hf_source,
        hf_revision=gen_cfg.hf_revision,
    )
    run.meta["dataset"] = {
        "repo": dataset.repo,
        "revision": dataset.revision,
        "lang": args.lang,
    }
    run._save()

    retriever = Retriever.build(
        Embedder(emb_cfg, cache_dir=EMBEDDING_CACHE),
        [x.passage_id for x in ds.passages],
        [x.text for x in ds.passages],
    )
    condition = Condition(args.condition)
    n = gen_cfg.context_passages
    # C4 conditions need every passage's score, the gold one's even when it ranked low:
    # rank the whole corpus, a chunk of questions at a time, and keep only what can be shown
    depth = args.k if condition is Condition.NATURAL else len(retriever.passages)
    rankings: list[list[RetrievedPassage]] = []
    for s in range(0, len(chosen), RETRIEVE_CHUNK):
        part = chosen[s : s + RETRIEVE_CHUNK]
        got = retriever.retrieve(
            [q.question for q in part], k=depth, gold_passage_ids=[q.gold_passage_id for q in part]
        )
        rankings += [trim_ranking(r, max(args.k, n + 1)) for r in got]
    # every ranking is done: the embedder's GPU memory goes to the generator (D-060; on the
    # T4 bge-m3 held about 2 GB that a long Bengali prompt then lacked)
    retriever.release()
    english: dict[str, tuple[str, int, int]] = {}
    if condition is Condition.GOLD_ENGLISH:  # before the generator: a broken env fails early
        translator = make_translator(args.translator, args.seed, run)
        golds = {q.gold_passage_id: ds.passage(q.gold_passage_id).text for q in chosen}
        english = translate_passages(translator, golds, args.lang)
        n_capped = sum(c for _, _, c in english.values())
        print(f"gold_english: {len(english)} passages, {n_capped} capped sentences", flush=True)
    # every question's evidence first: a question that can't be built stops the run
    # before any generation is spent
    plans, conditions = [], []
    for q, ranking in zip(chosen, rankings, strict=True):
        evidence, cond_row = condition_evidence(  # exactly what the model is shown
            condition,
            ranking,
            n,
            qa_id=q.qa_id,
            seed=args.seed,
            english_gold=english.get(q.gold_passage_id, (None,))[0],
        )
        cond_row["answerable"] = q.answerable
        cond_row["answer_in_evidence"] = (
            None
            if condition is Condition.GOLD_ENGLISH
            else answer_in_evidence(q.answer_text, evidence)
        )
        if condition is Condition.GOLD_ENGLISH:
            _, n_sent, n_cap = english[q.gold_passage_id]
            cond_row["translation"] = {"sentences": n_sent, "capped": n_cap}
        conditions.append(cond_row)
        plans.append((q, [p for p in ranking if p.rank <= args.k], evidence, cond_row))
    generator = Generator(gen_cfg)
    records, retrieval_rows, timings = [], [], []
    for i, (q, hits, evidence, cond_row) in enumerate(plans, start=1):
        prompt = build_prompt(args.lang, q.question, evidence)
        retrieval_rows.append(retrieval_row(q.qa_id, q.gold_passage_id, hits))
        start = time.perf_counter()
        gen, cached = generator.generate(prompt)
        timings.append(timing_row(q.qa_id, gen, cached))
        records.append(
            Record(
                id=q.qa_id,
                lang=args.lang,
                split=args.split,
                source="natural",
                question=q.question,
                retrieved=evidence,
                generator=gen_cfg.record_info(),
                answer=gen.text,
                answerable=q.answerable,
                condition=condition,
            )
        )
        print(
            f"[{i}/{len(chosen)}] {q.qa_id} {condition.value} gold@{cond_row['gold_rank']} "
            f"{'cached' if cached else f'{time.perf_counter() - start:.0f}s'} "
            f"answerable={q.answerable}",
            flush=True,
        )
    write_jsonl(records, run.path("records.jsonl"))
    with run.path("retrieval.jsonl").open("w", encoding="utf-8") as f:
        for row in retrieval_rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    with run.path("generations.jsonl").open("w", encoding="utf-8") as f:
        for row in timings:
            print(json.dumps(row, ensure_ascii=False), file=f)
    with run.path("conditions.jsonl").open("w", encoding="utf-8") as f:
        for row in conditions:
            print(json.dumps(row, ensure_ascii=False), file=f)
    summary = summarise(timings, [r.answer for r in records])
    summary["condition"] = condition.value
    summary["sdpa_repeat_kv"] = getattr(generator.backend, "sdpa_repeat_kv", None)  # D-057
    checked = [c["answer_in_evidence"] for c in conditions if c["answer_in_evidence"] is not None]
    # None (unanswerable, or gold_english) is not "absent": count only questions checked
    summary["answer_in_evidence"] = {"shown": sum(checked), "checked": len(checked)}
    run.path("summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("summary:", json.dumps(summary), flush=True)
    print(f"wrote {len(records)} records to {run.dir}", flush=True)
    return records


def main(argv: list[str] | None = None) -> int:
    p = build_parser()
    args = p.parse_args(argv)
    check_args(p, args)
    with start_run(run_config(args), name=args.name, require_clean=args.require_clean) as run:
        generate(args, run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
