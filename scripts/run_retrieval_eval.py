"""Embedder choice on val, all languages (PLAN T55, DECISIONS D-040).

    python scripts/run_retrieval_eval.py --embedders bge-m3 me5-large --require-clean

For every embedder and every language: embed the language's whole IndicQA corpus, retrieve
the top ``--k`` passages for each **val** question (split D-018), and score them against
the question's gold passage: Recall@1/3/5/10, nDCG@k and MRR, per language, pooled over
all languages, macro-averaged and worst-language (CLAUDE.md §3 row 16).

Unanswerable questions are retrieved but excluded from these metrics (PLAN data plan:
"kept, flagged, and excluded from retrieval metrics"); each language reports them as
``n_excluded``. The same metrics over all val questions, unanswerable ones included, are
reported separately under ``all_questions`` (CodeRabbit on #63).

The embedder is then chosen by D-040's rule, fixed before any number existed: the highest
macro Recall@3 (3 = the passages the generator and the detector see), then the higher
worst-language Recall@3, then the higher macro MRR, then bge-m3 (D-020's primary), then the
order given on the command line. Retrieval only: no generation or detection, so it does not
wait for T52-T54.

Writes ``results/runs/<run_id>/retrieval.json`` and the summary
``results/m1/retrieval_val.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict

from indichallu.data.download import load_pinned_dataset, verified_local_path
from indichallu.data.loaders.indicqa import load_indicqa
from indichallu.data.schema import Split
from indichallu.data.split import load_split_config, split_dataset
from indichallu.eval.fairness import summarize_languages
from indichallu.eval.protocol import load_protocol
from indichallu.eval.retrieval import Query, retrieval_metrics
from indichallu.languages import load_languages
from indichallu.retrieval.embed import REPO_ROOT, Embedder, load_embedder_config
from indichallu.retrieval.retrieve import Retriever
from indichallu.runs import start_run

EMBEDDING_CACHE = REPO_ROOT / "data" / "interim" / "embeddings"
SUMMARY = REPO_ROOT / "results" / "m1" / "retrieval_val.json"
RULE = (
    "D-040: highest macro Recall@3 over languages; ties: higher worst-language Recall@3, "
    "then higher macro MRR, then bge-m3 (D-020's primary), then command-line order"
)
PRIMARY = "bge-m3"
SELECTION_K = 3  # Recall@3 decides, so at least 3 passages must be retrieved


def report_cutoffs(k: int) -> tuple[int, ...]:
    """1, 3, 5, 10 up to ``k``, and ``k`` itself (as ``run_val_eval.py``)."""
    return tuple(sorted({c for c in (1, 3, 5, 10) if c <= k} | {k}))


def language_queries(retriever: Retriever, questions, k: int) -> tuple[list[Query], list[Query]]:
    """(answerable-only queries, all-question queries) for the same retrieval: an
    unanswerable question has no relevant passage in the first list, so the metrics leave
    it out and count it as excluded."""
    hits = retriever.retrieve(
        [q.question for q in questions],
        k=k,
        gold_passage_ids=[q.gold_passage_id for q in questions],
    )
    flags = [tuple(x.is_gold for x in h) for h in hits]
    answerable = [
        Query(f, n_relevant=int(q.answerable)) for q, f in zip(questions, flags, strict=True)
    ]
    return answerable, [Query(f, n_relevant=1) for f in flags]


def evaluate_embedder(
    name: str, langs: Sequence[str], k: int, embedder_factory=None, dataset=None
) -> dict:
    """Per-language, pooled, macro and worst-language retrieval metrics for one embedder."""
    cfg = load_embedder_config(name)
    embedder = (embedder_factory or (lambda c: Embedder(c, cache_dir=EMBEDDING_CACHE)))(cfg)
    dataset = dataset or load_pinned_dataset()
    ks = report_cutoffs(k)
    per_language, pooled_queries, sizes, timing = {}, [], [], {}
    all_per_language, all_pooled = {}, []
    for lang in langs:
        start = time.perf_counter()
        ds = load_indicqa(verified_local_path(dataset, lang), lang)
        split = split_dataset(ds)
        retriever = Retriever.build(
            embedder, [p.passage_id for p in ds.passages], [p.text for p in ds.passages]
        )
        questions = [q for q in ds.questions if split.of_passage(q.gold_passage_id) is Split.VAL]
        queries, everything = language_queries(retriever, questions, k)
        per_language[lang] = {
            **retrieval_metrics(queries, ks=ks, corpus_size=len(ds.passages)),
            "corpus_passages": len(ds.passages),
        }
        all_per_language[lang] = retrieval_metrics(everything, ks=ks, corpus_size=len(ds.passages))
        pooled_queries += queries
        all_pooled += everything
        sizes.append(len(ds.passages))
        timing[lang] = round(time.perf_counter() - start, 1)
        print(f"{name} {lang}: {json.dumps(per_language[lang])}", flush=True)
    pooled = retrieval_metrics(pooled_queries, ks=ks, corpus_size=min(sizes))
    out = summarize_languages(per_language, pooled)
    out["all_questions"] = summarize_languages(
        all_per_language, retrieval_metrics(all_pooled, ks=ks, corpus_size=min(sizes))
    )
    out["model_id"], out["revision"] = cfg.model_id, cfg.revision
    out["seconds_per_language"] = timing
    return out


def choose(results: dict[str, dict]) -> str:
    """D-040's rule over the embedders. Every result must have Recall@3 (``--k`` >= 3), so
    the rule never falls back to another metric silently (CodeRabbit on #62)."""
    order = list(results)

    def key(name: str):
        r = results[name]
        macro, worst = r["macro"].get("recall@3"), (r["worst"].get("recall@3") or {}).get("value")
        if macro is None or worst is None:
            raise ValueError(f"{name}: no Recall@3 to choose by (retrieve at least 3 passages)")
        return (macro, worst, r["macro"].get("mrr") or 0.0, name == PRIMARY, -order.index(name))

    return max(order, key=key)


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover - torch is a core dependency
        pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--embedders", nargs="+", default=["bge-m3", "me5-large"])
    p.add_argument("--langs", nargs="+", default=None, help="default: every configured language")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--protocol", default="m1")
    p.add_argument("--require-clean", action="store_true", help="refuse a dirty git tree")
    args = p.parse_args(argv)
    langs = args.langs or list(load_languages())
    unknown = set(langs) - set(load_languages())
    if unknown:
        p.error(f"unknown languages: {sorted(unknown)}")
    if len(set(args.embedders)) != len(args.embedders):
        p.error("each embedder once")
    if len(set(langs)) != len(langs):  # a repeated language would count twice when pooled
        p.error("each language once")
    if args.k < SELECTION_K:
        p.error(f"--k must be at least {SELECTION_K}: D-040 chooses by Recall@{SELECTION_K}")
    load_protocol(args.protocol).check_split(Split.VAL)
    config = {"seed": args.seed, **{k: v for k, v in vars(args).items() if k != "seed"}}
    config["langs"] = langs
    # the resolved settings, not only the CLI (CLAUDE.md §2; CodeRabbit on #63)
    config["embedder_configs"] = {n: asdict(load_embedder_config(n)) for n in args.embedders}
    split_cfg = asdict(load_split_config())
    config["split_config"] = {
        **split_cfg,
        "ratios": {str(k): v for k, v in split_cfg["ratios"].items()},
    }

    with start_run(config, name="t55-retrieval", require_clean=args.require_clean) as run:
        dataset = load_pinned_dataset()
        results = {}
        for name in args.embedders:
            cfg = load_embedder_config(name)
            run.add_model(f"embedder:{name}", cfg.model_id, revision=cfg.revision, config=name)
            results[name] = evaluate_embedder(name, langs, args.k, dataset=dataset)
            _free_gpu()
        chosen = choose(results)
        summary = {
            "run_id": run.id,
            "git_commit": run.meta["git"]["commit"],
            "dirty": run.meta["git"]["dirty"],
            "label": "val — answerable IndicQA questions, retrieval only (T55)",
            "split": "val",
            "k": args.k,
            "dataset": {"repo": dataset.repo, "revision": dataset.revision},
            "languages": langs,
            "embedders": results,
            "rule": RULE,
            "chosen": chosen,
        }
        text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        run.path("retrieval.json").write_text(text, "utf-8")
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY.write_text(text, "utf-8")
        print(f"chosen by D-040: {chosen}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
