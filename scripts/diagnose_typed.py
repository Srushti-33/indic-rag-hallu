"""Val-only diagnostic for the typed verifiers on the M0 synthetic Hindi set (T46/T47, D-030).

    python scripts/diagnose_typed.py --embedder me5-small

Builds the synthetic pilot set the way run_pilot_eval.py does (same seed, passage split,
retrieval and top-3 evidence) but from the requested split ONLY (val under m1; test is
refused and never read), so no held-out question can change the val injections. Checks
each whole answer against its three evidence passages with the NUMERICAL verifier, the
TEMPORAL verifier, and either of the two. No NLI model, so it runs on CPU in about a minute.
Reports, per checker and injected error type:

* flag rate: hallucinated answers with at least one flagged mention;
* localised: of those, how many have a flagged span that overlaps the gold span;
* false-flag rate: faithful answers with a flagged mention;
* missed: the id and gold text of each injected error not flagged on its gold span.

Writes ``results/runs/<run_id>/typed_checks.json``. A diagnostic of components, not a
detector result: the fused detector is evaluated in T50.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

from indichallu.data.download import load_pinned_dataset, verified_local_path
from indichallu.data.loaders.indicqa import load_indicqa
from indichallu.data.schema import ResponseLabel, Split
from indichallu.data.split import split_dataset
from indichallu.data.synth.pilot import build_pilot
from indichallu.detection.typed.numeric import check_numbers
from indichallu.detection.typed.temporal import check_dates
from indichallu.eval.protocol import load_protocol
from indichallu.retrieval.embed import REPO_ROOT, Embedder, load_embedder_config
from indichallu.retrieval.retrieve import Retriever
from indichallu.runs import start_run

EMBEDDING_CACHE = REPO_ROOT / "data" / "interim" / "embeddings"


def rate(k: int, n: int) -> float | None:
    return k / n if n else None


Spans = list[tuple[int, int]]


def numeric_spans(answer: str, evidence: list[str], lang: str) -> tuple[Spans, Spans]:
    """(flagged spans, every mention's span) of the NUMERICAL verifier."""
    c = check_numbers(answer, evidence, lang)
    return [(m.start, m.end) for m in c.mismatched], [
        (m.start, m.end) for m in c.matched + c.mismatched
    ]


def temporal_spans(answer: str, evidence: list[str], lang: str) -> tuple[Spans, Spans]:
    """(flagged spans: the disagreeing fields, every date mention's span) of TEMPORAL."""
    c = check_dates(answer, evidence, lang)
    mentions = [(m.start, m.end) for m in c.matched] + [
        (x.mention.start, x.mention.end) for x in c.mismatched
    ]
    return [(x.start, x.end) for x in c.mismatched], mentions


def either_spans(answer: str, evidence: list[str], lang: str) -> tuple[Spans, Spans]:
    n, t = numeric_spans(answer, evidence, lang), temporal_spans(answer, evidence, lang)
    return n[0] + t[0], n[1] + t[1]


CHECKERS = {"numeric": numeric_spans, "temporal": temporal_spans, "either": either_spans}


def summarise(records: list, checker: str = "numeric") -> dict:
    check = CHECKERS[checker]
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    misses: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        flagged, mentions = check(r.answer, [p.text for p in r.retrieved], r.lang)
        if r.labels.response is ResponseLabel.FAITHFUL:
            c = by_type["faithful"]
            c["n"] += 1
            c["n_flagged"] += bool(flagged)
            continue
        (gold,) = r.labels.spans  # the pilot injects exactly one error per answer
        c = by_type[gold.type.value]
        c["n"] += 1
        c["n_flagged"] += bool(flagged)
        c["n_localised"] += any(s < gold.end and gold.start < e for s, e in flagged)
        c["n_gold_covered"] += any(s < gold.end and gold.start < e for s, e in mentions)
        if not any(s < gold.end and gold.start < e for s, e in flagged):
            misses[gold.type.value].append({"id": r.id, "gold": r.answer[gold.start : gold.end]})
    out = {}
    for t, c in sorted(by_type.items()):
        out[t] = dict(c)
        out[t]["flag_rate"] = rate(c["n_flagged"], c["n"])
        if t != "faithful":
            out[t]["localised_rate"] = rate(c["n_localised"], c["n_flagged"])
            out[t]["missed"] = misses[t]  # not flagged on the gold span, for inspection
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lang", default="hi")
    p.add_argument("--embedder", default="me5-small")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--context-passages", type=int, default=3)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--split", default="val", choices=[s.value for s in Split])
    p.add_argument("--protocol", default="m1")
    args = p.parse_args(argv)
    protocol = load_protocol(args.protocol)
    try:
        protocol.check_split(args.split)
    except PermissionError as e:
        p.error(str(e))
    config = {"seed": args.seed, **{k: v for k, v in vars(args).items() if k != "seed"}}

    with start_run(config, name="diagnose-typed") as run:
        run.meta["protocol"] = protocol.record()
        dataset = load_pinned_dataset()
        ds = load_indicqa(verified_local_path(dataset, args.lang), args.lang)
        split = split_dataset(ds)
        emb_cfg = load_embedder_config(args.embedder)
        run.add_model("embedder", emb_cfg.model_id, revision=emb_cfg.revision, config=args.embedder)
        retriever = Retriever.build(
            Embedder(emb_cfg, cache_dir=EMBEDDING_CACHE),
            [x.passage_id for x in ds.passages],
            [x.text for x in ds.passages],
        )
        # Only the requested split goes into retrieval and the pilot builder: build_pilot's
        # seeded RNG and its alternation of error types run over every accepted question, so
        # test questions would otherwise change the val injections (Codex on #35, D-028).
        wanted = Split(args.split)
        questions = [q for q in ds.questions if split.of_passage(q.gold_passage_id) is wanted]
        hits = retriever.retrieve(
            [q.question for q in questions],
            k=args.k,
            gold_passage_ids=[q.gold_passage_id for q in questions],
        )
        top = {q.qa_id: h[: args.context_passages] for q, h in zip(questions, hits, strict=True)}
        chosen, _ = build_pilot(ds, split, top, splits=(wanted,), seed=args.seed)
        assert all(r.split is wanted for r in chosen)
        result = {
            "split": args.split,
            "records": len(chosen),
            **{name: summarise(chosen, name) for name in CHECKERS},
        }
        run.path("typed_checks.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), "utf-8"
        )
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
