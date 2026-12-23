"""M1 val evaluation: ours + C2 vs ours vs B1 under the M1 protocol (T50, D-028, D-032).

Optional baselines on the same pilot records: ``--b2`` (LettuceDetect v2 zero-shot, D-035),
``--b3`` (an open LLM as judge, D-048), ``--b4`` (the generator's token uncertainty: max token
entropy and CCP, thresholds tuned like ours, D-031) and ``--b5`` (translate-test with
IndicTrans2, D-036).

``--guard`` adds the evidence-overlap guard (T65, D-038): IDF from the TRAIN passages, the
off-topic set (every pilot answer with another question's passages, :mod:`eval.offtopic`),
the guard threshold by D-038's rule, the system **ours + C2 + guard** on the pilot, and the
share of off-topic records each system flags (thresholds as tuned in-sample on the pilot).

    python scripts/run_val_eval.py --embedder me5-small --detection m1 --require-clean

1. Retrieve top-k for every val question of ``--lang`` (whole corpus) -> Recall@k, nDCG@k,
   MRR on answerable val questions, with all questions reported separately (D-040).
2. Build the val pilot set from val questions only, so test questions cannot change it
   (as ``diagnose_typed.py``; D-028: test stays untouched under M1).
3. Score once with the detection config's NLI model:
   * **ours + C2** = decompose -> NLI -> typed verifiers fused (``m1.yaml``, T48);
   * **ours** = the same scores with the typed results removed (the M0 detector);
   * **B1** = sentence claims, same NLI, no typed verifiers.
4. Thresholds under the protocol's objective, reported two ways (D-032):
   * ``in_sample``: tuned on all of val and applied to all of val (optimistic);
   * ``cross_validated``: k folds grouped by gold passage; each fold is decided with
     thresholds tuned on the other folds. This is the number to quote.
5. Write ``results/runs/<run_id>/`` and the summary ``results/m1/val_<lang>.json``
   (``val_<lang>_entity.json`` for ``--pilot entity``: IndicNER name swaps, T49, D-034).

Synthetic data: injected errors in copied passage sentences (``data/synth/pilot.py``).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict
from typing import NamedTuple

from indichallu.data.download import load_pinned_dataset, verified_local_path
from indichallu.data.loaders.indicqa import load_indicqa
from indichallu.data.schema import Record, ResponseLabel, Split, TypedChecks, write_jsonl
from indichallu.data.split import split_dataset
from indichallu.data.synth.pilot import build_pilot, candidate_sentences, entity_injector
from indichallu.detection.aggregate import Thresholds, decide
from indichallu.detection.baselines.judge import B3Stats, b3_detect, load_prompt
from indichallu.detection.baselines.lettuce import LettuceModel, b2_detect
from indichallu.detection.baselines.translate_test import B5Stats, b5_detect, source_texts
from indichallu.detection.baselines.uncertainty import SCORES as B4_SCORES
from indichallu.detection.baselines.uncertainty import B4Stats, TeacherForcer, claim_scores
from indichallu.detection.baselines.uncertainty import cross_validated as b4_cross_validated
from indichallu.detection.baselines.uncertainty import decide as b4_decide
from indichallu.detection.baselines.uncertainty import tune_threshold as b4_tune
from indichallu.detection.detector import (
    Detector,
    b1_claims,
    load_detection_config,
    load_ner,
    load_nli,
    nli_record,
)
from indichallu.detection.overlap import IdfTable
from indichallu.detection.tune import redecide, tune_thresholds
from indichallu.eval.detection import response_level_metrics
from indichallu.eval.fairness import by_language
from indichallu.eval.final import tree_hashes
from indichallu.eval.offtopic import choose_overlap, flagged, offtopic_records, overlap_only
from indichallu.eval.protocol import load_protocol
from indichallu.eval.refusals import answered, refusal_metrics
from indichallu.eval.retrieval import Query, retrieval_metrics
from indichallu.eval.spans import span_metrics_by_type
from indichallu.generation.generate import Generator, load_generator_config, make_backend
from indichallu.generation.prompts import build_prompt
from indichallu.languages import load_languages
from indichallu.retrieval.embed import REPO_ROOT, Embedder, load_embedder_config
from indichallu.retrieval.retrieve import Retriever
from indichallu.runs import gpu_peaks_gib, reset_gpu_peaks, start_run
from indichallu.text.wordalign import HFWordEmbedder
from indichallu.translation import SubprocessTranslator

EMBEDDING_CACHE = REPO_ROOT / "data" / "interim" / "embeddings"
SUMMARY_DIR = REPO_ROOT / "results" / "m1"
LABELS = {
    "typed": "val — synthetic {name} data (injected errors), M1 protocol (D-028, D-032)",
    "entity": "val — synthetic {name} entity/location errors (IndicNER swaps), M1 protocol "
    "(D-028, D-032, D-034)",
}
LANGUAGES = load_languages()


def label(pilot: str, lang: str) -> str:
    """The summary's label. A language not yet enabled (T51: its prompt and decomposition
    rules are still under native review) says so, so its numbers are never quoted as final."""
    language = LANGUAGES[lang]
    text = LABELS[pilot].format(name=language.name)
    if not language.enabled:
        text += f"; {language.name} not yet enabled (T51): provisional"
    return text


def strip_typed(record: Record, th: Thresholds) -> Record:
    """The record as the detector without typed verifiers scores it: the same claims and
    NLI scores with the typed results removed, re-decided at ``th``. Equal to running the
    M0 detector, because ``m1.yaml`` and ``m0.yaml`` share every NLI setting (T48)."""
    out = []
    for c in record.claims:
        bare = c.model_copy(update={"typed_checks": TypedChecks(), "typed_spans": []})
        out.append(decide(bare.text, bare.start, bare.end, bare.passage_scores, th).model_dump())
    return Record.model_validate({**record.model_dump(), "claims": out})


def report_cutoffs(k: int) -> tuple[int, ...]:
    """Retrieval cutoffs to report for top-``k`` retrieval: 1, 3, 5, 10 up to ``k``, and
    ``k`` itself; never deeper than what was retrieved (Codex on #39)."""
    return tuple(sorted({c for c in (1, 3, 5, 10) if c <= k} | {k}))


def gold_passage(record: Record) -> str:
    gold = [p.passage_id for p in record.retrieved if p.is_gold]
    return gold[0] if gold else record.id


def fold_of(record: Record, k: int) -> int:
    """Fold by a hash of the gold passage id: stable across runs and machines, and records
    that share a passage stay in one fold, so tuning never sees the held-out passages."""
    return int(hashlib.sha256(gold_passage(record).encode("utf-8")).hexdigest(), 16) % k


def source_id(record: Record) -> str:
    """The pilot record an off-topic record was made from (``<id>-off``, T65)."""
    return record.id.removesuffix("-off")


class Guard(NamedTuple):
    """How the evidence-overlap guard is calibrated under CV (T65, D-038)."""

    idf: IdfTable
    seed: int


def fold_overlap(rest: Sequence[Record], guard: Guard) -> tuple[float, str]:
    """D-038's threshold for one CV fold, from that fold's training records alone: off-topic
    pairs are built among them and re-scored for overlap (:func:`overlap_only`), so neither
    a held-out record nor a held-out passage shapes it (CodeRabbit on #57, #58). A fold with
    no disjoint pair or no faithful answer cannot calibrate the guard: it is off (0)."""
    pairs = overlap_only(rest, guard.idf, guard.seed)
    try:
        return choose_overlap(pairs, rest)[0], "chosen"
    except ValueError:
        return 0.0, "off: no off-topic pair or no faithful answer in the training folds"


def cross_validated(
    records: Sequence[Record],
    k: int,
    objective: str,
    overlap: float = 0.0,
    guard: Guard | None = None,
) -> tuple[list[Record], list[dict]]:
    """Each fold decided with thresholds tuned on the other folds (D-032). With a ``guard``
    (T65), the evidence-overlap threshold is also chosen per fold by D-038's rule from the
    training folds alone (:func:`fold_overlap`); otherwise it is the fixed ``overlap``."""
    if k < 2:
        raise ValueError("cross-validation needs k >= 2")
    out: list[Record] = []
    folds = []
    for f in range(k):
        held = [r for r in records if fold_of(r, k) == f]
        rest = [r for r in records if fold_of(r, k) != f]
        if not held:
            continue
        if not rest:
            raise ValueError(f"fold {f} holds every record; use more folds or more data")
        tau, how = overlap, None
        if guard is not None:
            tau, how = fold_overlap(rest, guard)
        th, _ = tune_thresholds(rest, objective=objective, overlap=tau)
        out += [redecide(r, th) for r in held]
        info = {"fold": f, "n_held_out": len(held), "thresholds": asdict(th)}
        if how is not None:
            info["guard"] = how
        folds.append(info)
    order = {r.id: i for i, r in enumerate(records)}
    return sorted(out, key=lambda r: order[r.id]), folds


def refusal_summary(records: Sequence[Record], mode: str) -> dict | None:
    """Refusal metrics when the protocol scores refusals as their own class (D-029); under
    ``refusals: claims`` (the M0 protocol) refusals are not detected, so there are none to
    report (Codex on #39: this used to abort a ``--protocol m0`` run)."""
    return refusal_metrics(records) if mode == "separate" else None


def flag_everything(records: Sequence[Record]) -> dict:
    """Scale reference: response F1 of flagging every answer (precision = share of
    hallucinated answers, recall = 1)."""
    n = len(records)
    pos = sum(
        r.labels is not None and r.labels.response is ResponseLabel.HALLUCINATED for r in records
    )
    p = pos / n if n else None
    return {"n": n, "positives": pos, "f1": (2 * p / (1 + p)) if p else None}


def metrics(decided: Sequence[Record]) -> dict:
    scored = answered(decided)
    return {
        "response": by_language(scored, response_level_metrics),
        "spans": by_language(scored, lambda rs: span_metrics_by_type(rs)["ALL"]),
        "spans_by_type": span_metrics_by_type(scored),
    }


def untyped(m: dict) -> dict:
    """Metrics of a detector that predicts untyped spans (B2): span scores per error type are
    undefined, so only ALL is kept and tables show — for the types (D-035, Codex on #45)."""
    return {**m, "spans_by_type": {"ALL": m["spans_by_type"]["ALL"]}}


def evaluate(
    records: Sequence[Record],
    objective: str,
    k: int,
    overlap: float = 0.0,
    offtopic: Sequence[Record] | None = None,
    guard: Guard | None = None,
) -> dict:
    """In-sample and cross-validated metrics of one system on val (D-032). ``overlap`` is a
    fixed evidence-overlap threshold (0 = off). With ``offtopic`` records and a ``guard``
    the threshold is chosen by D-038's rule instead: in-sample from all of val and its
    off-topic records, under CV per training fold (:func:`fold_overlap`)."""
    if (offtopic is None) != (guard is None):
        raise ValueError("the guard needs both its off-topic records and its calibration")
    scored = answered(records)
    if offtopic is not None:
        overlap, _ = choose_overlap(answered(offtopic), scored)
    th, grid = tune_thresholds(scored, objective=objective, overlap=overlap)
    in_sample = [redecide(r, th) for r in scored]
    cv, folds = cross_validated(scored, k, objective, overlap, guard)
    return {
        "in_sample": {"thresholds": asdict(th), **metrics(in_sample)},
        "cross_validated": {"k": k, "folds": folds, **metrics(cv)},
        "val_grid_size": len(grid),
        "_decided": {"in_sample": in_sample, "cross_validated": cv},
    }


def offtopic_report(
    offtopic: Sequence[Record], pilot: Sequence[Record], res: dict, k: int
) -> tuple[dict, list[Record]]:
    """Share of off-topic records a system flags, per language and pooled (CodeRabbit on #57):
    in-sample (the system's in-sample thresholds) and cross-validated (each record decided
    with the thresholds of the fold its pilot record was held out in)."""
    records = answered(offtopic)
    th = Thresholds(**res["in_sample"]["thresholds"])
    in_sample = [redecide(r, th) for r in records]
    fold_th = {f["fold"]: Thresholds(**f["thresholds"]) for f in res["cross_validated"]["folds"]}
    fold = {r.id: fold_of(r, k) for r in pilot}
    cv = [redecide(r, fold_th[fold[source_id(r)]]) for r in records]
    report = {
        "in_sample": by_language(in_sample, flagged),
        "cross_validated": by_language(cv, flagged),
    }
    return report, cv


MIN_SMOKE = 10  # fewer records can leave a CV fold or the off-topic pairing empty


def smoke_set(records: Sequence[Record], n: int) -> list[Record]:
    """About ``n`` pilot records for a trial run (``--smoke``): the ones with the longest
    evidence, since a long prompt is what runs a GPU out of memory (D-060). One question per
    gold passage, with all its records (faithful and injected), so the folds and the
    off-topic pairing still have different passages. In pilot order."""
    groups: dict[tuple[str, str], list[Record]] = {}
    for r in records:
        groups.setdefault((gold_passage(r), r.question), []).append(r)
    length = {k: sum(len(p.text) for p in rs[0].retrieved) for k, rs in groups.items()}
    chosen: set[str] = set()
    passages: set[str] = set()
    for key in sorted(groups, key=lambda k: (-length[k], k)):
        if len(chosen) >= n:
            break
        if key[0] not in passages:
            passages.add(key[0])
            chosen |= {r.id for r in groups[key]}
    return [r for r in records if r.id in chosen]


def speed(seconds: Sequence[float], prompt_tokens: Sequence[int | None] = ()) -> dict:
    """Seconds per record of a baseline's model, for planning GPU time (T62, T71)."""
    tokens = [t for t in prompt_tokens if t is not None]
    return {
        "records_timed": len(seconds),
        "mean_seconds": round(sum(seconds) / len(seconds), 2) if seconds else None,
        "max_seconds": round(max(seconds), 2) if seconds else None,
        "max_prompt_tokens": max(tokens, default=None),
    }


def retrieve(ds, split, which: Split, emb_cfg, k: int):
    """Top-``k`` passages of the whole corpus for the questions of split ``which``: the questions,
    their hits and the retrieval metrics (answerable questions; all questions separately)."""
    retriever = Retriever.build(
        Embedder(emb_cfg, cache_dir=EMBEDDING_CACHE),
        [x.passage_id for x in ds.passages],
        [x.text for x in ds.passages],
    )
    questions = [q for q in ds.questions if split.of_passage(q.gold_passage_id) is which]
    hits = retriever.retrieve(
        [q.question for q in questions],
        k=k,
        gold_passage_ids=[q.gold_passage_id for q in questions],
    )
    retriever.release()  # the GPU memory goes to the models below (D-060)
    flags = [tuple(hit.is_gold for hit in row) for row in hits]
    ks = report_cutoffs(k)
    corpus_size = len(ds.passages)  # k may exceed a small corpus (Codex on #39)
    per_lang = retrieval_metrics(
        [Query(row, n_relevant=int(q.answerable)) for q, row in zip(questions, flags, strict=True)],
        ks=ks,
        corpus_size=corpus_size,
    )
    all_questions = retrieval_metrics(
        [Query(row, n_relevant=1) for row in flags], ks=ks, corpus_size=corpus_size
    )
    retrieval = {
        "per_language": {ds.lang: per_lang},
        "pooled": per_lang,
        "all_questions": {"per_language": {ds.lang: all_questions}, "pooled": all_questions},
    }
    return questions, hits, retrieval


def b5_translator(run, b5_cfg: dict, records: Sequence[Record], lang: str, seed: int):
    """B5's translator, with every text of ``records`` translated or cached."""
    tcfg = b5_cfg["translator"]
    run.add_model("b5_translator", tcfg["model_id"], revision=tcfg["revision"])
    translator = SubprocessTranslator(
        tcfg["model_id"],
        tcfg["revision"],
        python=REPO_ROOT / tcfg["python"],
        device=None if tcfg.get("device") in (None, "auto") else tcfg["device"],
        batch_size=tcfg.get("batch_size", 16),
        num_beams=tcfg.get("num_beams", 5),
        max_length=tcfg.get("max_length", 256),
        seed=seed,
    )
    texts = sorted({t for r in records for t in source_texts(r)})
    translator.translate(texts, lang, "en")
    print(f"b5: {len(texts)} texts translated or cached", flush=True)
    return translator


def run_b2(run, b2_cfg: dict, records: Sequence[Record]) -> list[Record]:
    """Baseline B2 zero-shot (D-035). Its model is freed on return, before a later one loads."""
    run.add_model("b2", b2_cfg["model_id"], revision=b2_cfg["revision"])
    b2 = LettuceModel(
        b2_cfg["model_id"],
        b2_cfg["revision"],
        device=b2_cfg.get("device"),
        max_length=b2_cfg.get("max_length", 4096),
    )
    return [b2_detect(r, b2, b2_cfg.get("threshold", 0.5)) for r in records]


def run_b5(run, b5_cfg: dict, translator, records: Sequence[Record]):
    """Baseline B5 zero-shot (D-036): decided records and the projection counts. Its models are
    freed on return."""
    dcfg, acfg = b5_cfg["detector"], b5_cfg["aligner"]
    run.add_model("b5_detector", dcfg["model_id"], revision=dcfg["revision"])
    run.add_model("b5_aligner", acfg["model_id"], revision=acfg["revision"])
    detector = LettuceModel(
        dcfg["model_id"],
        dcfg["revision"],
        device=dcfg.get("device"),
        max_length=dcfg.get("max_length", 4096),
    )
    embedder = HFWordEmbedder(
        acfg["model_id"],
        acfg["revision"],
        layer=acfg.get("layer", 8),
        device=acfg.get("device"),
    )
    stats = B5Stats()
    threshold = dcfg.get("threshold", 0.5)
    decided = [b5_detect(r, translator, detector, embedder, threshold, stats) for r in records]
    run.path("b5_examples.json").write_text(
        json.dumps(stats.examples, ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
    return decided, stats


def score_b4(
    run, b4_cfg: dict, records: Sequence[Record], nli, nli_info: dict, context_passages: int
):
    """Baseline B4's claim scores (D-031): ``{record id: scored claims}`` and how they were made.
    ``records`` carry the claims of ours. The generator is freed on return."""
    import torch

    gen_cfg = load_generator_config(b4_cfg["generator"])
    if gen_cfg.backend != "hf_transformers":
        raise SystemExit("B4 needs the generator's logits: an hf_transformers config")
    if gen_cfg.context_passages != context_passages:
        raise SystemExit(
            f"the B4 generator config sees {gen_cfg.context_passages} passages, the "
            f"other systems {context_passages}: they must use the same evidence"
        )
    run.add_model("b4_generator", gen_cfg.model, revision=gen_cfg.hf_revision)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    reset_gpu_peaks()
    forcer = TeacherForcer(make_backend(gen_cfg), k=b4_cfg.get("alternatives", 10))
    b4_stats = B4Stats()
    scored, token_log, b4_seconds = {}, [], []
    for i, r in enumerate(records, start=1):
        began = time.perf_counter()
        claims = r.claims
        prompt = build_prompt(r.lang, r.question, r.retrieved[: gen_cfg.context_passages])
        toks = forcer.tokens(prompt, r.answer)
        spans = [(c.start, c.end) for c in claims]
        values = claim_scores(r.answer, spans, toks, nli.predict, b4_stats) if spans else []
        scored[r.id] = [
            {"text": c.text, "start": c.start, "end": c.end, **v}
            for c, v in zip(claims, values, strict=True)
        ]
        token_log.append({"id": r.id, "tokens": [asdict(x) for x in toks]})
        b4_seconds.append(time.perf_counter() - began)
        if i % 25 == 0 or i == len(records):
            print(f"b4: {i}/{len(records)} scored", flush=True)
    b4_memory = gpu_peaks_gib()
    b4_repeat_kv = getattr(forcer.backend, "sdpa_repeat_kv", None)  # D-057, before the free
    del forcer  # free the GPU before a later baseline loads its model
    gc.collect()
    run.path("b4_scores.jsonl").write_text(
        "".join(
            json.dumps({"id": k, "claims": v}, ensure_ascii=False) + "\n" for k, v in scored.items()
        ),
        "utf-8",
    )
    run.path("b4_tokens.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in token_log), "utf-8"
    )
    scoring = {
        "generator": gen_cfg.record_info(),
        "compute_dtype": gen_cfg.compute_dtype,
        "quantization": gen_cfg.quantization,
        "sdpa_repeat_kv": b4_repeat_kv,  # D-057
        "alternatives": b4_cfg.get("alternatives", 10),
        "threshold_grid": b4_cfg.get("threshold_grid", 19),
        "nli": nli_info,
        "counts": {k: v for k, v in asdict(b4_stats).items() if k != "examples"},
        # how much of CCP is a real comparison rather than the default of 1 (D-031)
        "skipped_token_share": (
            round(b4_stats.skipped_tokens / b4_stats.tokens, 4) if b4_stats.tokens else None
        ),
        "gpu_max_memory_gib": b4_memory,  # one per GPU
        "speed": speed(b4_seconds),  # forward pass and NLI
    }
    return scored, scoring


def run_b3(run, b3_cfg: dict, records: Sequence[Record], context_passages: int):
    """Baseline B3, the LLM judge, zero-shot (D-048): decided records and how they were made."""
    import torch

    gen_cfg = load_generator_config(b3_cfg["generator"])
    if gen_cfg.context_passages != context_passages:
        raise SystemExit(
            f"the B3 judge config sees {gen_cfg.context_passages} passages, the other "
            f"systems {context_passages}: they must judge the same evidence"
        )
    run.add_model("b3_judge", gen_cfg.model, revision=gen_cfg.hf_revision)
    template = load_prompt(REPO_ROOT / "configs" / "detection" / f"{gen_cfg.prompt_template}.txt")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    reset_gpu_peaks()
    judge = Generator(gen_cfg)
    b3_stats = B3Stats()
    replies, b3_gens = [], []

    def judged(rid: str, prompt: str):
        gen, cached = judge.generate(prompt)
        if not cached:
            b3_gens.append(gen)
        replies.append({"id": rid, "raw": gen.raw, "extra": gen.extra, "cached": cached})
        return gen, cached

    decided = []
    for i, r in enumerate(records, start=1):
        decided.append(b3_detect(r, lambda p, rid=r.id: judged(rid, p), template, b3_stats))
        if i % 25 == 0 or i == len(records):
            print(f"b3: {i}/{len(records)} judged", flush=True)
    run.path("b3_replies.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in replies), "utf-8"
    )
    b3_log = {k: v for k, v in asdict(b3_stats).items() if k != "examples"}
    run.path("b3_examples.json").write_text(
        json.dumps(b3_stats.examples, ensure_ascii=False, indent=1) + "\n", "utf-8"
    )
    info = {
        "parsing": b3_log,
        "generator": gen_cfg.record_info(),
        "stop_ids": getattr(judge.backend, "stop_ids", None),
        "sdpa_repeat_kv": getattr(judge.backend, "sdpa_repeat_kv", None),  # D-057
        "gpu_max_memory_gib": gpu_peaks_gib(),  # one per GPU
        "speed": speed(  # replies generated in this run, not cached ones
            [g.seconds for g in b3_gens if g.seconds is not None],
            [g.prompt_tokens for g in b3_gens],
        ),
    }
    return decided, info


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # Every in-scope language since T54 (D-046): month injection uses each language's CLDR
    # names. Languages not yet enabled (T51) are labelled provisional, see label().
    p.add_argument("--lang", default="hi", choices=list(LANGUAGES))
    p.add_argument("--embedder", default="me5-small")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--context-passages", type=int, default=3)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--detection", default="m1")
    p.add_argument("--protocol", default="m1")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument(
        "--pilot",
        default="typed",
        choices=sorted(LABELS),
        help="typed: NUMERICAL/TEMPORAL injections (T50); entity: IndicNER name swaps (T49)",
    )
    p.add_argument("--require-clean", action="store_true", help="refuse a dirty git tree")
    p.add_argument(
        "--b2",
        default=None,
        help="also run baseline B2 zero-shot with configs/detection/<name>.yaml (T57, D-035)",
    )
    p.add_argument(
        "--b3",
        default=None,
        help="also run baseline B3 (LLM as judge) with configs/detection/<name>.yaml "
        "(T58, D-048); needs the gpu extra (bitsandbytes) for a 4-bit judge",
    )
    p.add_argument(
        "--b4",
        default=None,
        help="also run baseline B4 (token entropy and CCP from the generator's logits) with "
        "configs/detection/<name>.yaml (T59, D-031)",
    )
    p.add_argument(
        "--b5",
        default=None,
        help="also run baseline B5 (translate-test) with configs/detection/<name>.yaml "
        "(T60, D-036); needs scripts/setup_translate_env.sh first",
    )
    p.add_argument(
        "--guard",
        action="store_true",
        help="also evaluate the evidence-overlap guard on the pilot and an off-topic set "
        "(T65, D-038)",
    )
    p.add_argument(
        "--smoke",
        type=int,
        default=None,
        metavar="N",
        help="trial run on about N pilot records with the longest evidence: shows that every "
        "system runs and fits the GPU, and how fast; writes nothing to results/m1",
    )
    args = p.parse_args(argv)
    if args.smoke is not None and args.smoke < MIN_SMOKE:
        p.error(f"--smoke needs at least {MIN_SMOKE} records")
    config = {"seed": args.seed, **{k: v for k, v in vars(args).items() if k != "seed"}}

    protocol = load_protocol(args.protocol)
    protocol.check_split(Split.VAL)
    det_cfg = load_detection_config(args.detection)
    if args.pilot == "entity" and "entity" not in (det_cfg.get("typed") or {}).get("verifiers", ()):
        p.error(
            "--pilot entity needs a detection config with the entity verifier, "
            f"not {args.detection}"
        )
    if not (det_cfg.get("typed") or {}).get("verifiers"):
        p.error(f"--detection {args.detection} has no typed verifiers; ours + C2 needs them")
    plain_cfg = {k: v for k, v in det_cfg.items() if k != "typed"}

    run_name = "m1-val" if args.smoke is None else "m1-val-smoke"
    with start_run(config, name=run_name, require_clean=args.require_clean) as run:
        run.meta["protocol"] = protocol.record()
        # the configs' content, not only their names: scripts/pool_val.py compares it (D-065)
        run.meta["detection_configs"] = {
            key: load_detection_config(name)
            for key in ("detection", "b2", "b3", "b4", "b5")
            if (name := getattr(args, key))
        }
        dataset = load_pinned_dataset()
        ds = load_indicqa(verified_local_path(dataset, args.lang), args.lang)
        split = split_dataset(ds)
        emb_cfg = load_embedder_config(args.embedder)
        run.add_model("embedder", emb_cfg.model_id, revision=emb_cfg.revision, config=args.embedder)
        run.add_model("nli", det_cfg["nli"]["model_id"], revision=det_cfg["nli"]["revision"])

        # 1. retrieval over the whole corpus, for val questions only
        questions, hits, retrieval = retrieve(ds, split, Split.VAL, emb_cfg, args.k)
        print("retrieval (val):", json.dumps(retrieval["pooled"]), flush=True)

        # 2. the val pilot set, built from val questions alone
        top = {q.qa_id: h[: args.context_passages] for q, h in zip(questions, hits, strict=True)}
        ner = None
        if args.pilot == "entity" or "entity" in det_cfg["typed"]["verifiers"]:
            ner = load_ner(det_cfg)  # one IndicNER model for the pilot and the detector
            run.add_model("ner", det_cfg["ner"]["model_id"], revision=det_cfg["ner"]["revision"])
        if args.pilot == "entity":
            sentences = candidate_sentences(ds, split, top, splits=(Split.VAL,))  # by split
            pilot, pilot_stats = build_pilot(
                ds,
                split,
                top,
                splits=(Split.VAL,),
                seed=args.seed,
                injector=entity_injector(ner, sentences),
                nothing_to_inject="nothing to inject (no name with a replacement)",
            )
        else:
            pilot, pilot_stats = build_pilot(ds, split, top, splits=(Split.VAL,), seed=args.seed)
        assert all(r.split is Split.VAL for r in pilot)
        if args.smoke is not None:
            pilot = smoke_set(pilot, args.smoke)
        print("pilot set (val):", dict(pilot_stats), len(pilot), "records", flush=True)

        translator = None
        if args.b5:  # translate first, so a broken side environment fails before the NLI work
            b5_cfg = load_detection_config(args.b5)["b5"]
            translator = b5_translator(run, b5_cfg, pilot, ds.lang, args.seed)

        idf = offtopic = off_stats = None
        if args.guard:  # T65, D-038: IDF from TRAIN passages only; the off-topic set
            train = [x.text for x in ds.passages if split.of_passage(x.passage_id) is Split.TRAIN]
            idf = IdfTable.from_texts(train)
            offtopic, off_stats = offtopic_records(pilot, seed=args.seed)
            print(
                "off-topic set:", off_stats, f"| IDF from {idf.n_docs} train passages", flush=True
            )

        # 3. score once per claim function; "ours" reuses the C2 run's NLI scores
        nli = load_nli(det_cfg)
        c2 = Detector.from_config(
            det_cfg, ds.lang, nli=nli, refusals=protocol.refusals, ner=ner, overlap_idf=idf
        )
        scored_c2 = [c2.detect(r) for r in pilot]
        b1 = Detector.from_config(
            plain_cfg, ds.lang, nli=nli, claim_fn=b1_claims, refusals=protocol.refusals
        )
        start_th = Thresholds(**det_cfg["thresholds"])
        systems = {
            "ours_c2": scored_c2,
            "ours": [strip_typed(r, start_th) for r in scored_c2],
            "b1_sentence_nli": [b1.detect(r) for r in pilot],
        }
        guard_offtopic = {}
        guard = None
        if args.guard:  # the guard threshold by D-038's rule, from overlap scores alone
            off_c2 = [c2.detect(r) for r in offtopic]
            off_scored = {
                "ours_c2": off_c2,
                "ours": [strip_typed(r, start_th) for r in off_c2],
                "b1_sentence_nli": [b1.detect(r) for r in offtopic],
                "ours_c2_guard": off_c2,
            }
            # in-sample diagnostic on all of val; CV chooses it per training fold (evaluate)
            tau, table = choose_overlap(answered(off_c2), answered(scored_c2))
            guard = {
                "rule": "D-038",
                "idf": {"split": "train", "passages": idf.n_docs},
                "overlap_in_sample": tau,
                "grid_in_sample": table,
            }
            systems["ours_c2_guard"] = scored_c2
            guard_offtopic["ours_c2_guard"] = off_c2
            print("guard threshold (D-038, in-sample):", tau, flush=True)

        # 4. thresholds and metrics
        results = {}
        for name, records in systems.items():
            res = evaluate(
                records,
                protocol.threshold_objective,
                args.folds,
                offtopic=guard_offtopic.get(name),
                guard=Guard(idf, args.seed) if name in guard_offtopic else None,
            )
            decided = res.pop("_decided")
            write_jsonl(decided["cross_validated"], run.path(f"{name}.val.cv.jsonl"))
            write_jsonl(decided["in_sample"], run.path(f"{name}.val.in_sample.jsonl"))
            res["refusals"] = refusal_summary(records, protocol.refusals)
            results[name] = res
            cv = res["cross_validated"]
            print(
                name,
                "in-sample thresholds",
                res["in_sample"]["thresholds"],
                "| CV response F1",
                cv["response"]["pooled"]["f1"],
                "AUROC",
                cv["response"]["pooled"]["auroc"],
                "span F1",
                cv["spans"]["pooled"]["span_f1"],
                flush=True,
            )

        off_results = None
        if args.guard:  # every off-topic record should be flagged
            off_results = {"set": off_stats, "systems": {}}
            for name, records in off_scored.items():
                report, decided = offtopic_report(records, pilot, results[name], args.folds)
                write_jsonl(decided, run.path(f"{name}.offtopic.cv.jsonl"))
                off_results["systems"][name] = report
                print(
                    name,
                    "off-topic flagged (CV)",
                    report["cross_validated"]["pooled"],
                    flush=True,
                )

        if args.b2:  # baseline B2: zero-shot, its own decision rule, no tuning (D-035)
            b2_cfg = load_detection_config(args.b2)["b2"]
            decided = run_b2(run, b2_cfg, pilot)
            write_jsonl(decided, run.path("b2_lettucedetect.val.zero_shot.jsonl"))
            results["b2_lettucedetect"] = {
                "zero_shot": {
                    "threshold": b2_cfg.get("threshold", 0.5),
                    **untyped(metrics(decided)),
                },
            }
            zs = results["b2_lettucedetect"]["zero_shot"]
            print(
                "b2_lettucedetect zero-shot | response F1",
                zs["response"]["pooled"]["f1"],
                "AUROC",
                zs["response"]["pooled"]["auroc"],
                "span F1",
                zs["spans"]["pooled"]["span_f1"],
                flush=True,
            )

        if args.b5:  # baseline B5: translate-test, zero-shot, no tuning (D-036)
            decided, stats = run_b5(run, b5_cfg, translator, pilot)
            threshold = b5_cfg["detector"].get("threshold", 0.5)
            write_jsonl(decided, run.path("b5_translate_test.val.zero_shot.jsonl"))
            results["b5_translate_test"] = {
                "zero_shot": {"threshold": threshold, **untyped(metrics(decided))},
                "projection": stats.as_dict(),
            }
            zs = results["b5_translate_test"]["zero_shot"]
            print(
                "b5_translate_test zero-shot | response F1",
                zs["response"]["pooled"]["f1"],
                "AUROC",
                zs["response"]["pooled"]["auroc"],
                "span F1",
                zs["spans"]["pooled"]["span_f1"],
                "| projection",
                stats.as_dict(),
                flush=True,
            )

        if args.b4:  # baseline B4: the generator's own uncertainty, tuned like ours (D-031)
            b4_cfg = load_detection_config(args.b4)["b4"]
            # ours' records: the same claims, and the same answers set aside as refusals
            # (the detector marks refusals on its own copies, not on the pilot; CodeRabbit)
            b4_records = answered(systems["ours"])
            grid = b4_cfg.get("threshold_grid", 19)
            scored, scoring = score_b4(
                run, b4_cfg, b4_records, nli, nli_record(det_cfg, nli), args.context_passages
            )
            for score in B4_SCORES:
                name = f"b4_{score}"
                objective = protocol.threshold_objective
                th, table = b4_tune(b4_records, scored, score, objective, grid)
                in_sample = [b4_decide(r, scored[r.id], score, th) for r in b4_records]
                cv, folds = b4_cross_validated(
                    b4_records, scored, score, objective, args.folds, fold_of, grid
                )
                write_jsonl(cv, run.path(f"{name}.val.cv.jsonl"))
                write_jsonl(in_sample, run.path(f"{name}.val.in_sample.jsonl"))
                results[name] = {
                    "in_sample": {"threshold": th, **untyped(metrics(in_sample))},
                    "cross_validated": {"k": args.folds, "folds": folds, **untyped(metrics(cv))},
                    "val_grid_size": len(table),
                    "scoring": scoring,
                }
                c = results[name]["cross_validated"]
                print(
                    name,
                    "in-sample threshold",
                    th,
                    "| CV response F1",
                    c["response"]["pooled"]["f1"],
                    "AUROC",
                    c["response"]["pooled"]["auroc"],
                    "span F1",
                    c["spans"]["pooled"]["span_f1"],
                    "| counts",
                    scoring["counts"],
                    flush=True,
                )

        nli_info = nli_record(det_cfg, nli)  # D-026, D-042
        del nli, c2, b1  # every NLI score is done: free the GPU for the judge (D-060)

        if args.b3:  # baseline B3: LLM as judge, zero-shot, its verdict decides (D-048)
            b3_cfg = load_detection_config(args.b3)["b3"]
            decided, b3_info = run_b3(run, b3_cfg, pilot, args.context_passages)
            write_jsonl(decided, run.path("b3_judge.val.zero_shot.jsonl"))
            results["b3_judge"] = {"zero_shot": untyped(metrics(decided)), **b3_info}
            zs = results["b3_judge"]["zero_shot"]
            print(
                "b3_judge zero-shot | response F1",
                zs["response"]["pooled"]["f1"],
                "AUROC",
                zs["response"]["pooled"]["auroc"],
                "span F1",
                zs["spans"]["pooled"]["span_f1"],
                "| parsing",
                b3_info["parsing"],
                flush=True,
            )

        text_label = label(args.pilot, args.lang)
        if args.smoke is not None:
            text_label = f"SMOKE RUN on {len(pilot)} records, not a result; {text_label}"
        summary = {
            "label": text_label,
            "pilot": args.pilot,
            "run_id": run.id,
            "git_commit": run.meta["git"]["commit"],
            "dirty": run.meta["git"]["dirty"],
            "protocol": protocol.record(),
            "embedder": {
                "name": args.embedder,
                "model_id": emb_cfg.model_id,
                "revision": emb_cfg.revision,
            },
            "nli": nli_info,
            "typed": det_cfg["typed"],
            "dataset": {"repo": dataset.repo, "revision": dataset.revision, "lang": args.lang},
            # everything the one test run must repeat (scripts/run_test_eval.py, D-078)
            "setup": {
                "config": config,
                "detection_configs": run.meta["detection_configs"],
                "models": run.meta["models"],
                "trees": tree_hashes(),
            },
            "retrieval_val": retrieval,
            "pilot_set": dict(pilot_stats),
            "pilot_records": len(pilot),
            "flag_everything": by_language(answered(pilot), flag_everything),
            "detection_val": results,
        }
        if args.guard:
            summary["guard"] = guard
            summary["offtopic"] = off_results
        text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        run.path("summary.json").write_text(text, "utf-8")
        if args.smoke is not None:
            for name, res in results.items():
                info = res.get("scoring", res)
                if "speed" in info:
                    print(name, info["speed"], "peak GiB", info["gpu_max_memory_gib"], flush=True)
            print("smoke run done: nothing written to results/m1", flush=True)
            return 0
        SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
        name = (
            f"val_{args.lang}.json"
            if args.pilot == "typed"
            else f"val_{args.lang}_{args.pilot}.json"
        )
        (SUMMARY_DIR / name).write_text(text, "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
