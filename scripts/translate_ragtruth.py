"""Translated RAGTruth (PLAN T61, DECISIONS D-047): RAGTruth's QA responses in every in-scope
language, hallucinated spans carried through IndicTrans2 by markers.

    python scripts/translate_ragtruth.py download
    bash scripts/setup_translate_env.sh                  # IndicTrans2 side environment (GPU)
    python -u scripts/translate_ragtruth.py pilot --require-clean
    python -u scripts/translate_ragtruth.py run --langs hi mr --require-clean

``pilot`` translates the same hallucinated train responses with every marker style of
``configs/data/translate_ragtruth.yaml`` into every language and reports, per language and
style, the share of responses whose markers all survive, plus the translation speed. The
style is then chosen by D-047's rule, fixed before the pilot: the highest survival pooled
over all nine languages; a tie goes to the style listed first. A pilot over fewer languages
reports its measurements but chooses no style. The style and the per-language
cap (``max_responses``, from the measured speed) are written into the config by hand, in the
pull request that reports the pilot, before ``run``.

``run`` translates the selected responses with their questions and passages, drops every
response whose markers break (never guessed) or any of whose texts (answer sentences,
question, passages) came back cut at the translator's length limit, and writes
``data/processed/ragtruth/<lang>.jsonl`` (schema records, gitignored) and
``results/m1/ragtruth_translation.json`` (counts per language; a language run again
replaces its entry). Translations are cached
(``data/interim/translations``) and requested in chunks, so a stopped session resumes; the
summary is written after each language.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

from indichallu.data.download import (
    RAGTRUTH_CONFIG,
    fetch,
    load_pinned_dataset,
    verified_local_path,
)
from indichallu.data.loaders.ragtruth import RTResponse, load_ragtruth
from indichallu.data.schema import Split, write_jsonl
from indichallu.data.synth.translate_ragtruth import (
    Assembled,
    assemble,
    has_mixed_sentence,
    join_translations,
    mark_sentences,
    plain_sentences,
    to_record,
    uses_markers,
)
from indichallu.languages import load_languages
from indichallu.retrieval.embed import REPO_ROOT
from indichallu.runs import start_run
from indichallu.translation import SubprocessTranslator

CONFIG = REPO_ROOT / "configs" / "data" / "translate_ragtruth.yaml"
OUT_DIR = REPO_ROOT / "data" / "processed" / "ragtruth"
PILOT_SUMMARY = REPO_ROOT / "results" / "m1" / "ragtruth_marker_pilot.json"
RUN_SUMMARY = REPO_ROOT / "results" / "m1" / "ragtruth_translation.json"
CHUNK = 2000  # texts per translator call: the cache is written after each call
CAPPED = "translation hit the length limit"
# Cache key version: entries from before the row-wise cut check (D-047) are never reused.
CACHE_VERSION = 2


def run_config(args, cfg: dict) -> dict:
    """What the run folder records: the arguments and the config, YAML-safe (lists)."""
    plain = {**cfg, "markers": {k: list(v) for k, v in cfg["markers"].items()}}
    return {"seed": args.seed, "command": args.command, "langs": args.langs, "config": plain}


def load_config(path: Path = CONFIG) -> dict:
    cfg = yaml.safe_load(path.read_text("utf-8"))
    cfg["markers"] = {name: tuple(pair) for name, pair in cfg["markers"].items()}
    if any(len(pair) != 2 for pair in cfg["markers"].values()):
        raise ValueError(f"{path}: every marker style is an [open, close] pair")
    if cfg.get("style") is not None and cfg["style"] not in cfg["markers"]:
        raise ValueError(f"{path}: style {cfg['style']!r} is not one of the marker styles")
    return cfg


def responses(cfg: dict) -> list[RTResponse]:
    """The task's responses of acceptable quality, sorted by response id."""
    pinned = load_pinned_dataset(RAGTRUTH_CONFIG)
    rows = load_ragtruth(
        verified_local_path(pinned, "response"),
        verified_local_path(pinned, "source_info"),
        task=cfg["task"],
    )
    return [r for r in rows if r.quality in cfg["quality"]]


def pilot_responses(rows: list[RTResponse], cfg: dict) -> list[RTResponse]:
    """The pilot's sample: hallucinated train responses free of every style's markers, the
    first by response id (D-047). Responses with a sentence mixing both relations are left
    out: they are dropped whatever the markers, so they would measure nothing about them."""
    styles = list(cfg["markers"].values())
    eligible = [
        r
        for r in rows
        if r.spans
        and r.split == "train"
        and not any(uses_markers(r.response, m) for m in styles)
        and not has_mixed_sentence(r)
    ]
    return eligible[: cfg["pilot"]["responses"]]


def select(rows: list[RTResponse], cap: int | None, seed: int) -> list[RTResponse]:
    """Up to ``cap`` responses of one split: hallucinated ones first up to half the cap,
    the rest filled with the others (each group in a seeded order), sorted by id. The same
    responses for every language, so languages are comparable (C5)."""
    if cap is None or len(rows) <= cap:
        return rows
    rng = random.Random(seed)
    hal = [r for r in rows if r.spans]
    other = [r for r in rows if not r.spans]
    rng.shuffle(hal)
    rng.shuffle(other)
    n_hal = min(len(hal), max(math.ceil(cap / 2), cap - len(other)))
    chosen = hal[:n_hal] + other[: cap - n_hal]
    return sorted(chosen, key=lambda r: int(r.response_id))


def span_bucket(n: int) -> str:
    """The span-count group a response is reported in.

    >>> [span_bucket(n) for n in (0, 1, 2, 3, 7)]
    ['0', '1', '2', '3+', '3+']
    """
    return "3+" if n >= 3 else str(n)


def by_spans(chosen: list[RTResponse], kept_ids: set[str]) -> dict:
    """Selected and kept responses by number of spans, so the run shows whether broken
    markers drop multi-span hallucinations more often than others (a selection bias the
    dataset card must state, D-047)."""
    out: dict[str, dict[str, int]] = {}
    for r in chosen:
        row = out.setdefault(span_bucket(len(r.spans)), {"selected": 0, "kept": 0})
        row["selected"] += 1
        row["kept"] += r.response_id in kept_ids
    return dict(sorted(out.items()))


def prevalence(rows: list[RTResponse], chosen: list[RTResponse]) -> dict:
    """Per RAGTruth split: hallucinated / all responses before and after :func:`select`.
    A cap over-samples hallucinated responses, so the selected share is not RAGTruth's."""
    out = {}
    for split in sorted({r.split for r in rows}):
        for name, group in (("available", rows), ("selected", chosen)):
            g = [r for r in group if r.split == split]
            h = sum(bool(r.spans) for r in g)
            out.setdefault(split, {})[name] = {
                "responses": len(g),
                "hallucinated": h,
                "share": round(h / len(g), 4) if g else None,
            }
    return out


def make_translator(cfg: dict, seed: int) -> SubprocessTranslator:
    t = cfg["translator"]
    return SubprocessTranslator(
        t["model_id"],
        t["revision"],
        python=REPO_ROOT / t["python"],
        device=None if t.get("device") in (None, "auto") else t["device"],
        batch_size=t.get("batch_size", 16),
        num_beams=t.get("num_beams", 5),
        max_length=t.get("max_length", 256),
        seed=seed,
        cache_version=CACHE_VERSION,
    )


def translate_all(
    translator, texts: list[str], lang: str
) -> tuple[dict[str, str], set[str], float]:
    """Every text translated (cached ones are not re-translated), in chunks; the texts whose
    translation stopped at the length limit; and seconds."""
    unique = sorted(set(texts))
    out: dict[str, str] = {}
    capped: set[str] = set()
    t0 = time.perf_counter()
    for i in range(0, len(unique), CHUNK):
        chunk = unique[i : i + CHUNK]
        out.update(zip(chunk, translator.translate(chunk, "en", lang), strict=True))
        flags = translator.capped(chunk, "en", lang)
        capped.update(x for x, cut in zip(chunk, flags, strict=True) if cut)
        print(f"  {lang}: {min(i + CHUNK, len(unique))}/{len(unique)} texts", flush=True)
    return out, capped, time.perf_counter() - t0


def choose_style(pooled: dict[str, float], order: list[str]) -> str:
    """D-047: the highest pooled survival; a tie goes to the style listed first."""
    return max(order, key=lambda s: (pooled[s], -order.index(s)))


def cmd_download(args, cfg) -> int:
    pinned = load_pinned_dataset(RAGTRUTH_CONFIG)
    for name, f in pinned.files.items():
        path, downloaded = fetch(
            pinned.url(name), pinned.local_path(name), sha256=f.sha256, size=f.size
        )
        print(f"{name}: {'downloaded' if downloaded else 'present'} {path}")
    return 0


def cmd_pilot(args, cfg) -> int:
    langs = args.langs
    order = list(cfg["markers"])
    with start_run(
        run_config(args, cfg), name="t61-pilot", require_clean=args.require_clean
    ) as run:
        t = cfg["translator"]
        run.add_model("translator", t["model_id"], revision=t["revision"])
        sample = pilot_responses(responses(cfg), cfg)
        marked = {s: [mark_sentences(r, m) for r in sample] for s, m in cfg["markers"].items()}
        texts = [x.text for per_style in marked.values() for sents in per_style for x in sents]
        translator = make_translator(cfg, args.seed)
        per_language = {}
        for lang in langs:
            done, capped, seconds = translate_all(translator, texts, lang)
            row = {"texts": len(set(texts)), "seconds": round(seconds, 1), "styles": {}}
            for style, markers in cfg["markers"].items():
                reasons = Counter()
                for sents in marked[style]:
                    if any(x.text in capped for x in sents):
                        reasons[CAPPED] += 1
                        continue
                    result = assemble(sents, [done[x.text] for x in sents], markers)
                    reasons["kept" if isinstance(result, Assembled) else result] += 1
                row["styles"][style] = {
                    "n": len(sample),
                    "kept": reasons["kept"],
                    "survival": reasons["kept"] / len(sample),
                    "dropped": {k: v for k, v in reasons.items() if k != "kept"},
                }
            per_language[lang] = row
            print(lang, {s: round(v["survival"], 3) for s, v in row["styles"].items()}, flush=True)
        complete = set(langs) == set(load_languages())
        pooled = {
            s: sum(per_language[x]["styles"][s]["kept"] for x in langs) / (len(sample) * len(langs))
            for s in order
        }
        summary = {
            "label": "translated RAGTruth marker pilot (T61, D-047): share of responses whose "
            "span markers all survive IndicTrans2",
            "run_id": run.id,
            "git_commit": run.meta["git"]["commit"],
            "dirty": run.meta["git"]["dirty"],
            "translator": {"model_id": t["model_id"], "revision": t["revision"]},
            "responses": len(sample),
            "response_ids": [r.response_id for r in sample],
            "per_language": per_language,
            "pooled_survival": pooled,
            # D-047 pools all nine languages: a partial pilot measures but does not choose
            "chosen_style": choose_style(pooled, order) if complete else None,
        }
        _write(run, "marker_pilot.json", PILOT_SUMMARY, summary)
        print("pooled survival", {s: round(v, 3) for s, v in pooled.items()})
        print("chosen style (D-047 rule):", summary["chosen_style"])
    return 0


def cmd_run(args, cfg) -> int:
    style = cfg.get("style")
    if style is None:
        print("style is not set: run the pilot and set it in the config first (D-047)")
        return 2
    markers = cfg["markers"][style]
    with start_run(
        run_config(args, cfg), name="t61-translate", require_clean=args.require_clean
    ) as run:
        t = cfg["translator"]
        run.add_model("translator", t["model_id"], revision=t["revision"])
        rows = [r for r in responses(cfg) if r.split in cfg["splits"]]
        clashing = sum(uses_markers(r.response, markers) for r in rows)
        rows = [r for r in rows if not uses_markers(r.response, markers)]
        chosen = []
        for split in sorted(cfg["splits"]):
            chosen += select(
                [r for r in rows if r.split == split], cfg.get("max_responses"), args.seed
            )
        sources = {r.source_id: r for r in chosen}
        questions = {s: plain_sentences(r.question) for s, r in sources.items()}
        passages = {s: [plain_sentences(p) for p in r.passages] for s, r in sources.items()}
        marked = {r.response_id: mark_sentences(r, markers) for r in chosen}
        texts = [x for q in questions.values() for x in q]
        texts += [x for ps in passages.values() for p in ps for x in p]
        texts += [x.text for sents in marked.values() for x in sents]
        translator = make_translator(cfg, args.seed)
        summary = json.loads(RUN_SUMMARY.read_text("utf-8")) if RUN_SUMMARY.exists() else {}
        summary["label"] = (
            "translated RAGTruth (T61, D-047): RAGTruth QA responses translated with "
            "IndicTrans2, spans carried by markers; responses with broken markers are dropped. "
            "With a cap, hallucinated responses are over-sampled: see each language's "
            "prevalence, not RAGTruth's"
        )
        # Settings live in each language's entry: languages may come from different runs.
        for key in ("style", "max_responses", "translator"):
            summary.pop(key, None)
        per_language = summary.setdefault("per_language", {})
        for lang in args.langs:
            done, capped, seconds = translate_all(translator, texts, lang)
            records, counts, kept_ids = [], Counter(), set()
            for r in chosen:
                sents = marked[r.response_id]
                own = [x.text for x in sents] + questions[r.source_id]
                own += [x for p in passages[r.source_id] for x in p]
                if any(x in capped for x in own):
                    counts[f"dropped: {CAPPED}"] += 1
                    continue
                result = assemble(sents, [done[x.text] for x in sents], markers)
                if not isinstance(result, Assembled):
                    counts[f"dropped: {result}"] += 1
                    continue
                split = Split(cfg["splits"][r.split])
                rec = to_record(
                    r,
                    lang,
                    split,
                    join_translations(questions[r.source_id], done),
                    [join_translations(p, done) for p in passages[r.source_id]],
                    result,
                )
                records.append(rec)
                kept_ids.add(r.response_id)
                counts[f"kept ({split.value}, {rec.labels.response.value})"] += 1
                counts["spans kept"] += len(rec.labels.spans)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            write_jsonl(records, OUT_DIR / f"{lang}.jsonl")
            per_language[lang] = {
                "run_id": run.id,
                "git_commit": run.meta["git"]["commit"],
                "dirty": run.meta["git"]["dirty"],
                "style": style,
                "max_responses": cfg.get("max_responses"),
                "translator": {"model_id": t["model_id"], "revision": t["revision"]},
                "prevalence": prevalence(rows, chosen),
                "selected": len(chosen),
                "skipped: response contains the markers": clashing,
                "spans selected": sum(len(r.spans) for r in chosen),
                "by_spans": by_spans(chosen, kept_ids),
                "texts": len(set(texts)),
                "seconds": round(seconds, 1),
                **dict(counts),
            }
            print(lang, per_language[lang], flush=True)
            # after each language, so a failure later leaves this language's file described
            _write(run, "translation.json", RUN_SUMMARY, summary)
    return 0


def _write(run, name: str, summary_path: Path, summary: dict) -> None:
    text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    run.path(name).write_text(text, "utf-8")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(text, "utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="fetch RAGTruth at its pinned commit (SHA-256 verified)")
    for name in ("pilot", "run"):
        q = sub.add_parser(name)
        q.add_argument("--langs", nargs="+", default=list(load_languages()))
        q.add_argument("--seed", type=int, default=13)
        q.add_argument("--require-clean", action="store_true", help="refuse a dirty git tree")
    args = p.parse_args(argv)
    if getattr(args, "langs", None):
        unknown = sorted(set(args.langs) - set(load_languages()))
        if unknown:
            p.error(f"not in configs/languages.yaml: {', '.join(unknown)}")
        if len(set(args.langs)) != len(args.langs):
            p.error("a language is given twice: it would count twice in the pooled survival")
    cfg = load_config()
    return {"download": cmd_download, "pilot": cmd_pilot, "run": cmd_run}[args.command](args, cfg)


if __name__ == "__main__":
    sys.exit(main())
