"""The evidence-overlap guard on natural T56 answers, val only (PLAN T65, D-061).

D-038 left the guard off until its cost on natural, paraphrased answers was measured. This
script measures it from the T56 **val** runs. It needs no GPU and runs no NLI model: the
guard reads only the claim text and the retrieved passages.

For every completed ``t56-<generator>-<lang>-val`` run it

* splits each answer into claims as the detector does (``decompose``, refusal sentences
  dropped; an answer made only of refusals is a refusal and is not scored);
* scores each claim's evidence overlap against the answer's own retrieved passages, with the
  IDF of the language's TRAIN passages (so no val text shapes it);
* does the same for the **off-topic** copy of every answer (the retrieved passages of
  another question that shares none of them, :func:`offtopic_records`): the guard should
  flag all of those;
* reports, for each threshold on D-038's grid, the share of answers with some claim below it,
  for natural answers (all, and by whether the gold answer text is in the shown passages) and
  for off-topic answers, per language and generator and pooled.

Natural answers have no labels yet (the gold set is T68-T70), so "faithful" is approximated
by ``answer_in_evidence``: the gold answer text occurs in a passage the generator was shown.
That is a stated proxy, not a label: the generator may still have added something. D-038's
rule (best balanced accuracy, ties to the lowest value) is run with that proxy as the
negatives. The numbers, the proxy and the limits go into D-061 before the guard is switched
on anywhere.

    python scripts/measure_guard_natural.py --runs results/runs --out results/m1/guard_natural.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

from indichallu.data.download import load_pinned_dataset, verified_local_path  # noqa: E402
from indichallu.data.loaders.indicqa import load_indicqa  # noqa: E402
from indichallu.data.schema import Record, Split, read_jsonl  # noqa: E402
from indichallu.data.split import split_dataset  # noqa: E402
from indichallu.detection.decompose import decompose  # noqa: E402
from indichallu.detection.overlap import IdfTable, evidence_overlap  # noqa: E402
from indichallu.detection.refusal import inside, refusal_sentences  # noqa: E402
from indichallu.eval.offtopic import GRID, offtopic_records  # noqa: E402

SEED = 13  # the T56 seed; fixes the off-topic pairing
NAME = re.compile(r"^t56-(?P<generator>.+)-(?P<lang>[a-z]{2})-val$")


def claim_overlaps(record: Record, idf: IdfTable) -> list[tuple[str, float]] | None:
    """(claim text, overlap with the retrieved passages) for each claim of the answer, or None
    for an answer made only of refusal sentences (not scored, as in the detector)."""
    segs = decompose(record.answer, record.lang)
    refusals = refusal_sentences(record.answer, record.lang)
    segs = [s for s in segs if not inside(s, refusals)]
    if refusals and not segs:
        return None
    evidence = [p.text for p in record.retrieved]
    return [(s.text, evidence_overlap(s.text, evidence, idf).score) for s in segs]


def flagged_share(min_overlaps: list[float], tau: float) -> float | None:
    if not min_overlaps:
        return None
    return sum(m < tau for m in min_overlaps) / len(min_overlaps)


def exact_balanced_accuracy(off: list[float], proxy_ok: list[float], tau: float) -> Fraction | None:
    """Balanced accuracy as an exact fraction, so equal scores compare equal and D-038's tie
    rule (the lowest threshold) cannot be decided by floating-point noise."""
    if not off or not proxy_ok:
        return None
    tpr = Fraction(sum(m < tau for m in off), len(off))
    tnr = Fraction(sum(m >= tau for m in proxy_ok), len(proxy_ok))
    return (tpr + tnr) / 2


def table(natural: list[float], proxy_ok: list[float], off: list[float]) -> list[dict]:
    """D-038's grid: ``tpr`` = off-topic answers flagged, ``tnr`` = proxy-faithful answers
    not flagged (the proxy: the gold answer is in the shown passages)."""
    rows = []
    for tau in GRID:
        tpr = flagged_share(off, tau)
        proxy_flagged = flagged_share(proxy_ok, tau)
        exact = exact_balanced_accuracy(off, proxy_ok, tau)
        rows.append(
            {
                "overlap": tau,
                "offtopic_flagged": tpr,
                "natural_flagged": flagged_share(natural, tau),
                "proxy_faithful_flagged": proxy_flagged,
                "balanced_accuracy": None if exact is None else float(exact),
                "balanced_accuracy_exact": None if exact is None else str(exact),
            }
        )
    return rows


def by_category(acc: dict[str, list[float]]) -> dict:
    """Natural answers split by ``answer_in_evidence`` (true: the gold answer text is in a shown
    passage; false: it is not; unknown: the question has no answer, or it was not checked):
    how many, and the share flagged at each threshold."""
    return {
        name: {
            "answers": len(acc["aie_" + name]),
            "flagged": {str(t): flagged_share(acc["aie_" + name], t) for t in GRID},
        }
        for name in ("true", "false", "unknown")
    }


def choose(rows: list[dict]) -> float | None:
    scored = [r for r in rows if r["balanced_accuracy"] is not None]
    if not scored:
        return None
    best = max(scored, key=lambda r: (Fraction(r["balanced_accuracy_exact"]), -r["overlap"]))
    return best["overlap"]


def load_run(run_dir: Path) -> tuple[str, str, list[Record], dict[str, dict]]:
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    m = NAME.match(meta["name"])
    if m is None or meta["status"] != "completed":
        raise ValueError("not a completed T56 val run")
    conditions = {
        c["id"]: c
        for c in (
            json.loads(line)
            for line in (run_dir / "conditions.jsonl").open(encoding="utf-8")
            if line.strip()
        )
    }
    records = list(read_jsonl(run_dir / "records.jsonl"))
    if any(r.split is not Split.VAL for r in records):
        raise ValueError(f"{run_dir.name}: not all records are val; test answers stay private")
    return m["lang"], m["generator"], records, conditions


def measure(runs: list[Path], examples_out: Path | None) -> dict:
    by_lang: dict[str, list] = defaultdict(list)
    for run_dir in sorted(runs):
        try:
            lang, generator, records, conditions = load_run(run_dir)
        except ValueError as err:
            print("skip:", run_dir.name, "-", err, file=sys.stderr)
            continue
        for other, g, _, _ in by_lang[lang]:
            if g == generator:
                raise ValueError(
                    f"two completed val runs for {generator} in {lang}: {other.name} and "
                    f"{run_dir.name}; keep one, so the summary and the pooled totals agree"
                )
        by_lang[lang].append((run_dir, generator, records, conditions))

    dataset = load_pinned_dataset()
    out: dict = {"seed": SEED, "grid": list(GRID), "languages": {}}
    keys = ("natural", "proxy", "off", "aie_true", "aie_false", "aie_unknown")
    pooled = {k: [] for k in keys}
    examples: list[dict] = []
    for lang in sorted(by_lang):
        ds = load_indicqa(verified_local_path(dataset, lang), lang)
        split = split_dataset(ds)
        train = [x.text for x in ds.passages if split.of_passage(x.passage_id) is Split.TRAIN]
        idf = IdfTable.from_texts(train)
        lang_acc = {k: [] for k in keys}
        generators = {}
        for run_dir, generator, records, conditions in by_lang[lang]:
            off_records, off_stats = offtopic_records(records, SEED)
            off_of = {r.id.removesuffix("-off"): r for r in off_records}
            natural, proxy, off, claims, refusals, overlaps_all = [], [], [], 0, 0, []
            by_aie = {"true": [], "false": [], "unknown": []}
            for rec in records:
                scored = claim_overlaps(rec, idf)
                if scored is None:
                    refusals += 1
                    continue
                if not scored:  # an answer with no claim cannot be guarded
                    continue
                ov = [o for _, o in scored]
                claims += len(ov)
                overlaps_all.extend(ov)
                lowest = min(ov)
                natural.append(lowest)
                aie = conditions[rec.id].get("answer_in_evidence")
                by_aie["unknown" if aie is None else str(aie).lower()].append(lowest)
                if aie is True:
                    proxy.append(lowest)
                if rec.id in off_of:
                    off_scored = claim_overlaps(off_of[rec.id], idf)
                    if off_scored:
                        off.append(min(o for _, o in off_scored))
                if examples_out is not None and lowest < 0.5:
                    weak = [(round(o, 2), text) for text, o in scored if o < 0.5]
                    examples.append(
                        {
                            "run": run_dir.name,
                            "id": rec.id,
                            "answer_in_evidence": aie,
                            "lowest": round(lowest, 3),
                            "claims": weak,
                            "answer": rec.answer,
                        }
                    )
            rows = table(natural, proxy, off)
            generators[generator] = {
                "run": run_dir.name,
                "answers": len(records),
                "refusals": refusals,
                "scored_answers": len(natural),
                "claims": claims,
                "claim_overlap_median": statistics.median(overlaps_all) if overlaps_all else None,
                "answer_in_evidence": {k: len(v) for k, v in by_aie.items()},
                "offtopic": dict(off_stats),
                "table": rows,
            }
            for key, vals in (("natural", natural), ("proxy", proxy), ("off", off)):
                lang_acc[key].extend(vals)
                pooled[key].extend(vals)
            for key, vals in by_aie.items():
                lang_acc["aie_" + key].extend(vals)
                pooled["aie_" + key].extend(vals)
        rows = table(lang_acc["natural"], lang_acc["proxy"], lang_acc["off"])
        out["languages"][lang] = {
            "idf_train_passages": idf.n_docs,
            "generators": generators,
            "pooled": {
                "scored_answers": len(lang_acc["natural"]),
                "proxy_faithful_answers": len(lang_acc["proxy"]),
                "offtopic_answers": len(lang_acc["off"]),
                "table": rows,
                "chosen_overlap": choose(rows),
                "flagged_by_answer_in_evidence": by_category(lang_acc),
            },
        }
        print(lang, "chosen", out["languages"][lang]["pooled"]["chosen_overlap"], flush=True)
    rows = table(pooled["natural"], pooled["proxy"], pooled["off"])
    out["pooled"] = {
        "scored_answers": len(pooled["natural"]),
        "proxy_faithful_answers": len(pooled["proxy"]),
        "offtopic_answers": len(pooled["off"]),
        "table": rows,
        "chosen_overlap": choose(rows),
        "flagged_by_answer_in_evidence": by_category(pooled),
    }
    if examples_out is not None:
        examples_out.parent.mkdir(parents=True, exist_ok=True)
        examples_out.write_text(
            "\n".join(json.dumps(e, ensure_ascii=False) for e in examples) + "\n", encoding="utf-8"
        )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", type=Path, default=REPO_ROOT / "results" / "runs")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "m1" / "guard_natural.json")
    p.add_argument("--examples", type=Path, help="write the guarded answers here (not committed)")
    args = p.parse_args(argv)
    run_dirs = [d for d in args.runs.iterdir() if (d / "meta.json").exists() and "-val-" in d.name]
    result = measure(run_dirs, args.examples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
