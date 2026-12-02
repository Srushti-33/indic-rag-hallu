"""Typed-check scope ablation on val from a stored M1 run (D-033).

    python scripts/ablate_typed_scope.py --run results/runs/<m1-val run> --require-clean

The M1 detector checks a claim's numbers and dates against its best-matching window
(``typed.scope: window``, D-030). T50 showed that every false alarm of ours + C2 is a typed
mismatch against that window. This script re-runs only the typed verifiers, with the
evidence widened to the most entailing passage (``passage``) or to every retrieved passage
(``all``), on the run's stored claims and NLI scores, so no NLI model is loaded:

* ``window``: the stored typed results, exactly as the detector produced them;
* ``passage`` / ``all``: :func:`indichallu.detection.typed.fuse.check_claim` against the
  wider evidence, the same choice of passage as ``Detector._typed_evidence``.

Each scope is evaluated like T50 (in-sample and 5-fold grouped CV, D-032) and the choice
follows the rule fixed in D-033 before any of these numbers existed. Writes
``results/runs/<run_id>/typed_scope.json`` and ``results/m1/typed_scope_<lang>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_val_eval import evaluate  # noqa: E402

from indichallu.data.schema import Record, read_jsonl  # noqa: E402
from indichallu.detection.aggregate import Thresholds, decide  # noqa: E402
from indichallu.detection.typed.fuse import MODEL_FREE, check_claim  # noqa: E402
from indichallu.runs import start_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCOPES = ("window", "passage", "all")


def rescope(record: Record, scope: str, th: Thresholds, verifiers=MODEL_FREE) -> Record:
    """``record`` with every claim's typed checks redone against ``scope`` evidence and the
    verdicts re-decided at ``th`` (tuning re-decides them again). ``window`` keeps the
    stored results, which the detector computed against the best-matching window."""
    if scope == "window":
        return record
    out = []
    for c in record.claims:
        if scope == "all":
            evidence = [p.text for p in record.retrieved]
        else:  # the most entailing passage, first on ties, as Detector._typed_evidence
            best = max(range(len(c.passage_scores)), key=lambda i: c.passage_scores[i].entail)
            pid = c.passage_scores[best].passage_id
            evidence = [next(p.text for p in record.retrieved if p.passage_id == pid)]
        typed = check_claim(c.text, c.start, evidence, record.lang, verifiers)
        out.append(
            decide(
                c.text, c.start, c.end, c.passage_scores, th, typed.checks, typed.spans
            ).model_dump()
        )
    return Record.model_validate({**record.model_dump(), "claims": out})


def faithful_flags(records: Sequence[Record]) -> int:
    return sum(
        r.labels is not None
        and r.labels.response.value == "faithful"
        and any(c.typed_spans for c in r.claims)
        for r in records
    )


def choose(results: dict[str, dict]) -> str:
    """D-033: the scope with the best cross-validated pooled response F1; ties go to the
    narrower scope (window, then passage, then all)."""

    def key(scope: str) -> tuple[float, int]:
        f1 = results[scope]["cross_validated"]["response"]["pooled"]["f1"] or 0.0
        return (f1, -SCOPES.index(scope))

    return max(SCOPES, key=key)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True, help="results/runs/<m1-val run>")
    p.add_argument("--system", default="ours_c2")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--require-clean", action="store_true")
    args = p.parse_args(argv)
    source = json.loads((args.run / "summary.json").read_text("utf-8"))
    lang = source["dataset"]["lang"]
    objective = source["protocol"]["threshold_objective"]
    th = Thresholds(**source["detection_val"][args.system]["in_sample"]["thresholds"])
    stored = list(read_jsonl(args.run / f"{args.system}.val.in_sample.jsonl"))
    # no randomness here (folds are hashed, D-032); the source run's seed is recorded for provenance
    config = {
        "seed": yaml.safe_load((args.run / "config.yaml").read_text("utf-8"))["seed"],
        "source_run": source["run_id"],
        "system": args.system,
        "folds": args.folds,
    }

    with start_run(config, name="typed-scope", require_clean=args.require_clean) as run:
        results = {}
        for scope in SCOPES:
            records = [rescope(r, scope, th) for r in stored]
            res = evaluate(records, objective, args.folds)
            decided = res.pop("_decided")
            res["faithful_with_typed_mismatch"] = faithful_flags(decided["cross_validated"])
            results[scope] = res
            cv = res["cross_validated"]
            print(
                scope,
                "CV F1",
                cv["response"]["pooled"]["f1"],
                "P",
                cv["response"]["pooled"]["precision"],
                "R",
                cv["response"]["pooled"]["recall"],
                "AUROC",
                cv["response"]["pooled"]["auroc"],
                "span F1",
                cv["spans"]["pooled"]["span_f1"],
                "faithful flagged by typed",
                res["faithful_with_typed_mismatch"],
                flush=True,
            )
        summary = {
            "label": "val — synthetic Hindi data (injected errors); typed-check scope (D-033)",
            "run_id": run.id,
            "git_commit": run.meta["git"]["commit"],
            "dirty": run.meta["git"]["dirty"],
            "source_run": source["run_id"],
            "source_commit": source["git_commit"],
            "system": args.system,
            "records": len(stored),
            "chosen": choose(results),
            "scopes": results,
        }
        text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        run.path("typed_scope.json").write_text(text, "utf-8")
        out = ROOT / "results" / "m1" / f"typed_scope_{lang}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, "utf-8")
        print("chosen scope (D-033):", summary["chosen"], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
