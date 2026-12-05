"""Pick the demo's checked examples from an M1 val run (``demo/examples.json``).

    python scripts/make_demo_examples.py --run results/runs/<run_id>

The examples are real detector outputs, not written by hand. From the run's
``<system>.val.in_sample.jsonl`` (decided with the in-sample val thresholds, the ones the live
demo uses) it takes, in record-id order, the first record of each kind:

1. a changed **date** that NLI alone would accept (entailment at or above the threshold) and
   the typed date check catches on the injected span;
2. the same for a changed **number** and the numeric check;
3. a **faithful** answer whose claims are all SUPPORTED;
4. a hallucinated answer the detector **misses** (every claim SUPPORTED), so the demo shows a
   limit as well as a success.

A kind with no record in the run is skipped. The run id, git commit, system and thresholds go
into ``source`` so the demo can say where the examples came from.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from indichallu.data.schema import Record, ResponseLabel, Verdict, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "examples.json"
# the evidence a typed check compares against, per ``typed.scope`` (D-030, D-033)
SCOPE_TEXT = {
    "window": "the claim's best-matching evidence window",
    "passage": "the claim's best-matching passage",
    "all": "any retrieved passage",
}


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def caught_by(
    verifier: str, entail_threshold: float, scope: str = "all"
) -> Callable[[Record], dict | None]:
    """A record whose injected span a ``verifier`` mismatch covers, in a claim that NLI alone
    would have called SUPPORTED. ``scope`` is the run's ``typed.scope``, named in the note."""

    def match(r: Record) -> dict | None:
        if r.labels is None or r.labels.response is not ResponseLabel.HALLUCINATED:
            return None
        for c in r.claims:
            if c.scores is None or c.scores.entail < entail_threshold:
                continue
            for s in c.typed_spans:
                gold = [g for g in r.labels.spans if _overlaps(s.start, s.end, g.start, g.end)]
                if s.verifier == verifier and gold:
                    value = r.answer[s.start : s.end]
                    kind = "date" if verifier == "temporal" else "number"
                    return {
                        "label": f"Changed {kind} caught by the typed check",
                        "note": (
                            f"Injected error (the injector labels it {gold[0].type.value}). "
                            "NLI alone entails the claim "
                            f"(entailment {c.scores.entail:.2f}, at or above the "
                            f"{entail_threshold:.2f} threshold), but the {kind} check finds "
                            f"no {kind} in {SCOPE_TEXT[scope]} that agrees with “{value}”, so "
                            f"the claim is {c.verdict.value} and the span is that value."
                        ),
                    }
        return None

    return match


def faithful_supported(r: Record) -> dict | None:
    if r.labels is None or r.labels.response is not ResponseLabel.FAITHFUL or not r.claims:
        return None
    if all(c.verdict is Verdict.SUPPORTED for c in r.claims):
        return {
            "label": "Faithful answer: every claim supported",
            "note": (
                f"The answer is a sentence of the gold passage. All {len(r.claims)} claims are "
                "SUPPORTED, each linked to its evidence passage."
            ),
        }
    return None


def missed(r: Record) -> dict | None:
    if r.labels is None or r.labels.response is not ResponseLabel.HALLUCINATED or not r.claims:
        return None
    if all(c.verdict is Verdict.SUPPORTED for c in r.claims):
        g = r.labels.spans[0]
        return {
            "label": "A miss (limitation)",
            "note": (
                f"Injected error “{r.answer[g.start : g.end]}” (labelled {g.type.value}), "
                "but every claim "
                "comes out SUPPORTED: the changed value also occurs in the evidence, is not a "
                "number or date the typed checks read, or lies outside the claims. Shown to "
                "keep the demo honest."
            ),
        }
    return None


def pick(records: Sequence[Record], entail_threshold: float, scope: str = "all") -> list[dict]:
    kinds = [
        caught_by("temporal", entail_threshold, scope),
        caught_by("numeric", entail_threshold, scope),
        faithful_supported,
        missed,
    ]
    out = []
    ordered = sorted(records, key=lambda r: r.id)
    for kind in kinds:
        for r in ordered:
            if (found := kind(r)) is not None:
                out.append({**found, "record": json.loads(r.model_dump_json())})
                break
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, required=True, help="results/runs/<run_id>")
    p.add_argument("--system", default="ours_c2")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    summary = json.loads((args.run / "summary.json").read_text("utf-8"))
    th = summary["detection_val"][args.system]["in_sample"]["thresholds"]
    records = list(read_jsonl(args.run / f"{args.system}.val.in_sample.jsonl"))
    # runs before D-033 have no recorded scope: they used the then-default window
    scope = summary.get("typed", {}).get("scope", "window")
    examples = pick(records, th["entail"], scope)
    doc = {
        "source": {
            "run_id": summary["run_id"],
            "git_commit": summary["git_commit"],
            "system": args.system,
            "thresholds": th,
            "typed_scope": scope,
            "label": summary["label"],
            "rule": "first record by id of each kind (scripts/make_demo_examples.py)",
        },
        "examples": examples,
    }
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(f"wrote {args.out}: {[e['label'] for e in examples]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
