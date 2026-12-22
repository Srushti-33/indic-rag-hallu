"""Does a SUPPORTED claim point at the passage that states it? (PLAN objective: every claim
points back at the passage that supports it, CLAUDE.md §1.)

On a pilot set (:mod:`data.synth.pilot`) a faithful answer is a sentence copied verbatim from
the gold passage, so the right passage is known. ``best_passage_id`` is the passage with the
highest NLI entailment (:func:`detection.aggregate.decide`); this module counts how often that
is a passage that does not contain the claim word for word. Such a passage could still
state the same fact in other words; that is not measured. It only reads stored scores.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from indichallu.data.schema import Record, Verdict


def _squash(text: str) -> str:
    return " ".join(text.split())


def attribution(records: Sequence[Record], threshold_of: Callable[[Record], float]) -> dict:
    """Counts over the SUPPORTED claims of faithful records.

    ``at_gold``: the best passage is the gold one. ``elsewhere_verbatim``: another passage that
    also holds the claim word for word. ``elsewhere_without_claim``: another passage that does
    not. For those: ``without_claim_longer_than_gold`` and ``without_claim_gold_below``, where
    the gold passage's own entailment is under the record's entail threshold
    (``threshold_of``), so the claim is SUPPORTED only because of the other passage.
    """
    out = {
        "faithful_records": 0,
        "claims": 0,
        "supported": 0,
        "at_gold": 0,
        "elsewhere_verbatim": 0,
        "elsewhere_without_claim": 0,
        "without_claim_longer_than_gold": 0,
        "without_claim_gold_below": 0,
    }
    for r in records:
        if r.labels.response != "faithful":
            continue
        gold = [p for p in r.retrieved if p.is_gold]
        if len(gold) != 1:
            raise ValueError(f"{r.id}: need exactly one gold passage, found {len(gold)}")
        out["faithful_records"] += 1
        text = {p.passage_id: _squash(p.text) for p in r.retrieved}
        for c in r.claims:
            out["claims"] += 1
            if c.verdict is not Verdict.SUPPORTED:
                continue
            out["supported"] += 1
            if c.best_passage_id == gold[0].passage_id:
                out["at_gold"] += 1
            elif _squash(c.text) in text[c.best_passage_id]:
                out["elsewhere_verbatim"] += 1
            else:
                out["elsewhere_without_claim"] += 1
                best = text[c.best_passage_id]
                out["without_claim_longer_than_gold"] += len(best) > len(text[gold[0].passage_id])
                entail = {s.passage_id: s.entail for s in c.passage_scores}[gold[0].passage_id]
                out["without_claim_gold_below"] += entail < threshold_of(r)
    return out
