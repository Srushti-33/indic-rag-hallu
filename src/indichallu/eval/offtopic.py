"""Off-topic evidence: the evaluation of the evidence-overlap guard (PLAN T65, D-038).

Every pilot answer is paired with the retrieved passages of **another** pilot question
whose passages it shares none of. No such passage was retrieved for the answer's question,
so none of its claims should be SUPPORTED: the right outcome for every off-topic record is
"flagged" (at least one claim not SUPPORTED). This is the demo's Facebook-CEO failure,
reproduced at scale on val.

* :func:`offtopic_records` builds the set (seeded, deterministic);
* :func:`flagged` counts the flagged records of a decided set;
* :func:`choose_overlap` is D-038's rule for the guard's threshold, fixed before any guard
  number existed: the grid value with the best balanced accuracy at separating off-topic
  records (should be guarded) from faithful pilot answers with their own evidence (should
  not be), ties to the lowest value. It reads only the stored overlap scores, never NLI.
  Under cross-validation it is applied inside each training fold, to off-topic pairs built
  among that fold's records only (:func:`overlap_only`, ``run_val_eval.py``).
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from indichallu.data.schema import Record, ResponseLabel, Verdict
from indichallu.detection.overlap import IdfTable, evidence_overlap

GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))  # 0.05 .. 0.95


def _passages(record: Record) -> tuple[str, ...]:
    return tuple(p.passage_id for p in record.retrieved)


def offtopic_records(records: Sequence[Record], seed: int) -> tuple[list[Record], dict]:
    """Each record with the retrieved passages of another question, sharing none of its own.

    Records with the same retrieved passages (a question's faithful and injected answers)
    form one group and get the same other group's passages. Groups are visited in a seeded
    order; each takes the next group after it in that order whose passages are disjoint
    from its own. Off-topic records keep their answer, lose their labels and claims, and get
    the id ``<id>-off``; no passage in them is gold.
    """
    groups: dict[tuple[str, ...], list[Record]] = {}
    for r in records:
        groups.setdefault(_passages(r), []).append(r)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    out: list[Record] = []
    unpaired = 0
    for i, key in enumerate(order):
        other = next(
            (
                order[(i + j) % len(order)]
                for j in range(1, len(order))
                if not set(order[(i + j) % len(order)]) & set(key)
            ),
            None,
        )
        if other is None:
            unpaired += len(groups[key])
            continue
        donor = groups[other][0].retrieved
        retrieved = [p.model_copy(update={"is_gold": False}) for p in donor]
        for r in groups[key]:
            data = r.model_dump()
            data.update(
                id=f"{r.id}-off",
                retrieved=[p.model_dump() for p in retrieved],
                claims=[],
                labels=None,
                refusal=None,
                response_score=None,
            )
            out.append(Record.model_validate(data))
    order_of = {r.id: i for i, r in enumerate(records)}
    out.sort(key=lambda r: order_of[r.id.removesuffix("-off")])
    return out, {"records": len(out), "groups": len(order), "unpaired_records": unpaired}


def is_flagged(record: Record) -> bool:
    """Some claim is not SUPPORTED (a refusal, with no claims, is not flagged)."""
    return any(c.verdict is not Verdict.SUPPORTED for c in record.claims)


def flagged(records: Sequence[Record]) -> dict:
    n = len(records)
    k = sum(is_flagged(r) for r in records)
    return {"n": n, "flagged": k, "share": k / n if n else None}


def overlap_only(records: Sequence[Record], idf: IdfTable, seed: int) -> list[Record]:
    """Off-topic records paired **within** ``records`` (:func:`offtopic_records`), each with
    its source record's claims re-scored for evidence overlap against its new passages.

    For choosing the guard threshold inside a CV training fold: pairing only among the
    fold's records keeps held-out passages out of it (CodeRabbit on #58). The rule reads
    overlap alone, so no NLI is run; the claims carry no verdict information (UNSUPPORTED,
    no scores) beyond their overlap.
    """
    source = {r.id: r for r in records}
    off, _ = offtopic_records(records, seed)
    out = []
    for o in off:
        evidence = [p.text for p in o.retrieved]
        claims = [
            {
                "text": c.text,
                "start": c.start,
                "end": c.end,
                "verdict": Verdict.UNSUPPORTED,
                "evidence_overlap": evidence_overlap(c.text, evidence, idf).score,
            }
            for c in source[o.id.removesuffix("-off")].claims
        ]
        out.append(Record.model_validate({**o.model_dump(), "claims": claims}))
    return out


def _guarded(record: Record, tau: float) -> bool:
    return any(c.evidence_overlap is not None and c.evidence_overlap < tau for c in record.claims)


def choose_overlap(
    offtopic: Sequence[Record], pilot: Sequence[Record], grid: Sequence[float] = GRID
) -> tuple[float, list[dict]]:
    """D-038: the guard threshold with the best balanced accuracy between off-topic records
    (positives) and the pilot's faithful answers with their own evidence (negatives); ties
    go to the lowest threshold, the least aggressive guard."""
    neg = [r for r in pilot if r.labels is not None and r.labels.response is ResponseLabel.FAITHFUL]
    if not offtopic or not neg:
        raise ValueError("choose_overlap needs off-topic records and faithful pilot answers")
    for r in [*offtopic, *neg]:
        if any(c.evidence_overlap is None for c in r.claims):
            raise ValueError(f"{r.id}: claims need evidence_overlap (detector with overlap_idf)")
    table = []
    for tau in grid:
        tpr = sum(_guarded(r, tau) for r in offtopic) / len(offtopic)
        tnr = sum(not _guarded(r, tau) for r in neg) / len(neg)
        table.append({"overlap": tau, "tpr": tpr, "tnr": tnr, "balanced_accuracy": (tpr + tnr) / 2})
    best = max(table, key=lambda row: (row["balanced_accuracy"], -row["overlap"]))
    return best["overlap"], table
