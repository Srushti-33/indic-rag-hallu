"""T65 / D-038: the off-topic evidence set and the guard threshold rule."""

import pytest

from indichallu.data.schema import Record, Verdict
from indichallu.eval.offtopic import choose_overlap, flagged, offtopic_records


def rec(rid, passages, response="faithful", claims=()):
    labels = (
        {"response": "faithful", "spans": []}
        if response == "faithful"
        else {"response": "hallucinated", "spans": [{"start": 0, "end": 1, "type": "NUMERICAL"}]}
    )
    return Record.model_validate(
        {
            "id": rid,
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": "कौन?",
            "retrieved": [
                {
                    "passage_id": p,
                    "text": f"पाठ {p}",
                    "score": 0.5,
                    "rank": i + 1,
                    "is_gold": i == 0,
                }
                for i, p in enumerate(passages)
            ],
            "answer": "कलाम",
            "labels": labels,
            "claims": [
                {
                    "text": "कलाम",
                    "start": 0,
                    "end": 4,
                    "verdict": v,
                    "best_passage_id": passages[0],
                    "evidence_overlap": o,
                }
                for v, o in claims
            ],
        }
    )


def pilot():
    # q1 and q2 share passage pB, so they can never be each other's off-topic evidence
    return [
        rec("hi-q1-f", ["pA", "pB"]),
        rec("hi-q1-h", ["pA", "pB"], "hallucinated"),
        rec("hi-q2-f", ["pB", "pC"]),
        rec("hi-q3-f", ["pD", "pE"]),
        rec("hi-q4-f", ["pF", "pG"]),
    ]


def test_every_record_gets_disjoint_passages_and_no_gold():
    records = pilot()
    off, stats = offtopic_records(records, seed=1)
    assert stats == {"records": 5, "groups": 4, "unpaired_records": 0}
    by_id = {r.id: r for r in records}
    for o in off:
        own = {p.passage_id for p in by_id[o.id.removesuffix("-off")].retrieved}
        assert not own & {p.passage_id for p in o.retrieved}
        assert not any(p.is_gold for p in o.retrieved)
        assert o.labels is None and o.claims == []
    assert [o.id for o in off] == [f"{r.id}-off" for r in records]  # input order


def test_a_questions_answers_share_their_off_topic_passages_and_the_seed_fixes_them():
    off, _ = offtopic_records(pilot(), seed=1)
    pid = {o.id: [p.passage_id for p in o.retrieved] for o in off}
    assert pid["hi-q1-f-off"] == pid["hi-q1-h-off"]
    assert offtopic_records(pilot(), seed=1)[0] == off


def test_a_group_with_no_disjoint_partner_is_counted_not_paired():
    off, stats = offtopic_records([rec("hi-q1-f", ["pA"]), rec("hi-q2-f", ["pA"])], seed=0)
    assert off == [] and stats["unpaired_records"] == 2


def test_flagged_counts_records_with_a_claim_not_supported():
    s, u = Verdict.SUPPORTED, Verdict.UNSUPPORTED
    records = [
        rec("hi-a", ["p"], claims=[(s, 1.0)]),
        rec("hi-b", ["p"], claims=[(s, 1.0), (u, 1.0)]),
    ]
    assert flagged(records) == {"n": 2, "flagged": 1, "share": 0.5}


def test_the_rule_maximises_balanced_accuracy_and_ties_go_to_the_lowest_threshold():
    s = Verdict.SUPPORTED
    off = [rec("hi-o1", ["p"], claims=[(s, 0.1)]), rec("hi-o2", ["p"], claims=[(s, 0.35)])]
    faithful = [rec("hi-f1", ["p"], claims=[(s, 0.9)]), rec("hi-f2", ["p"], claims=[(s, 0.6)])]
    hallucinated = [rec("hi-h1", ["p"], "hallucinated", claims=[(s, 0.0)])]  # not a negative
    tau, table = choose_overlap(off, faithful + hallucinated, grid=(0.2, 0.4, 0.5, 0.7))
    assert tau == 0.4  # 0.4 and 0.5 both separate perfectly; the lower one wins
    assert [row["balanced_accuracy"] for row in table] == [0.75, 1.0, 1.0, 0.75]


def test_the_rule_needs_overlap_scores():
    s = Verdict.SUPPORTED
    with pytest.raises(ValueError, match="evidence_overlap"):
        choose_overlap(
            [rec("hi-o", ["p"], claims=[(s, None)])], [rec("hi-f", ["p"], claims=[(s, 1)])]
        )
