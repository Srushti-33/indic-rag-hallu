"""The demo's checked examples are picked from run outputs by a fixed rule."""

import importlib.util
from pathlib import Path

from indichallu.data.schema import Record

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("mde", ROOT / "scripts" / "make_demo_examples.py")
mde = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mde)

PASSAGE = "उत्खनन 1815 ई. में हुआ और 12 मूर्तियाँ मिलीं।"


def rec(rid, answer, claims, gold=None):
    labels = (
        {"response": "faithful", "spans": []}
        if gold is None
        else {"response": "hallucinated", "spans": [gold]}
    )
    return Record.model_validate(
        {
            "id": f"hi-q{rid:06d}-h",
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": "कब?",
            "retrieved": [
                {"passage_id": "hi-p1", "text": PASSAGE, "score": 0.9, "rank": 1, "is_gold": True}
            ],
            "answer": answer,
            "claims": claims,
            "labels": labels,
        }
    )


def claim(answer, verdict, entail, spans=(), checks=None):
    return {
        "text": answer,
        "start": 0,
        "end": len(answer),
        "verdict": verdict,
        "best_passage_id": "hi-p1",
        "scores": {"entail": entail, "neutral": 1 - entail - 0.01, "contradict": 0.01},
        "typed_checks": checks or {},
        "typed_spans": list(spans),
        "type": spans[0]["type"] if spans and verdict != "SUPPORTED" else None,
    }


def test_one_example_of_each_kind_in_id_order():
    year = "उत्खनन 1804 ई. में हुआ"
    y = {"start": 7, "end": 11}
    count = "और 15 मूर्तियाँ मिलीं"
    n = {"start": 3, "end": 5}
    same = "उत्खनन 1815 ई. में हुआ"
    records = [
        # caught by the date check, NLI entailed it: kind 1
        rec(
            5,
            year,
            [
                claim(
                    year,
                    "UNSUPPORTED",
                    0.9,
                    [{**y, "type": "TEMPORAL", "verifier": "temporal"}],
                    {"temporal": "mismatch"},
                )
            ],
            {**y, "type": "TEMPORAL"},
        ),
        # a later record of the same kind is not taken
        rec(
            9,
            year,
            [
                claim(
                    year,
                    "UNSUPPORTED",
                    0.9,
                    [{**y, "type": "TEMPORAL", "verifier": "temporal"}],
                    {"temporal": "mismatch"},
                )
            ],
            {**y, "type": "TEMPORAL"},
        ),
        # caught, but NLI did not entail it: not an example of the typed check's value
        rec(
            1,
            count,
            [
                claim(
                    count,
                    "UNSUPPORTED",
                    0.2,
                    [{**n, "type": "NUMERICAL", "verifier": "numeric"}],
                    {"numeric": "mismatch"},
                )
            ],
            {**n, "type": "NUMERICAL"},
        ),
        rec(
            7,
            count,
            [
                claim(
                    count,
                    "UNSUPPORTED",
                    0.8,
                    [{**n, "type": "NUMERICAL", "verifier": "numeric"}],
                    {"numeric": "mismatch"},
                )
            ],
            {**n, "type": "NUMERICAL"},
        ),
        rec(3, same, [claim(same, "SUPPORTED", 0.95)]),
        rec(4, year, [claim(year, "SUPPORTED", 0.95)], {**y, "type": "TEMPORAL"}),  # a miss
    ]
    out = mde.pick(records, entail_threshold=0.5)
    assert [e["record"]["id"] for e in out] == [
        "hi-q000005-h",
        "hi-q000007-h",
        "hi-q000003-h",
        "hi-q000004-h",
    ]
    assert "Changed date" in out[0]["label"] and "“1804”" in out[0]["note"]
    assert "entailment 0.90" in out[0]["note"]
    assert "any retrieved passage" in out[0]["note"]  # the default scope, "all" (D-033)
    assert "best-matching" not in out[0]["note"]
    assert "Changed number" in out[1]["label"] and out[3]["label"] == "A miss (limitation)"
    for e in out:  # every example is a valid record again
        Record.model_validate(e["record"])


def test_kinds_without_a_record_are_skipped():
    same = "उत्खनन 1815 ई. में हुआ"
    out = mde.pick([rec(1, same, [claim(same, "SUPPORTED", 0.95)])], 0.5)
    assert [e["label"] for e in out] == ["Faithful answer: every claim supported"]


def test_note_names_the_typed_scope_of_the_run():
    year = "उत्खनन 1804 ई. में हुआ"
    y = {"start": year.index("1804"), "end": year.index("1804") + 4}
    r = rec(
        5,
        year,
        [
            claim(
                year,
                "UNSUPPORTED",
                0.9,
                [{**y, "type": "TEMPORAL", "verifier": "temporal"}],
                {"temporal": "mismatch"},
            )
        ],
        {**y, "type": "TEMPORAL"},
    )
    note = mde.pick([r], 0.5, scope="window")[0]["note"]
    assert "the claim's best-matching evidence window" in note
