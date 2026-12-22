import importlib.util
from pathlib import Path

import pytest

from indichallu.data.schema import Record
from indichallu.eval.attribution import attribution

GOLD = "दिल्ली भारत की राजधानी है।"
OTHER = "यह अनुच्छेद किसी और विषय के बारे में है और काफ़ी लंबा है।"


def record(best: str, verdict="SUPPORTED", other=OTHER, gold_entail=0.12, response="faithful"):
    claim = "दिल्ली भारत की राजधानी है"
    scores = [
        {"passage_id": p, "entail": e, "neutral": 1 - e, "contradict": 0.0}
        for p, e in (("g", gold_entail), ("o", 0.4))
    ]
    return Record.model_validate(
        {
            "id": "hi-1",
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": "q",
            "retrieved": [
                {"passage_id": "g", "text": GOLD, "score": 0.9, "rank": 1, "is_gold": True},
                {"passage_id": "o", "text": other, "score": 0.8, "rank": 2, "is_gold": False},
            ],
            "answer": GOLD,
            "claims": [
                {
                    "text": claim,
                    "start": 0,
                    "end": len(claim),
                    "verdict": verdict,
                    "best_passage_id": best,
                    "scores": {"entail": 0.4, "neutral": 0.6, "contradict": 0.0},
                    "passage_scores": scores,
                }
            ],
            "labels": {
                "response": response,
                "spans": [{"start": 0, "end": 6, "type": "NUMERICAL"}]
                if response == "hallucinated"
                else [],
            },
        }
    )


def test_counts_where_a_supported_claim_points():
    records = [record("g"), record("o"), record("o", other=GOLD + " और भी।")]
    out = attribution(records, lambda r: 0.15)
    assert (out["supported"], out["at_gold"], out["elsewhere_verbatim"]) == (3, 1, 1)
    assert out["elsewhere_without_claim"] == 1
    assert out["without_claim_longer_than_gold"] == 1
    assert out["without_claim_gold_below"] == 1  # gold entails 0.12 < 0.15
    assert attribution(records, lambda r: 0.10)["without_claim_gold_below"] == 0


def test_unsupported_claims_and_hallucinated_records_are_not_counted():
    out = attribution(
        [record("o", verdict="UNSUPPORTED"), record("o", response="hallucinated")], lambda r: 0.1
    )
    assert (out["faithful_records"], out["claims"], out["supported"]) == (1, 1, 0)


def test_a_record_without_one_gold_passage_is_refused():
    r = record("g")
    r = r.model_copy(update={"retrieved": [r.retrieved[1]]})
    with pytest.raises(ValueError, match="one gold passage"):
        attribution([r], lambda r: 0.1)


def test_the_script_refuses_a_test_run(tmp_path):
    path = Path(__file__).parents[2] / "scripts/analyze_attribution.py"
    spec = importlib.util.spec_from_file_location("analyze_attribution", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    test_record = record("g").model_copy(update={"split": "test"})
    (tmp_path / "ours_c2.val.cv.jsonl").write_text(test_record.model_dump_json() + "\n", "utf-8")
    with pytest.raises(SystemExit):
        script.main(["--run", str(tmp_path), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()
