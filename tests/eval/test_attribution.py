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
    out = attribution(
        [record("g"), record("o"), record("o", other=GOLD + " और भी।")], thresholds=[0.1, 0.15]
    )
    assert (out["supported"], out["at_gold"], out["elsewhere_verbatim"], out["wrong"]) == (
        3,
        1,
        1,
        1,
    )
    assert out["wrong_longer_than_gold"] == 1
    assert out["wrong_gold_below"] == {"0.10": 0, "0.15": 1}


def test_unsupported_claims_and_hallucinated_records_are_not_counted():
    out = attribution(
        [record("o", verdict="UNSUPPORTED"), record("o", response="hallucinated")], [0.1]
    )
    assert (out["faithful_records"], out["claims"], out["supported"]) == (1, 1, 0)


def test_a_record_without_one_gold_passage_is_refused():
    r = record("g")
    r = r.model_copy(update={"retrieved": [r.retrieved[1]]})
    with pytest.raises(ValueError, match="one gold passage"):
        attribution([r], [0.1])
