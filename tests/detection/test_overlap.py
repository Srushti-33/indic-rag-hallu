"""T65 / D-038: the evidence-overlap guard."""

import numpy as np
import pytest

from indichallu.data.schema import Record, Verdict
from indichallu.detection.aggregate import Thresholds, decide
from indichallu.detection.detector import Detector
from indichallu.detection.overlap import IdfTable, evidence_overlap, word
from indichallu.detection.tune import redecide, tune_thresholds

CORPUS = [
    "राज्य सरकार ने गाँव में नई सड़क बनाई और लोग खुश हैं।",
    "भारत की राजधानी दिल्ली है और यह एक बड़ा शहर है।",
    "कलाम ने इसरो में काम किया और वे वैज्ञानिक थे।",
    "मानसून जून में आता है और किसान खेती करते हैं।",
]
IDF = IdfTable.from_texts(CORPUS)
OFF_TOPIC = ["अशोक एक महान सम्राट थे और उनका राज्य बड़ा था।"]


class EntailAll:
    def predict(self, pairs):
        return np.array([[0.95, 0.03, 0.02] for _ in pairs])


def record(answer, passages, rid="hi-q000001", labels=None):
    return Record.model_validate(
        {
            "id": rid,
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": "कौन?",
            "retrieved": [
                {"passage_id": f"hi-p{i}", "text": t, "score": 0.5, "rank": i + 1, "is_gold": False}
                for i, t in enumerate(passages)
            ],
            "answer": answer,
            "labels": labels,
        }
    )


def test_function_words_weigh_little_and_unseen_words_most():
    assert IDF.idf(word("और").key) == pytest.approx(0.0)  # in every passage
    assert IDF.idf(word("Facebook").key) == pytest.approx(np.log(5))  # in none
    assert IDF.idf(word("सरकार").key) > IDF.idf(word("है").key)


def test_the_facebook_case_has_almost_no_overlap():
    claim = "Facebook के CEO Sundar Pichai हैं"
    o = evidence_overlap(claim, OFF_TOPIC, IDF)
    assert o.score < 0.1
    assert {"Facebook", "CEO", "Sundar", "Pichai"} <= {claim[s:e] for s, e in o.missing}


def test_a_claim_copied_from_its_evidence_overlaps_fully():
    assert evidence_overlap("राज्य सरकार ने गाँव में नई सड़क बनाई", CORPUS[:1], IDF).score == 1.0


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("सरकारों ने सड़क बनाई", "सरकार ने सड़क बनाई"),  # inflection: same skeleton
        ("मुम्बई में बारिश", "मुंबई में बारिश"),  # spelling variant
        ("१९७२ में", "1972 में"),  # Indic digits
        ("ISRO launched", "isro launched"),  # Latin, case-insensitive
        ("हैदराबादमें बारिश", "हैदराबाद में बारिश"),  # agglutinated suffix: prefix match
    ],
)
def test_words_match_up_to_spelling_inflection_and_digits(claim, evidence):
    assert evidence_overlap(claim, [evidence], IDF).score == 1.0


def test_short_words_must_be_spelt_the_same():
    # राम / रोम share a skeleton under 4 characters, so they stay different words
    assert evidence_overlap("राम", ["रोम"], IDF).score == 0.0


def test_a_claim_of_function_words_only_has_nothing_to_check():
    assert evidence_overlap("और", OFF_TOPIC, IDF).score == 1.0


def test_missing_words_are_in_answer_offsets_heaviest_first():
    claim = "Facebook और सरकार"
    o = evidence_overlap(claim, OFF_TOPIC, IDF, start=10)
    assert o.missing[0] == (10, 18)  # Facebook, unseen, weighs most
    assert (19, 21) not in o.missing  # और weighs 0: never reported


def test_low_overlap_turns_supported_into_unsupported_and_is_stored():
    scores = [{"passage_id": "hi-p0", "entail": 0.9, "neutral": 0.05, "contradict": 0.05}]
    from indichallu.data.schema import PassageScores

    rows = [PassageScores(**s) for s in scores]
    on = decide("x", 0, 1, rows, Thresholds(0.5, 0.5, overlap=0.3), overlap=0.1)
    off = decide("x", 0, 1, rows, Thresholds(0.5, 0.5), overlap=0.1)
    high = decide("x", 0, 1, rows, Thresholds(0.5, 0.5, overlap=0.3), overlap=0.8)
    assert on.verdict is Verdict.UNSUPPORTED and on.evidence_overlap == 0.1
    assert off.verdict is Verdict.SUPPORTED  # overlap 0 = guard off
    assert high.verdict is Verdict.SUPPORTED


def test_the_guard_never_turns_contradicted_into_unsupported():
    from indichallu.data.schema import PassageScores

    rows = [PassageScores(passage_id="hi-p0", entail=0.01, neutral=0.09, contradict=0.9)]
    c = decide("x", 0, 1, rows, Thresholds(0.5, 0.5, overlap=0.9), overlap=0.0)
    assert c.verdict is Verdict.CONTRADICTED


def test_detector_scores_overlap_against_every_retrieved_passage():
    det = Detector(EntailAll(), "hi", Thresholds(0.5, 0.5, overlap=0.5), overlap_idf=IDF)
    off = det.detect(record("Facebook के CEO Sundar Pichai हैं।", OFF_TOPIC))
    on = det.detect(record("कलाम ने इसरो में काम किया।", [OFF_TOPIC[0], CORPUS[2]]))
    assert [c.verdict for c in off.claims] == [Verdict.UNSUPPORTED]
    assert off.claims[0].evidence_overlap < 0.1
    assert [c.verdict for c in on.claims] == [Verdict.SUPPORTED]
    assert on.claims[0].evidence_overlap == 1.0


def test_detector_without_idf_stores_no_overlap_and_refuses_a_threshold():
    det = Detector(EntailAll(), "hi", Thresholds(0.5, 0.5))
    assert det.detect(record("कलाम ने काम किया।", CORPUS)).claims[0].evidence_overlap is None
    with pytest.raises(ValueError, match="IDF table"):
        Detector(EntailAll(), "hi", Thresholds(0.5, 0.5, overlap=0.3))


def test_redecide_and_tuning_keep_the_overlap_and_its_threshold():
    det = Detector(EntailAll(), "hi", Thresholds(0.5, 0.5), overlap_idf=IDF)
    faithful = {"response": "faithful", "spans": []}
    r = det.detect(record("Facebook के CEO Sundar Pichai हैं।", OFF_TOPIC, labels=faithful))
    assert r.claims[0].verdict is Verdict.SUPPORTED  # guard off at overlap 0
    again = redecide(r, Thresholds(0.5, 0.5, overlap=0.5))
    assert again.claims[0].verdict is Verdict.UNSUPPORTED
    assert again.claims[0].evidence_overlap == r.claims[0].evidence_overlap
    th, _ = tune_thresholds([r], [0.5], [0.5], objective="span_f1", overlap=0.4)
    assert th.overlap == 0.4


def test_overlap_threshold_is_validated():
    with pytest.raises(ValueError, match="overlap"):
        Thresholds(0.5, 0.5, overlap=1.5)


def test_a_guard_threshold_without_an_overlap_score_is_an_error():
    from indichallu.data.schema import PassageScores

    rows = [PassageScores(passage_id="hi-p0", entail=0.9, neutral=0.05, contradict=0.05)]
    with pytest.raises(ValueError, match="evidence overlap"):
        decide("x", 0, 1, rows, Thresholds(0.5, 0.5, overlap=0.3), overlap=None)
    assert decide("x", 0, 1, rows, Thresholds(0.5, 0.5), overlap=None).verdict is Verdict.SUPPORTED


def test_similar_words_of_different_lengths_can_still_match():
    # skeletons 2 characters apart that SequenceMatcher rates >= 0.85 (CodeRabbit on #58)
    from difflib import SequenceMatcher

    from indichallu.detection.typed.entity import SIMILARITY

    claim, evidence = "haematological", "hematologica"
    assert SequenceMatcher(None, claim, evidence).ratio() >= SIMILARITY
    assert not claim.startswith(evidence) and not evidence.startswith(claim)
    assert evidence_overlap(claim, [evidence], IDF).score == 1.0
