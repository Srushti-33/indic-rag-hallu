"""C4 retrieval conditions (D-054): what each condition shows the generator."""

from collections import Counter

import pytest
from pydantic import ValidationError

from indichallu.data.schema import Condition, Record, RetrievedPassage
from indichallu.generation.conditions import condition_evidence, gold_slot, translate_passages


def ranking(gold_at: int | None = 4, n: int = 6) -> list[RetrievedPassage]:
    return [
        RetrievedPassage(
            passage_id=f"hi-p{i}", text=f"t{i}", score=1 - i / 10, rank=i, is_gold=i == gold_at
        )
        for i in range(1, n + 1)
    ]


def ids(evidence):
    return [p.passage_id for p in evidence]


def test_each_condition_shows_its_passages_in_prompt_order():
    r = ranking()
    kw = {"qa_id": "hi-q", "seed": 13}
    assert ids(condition_evidence(Condition.NATURAL, r, 3, **kw)[0]) == ["hi-p1", "hi-p2", "hi-p3"]
    assert ids(condition_evidence(Condition.GOLD_ONLY, r, 3, **kw)[0]) == ["hi-p4"]
    assert ids(condition_evidence(Condition.DISTRACTORS_ONLY, r, 3, **kw)[0]) == [
        "hi-p1",
        "hi-p2",
        "hi-p3",
    ]
    ev, row = condition_evidence(Condition.GOLD_DISTRACTORS, r, 3, **kw)
    assert sorted(ids(ev)) == ["hi-p1", "hi-p2", "hi-p4"] and ev[row["gold_slot"] - 1].is_gold
    assert [p.rank for p in ev] == [1, 2, 3] and row["gold_rank"] == 4
    assert {p.passage_id: p.score for p in ev} == {"hi-p1": 0.9, "hi-p2": 0.8, "hi-p4": 0.6}
    ev, row = condition_evidence(Condition.GOLD_ENGLISH, r, 3, english_gold="Age is 21.", **kw)
    assert [(p.passage_id, p.text, p.rank, p.score) for p in ev] == [
        ("hi-p4", "Age is 21.", 1, 0.6)
    ]
    # when the gold passage is retrieved first, distractors_only shows ranks 2..4
    assert ids(condition_evidence(Condition.DISTRACTORS_ONLY, ranking(1), 3, **kw)[0]) == [
        "hi-p2",
        "hi-p3",
        "hi-p4",
    ]


def test_conditions_that_cannot_be_built_are_refused():
    kw = {"qa_id": "hi-q", "seed": 13}
    with pytest.raises(ValueError, match="no gold passage"):
        condition_evidence(Condition.GOLD_ONLY, ranking(None), 3, **kw)
    with pytest.raises(ValueError, match="n >= 2"):
        condition_evidence(Condition.GOLD_DISTRACTORS, ranking(), 1, **kw)
    with pytest.raises(ValueError, match="translation"):
        condition_evidence(Condition.GOLD_ENGLISH, ranking(), 3, english_gold=" ", **kw)
    # natural needs no gold passage: retrieval may simply miss it
    ev, row = condition_evidence(Condition.NATURAL, ranking(None), 3, **kw)
    assert len(ev) == 3 and row["gold_rank"] is None and row["gold_slot"] is None


def test_gold_slot_is_close_to_uniform():
    counts = Counter(gold_slot(13, f"hi-{i}", 3) for i in range(3000))
    assert set(counts) == {0, 1, 2} and all(900 < c < 1100 for c in counts.values())
    assert gold_slot(13, "hi-1", 3) == gold_slot(13, "hi-1", 3)


def test_record_condition_is_optional_and_checked():
    base = {
        "id": "hi-q",
        "lang": "hi",
        "split": "test",
        "source": "injected",
        "question": "q",
        "retrieved": [ranking()[0].model_dump()],
        "answer": "a",
    }
    assert Record.model_validate(base).condition is None
    assert (
        Record.model_validate({**base, "condition": "gold_only"}).condition is Condition.GOLD_ONLY
    )
    with pytest.raises(ValidationError):
        Record.model_validate({**base, "condition": "gold_first"})


def test_passages_are_translated_in_one_request_sentence_by_sentence():
    class Fake:
        def __init__(self):
            self.calls = []

        def translate(self, texts, src, tgt="en"):
            self.calls.append(list(texts))
            return [f"en({t})" for t in texts]

        def capped(self, texts, src, tgt="en"):
            return [t.startswith("ख") for t in texts]

    tr = Fake()
    out = translate_passages(tr, {"p1": "क एक। क दो।", "p2": "ख तीन।"}, "hi")
    assert tr.calls == [["क एक।", "क दो।", "ख तीन।"]]  # one request: one model load
    assert out == {"p1": ("en(क एक।) en(क दो।)", 2, 0), "p2": ("en(ख तीन।)", 1, 1)}
