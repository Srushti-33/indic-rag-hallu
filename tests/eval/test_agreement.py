"""T70 / D-052: inter-annotator agreement (Cohen's kappa, Krippendorff's alpha, spans)."""

import pytest
from sklearn.metrics import cohen_kappa_score

from indichallu.data.schema import Record
from indichallu.eval.agreement import (
    agreement,
    cohen_kappa,
    krippendorff_alpha_nominal,
    pair_records,
    span_overlap,
    span_units,
)
from indichallu.eval.spans import span_metrics

H3 = "छोटे किसानों को हर साल 8,000 रुपये तीन किस्तों में मिलते हैं।"
H11 = "उनका जन्म 19 नवंबर 1828 को ग्वालियर में हुआ था।"
N = None


def rec(rid, answer, response, *spans, lang="hi"):
    """spans: (text, type or None, relation)"""
    out = []
    for text, type_, relation in spans:
        s = answer.index(text)
        out.append({"start": s, "end": s + len(text), "type": type_, "relation": relation})
    return Record.model_validate(
        {
            "id": rid,
            "lang": lang,
            "split": "test",
            "source": "natural",
            "question": "प्रश्न?",
            "retrieved": [
                {"passage_id": "p", "text": "x", "score": 1.0, "rank": 1, "is_gold": True}
            ],
            "generator": {
                "model": "m",
                "revision": "r",
                "decoding": {"temperature": 0.0, "max_new_tokens": 8},
            },
            "answer": answer,
            "labels": {"response": response, "spans": out},
        }
    )


def test_alpha_reproduces_krippendorffs_worked_example():
    # Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability": nominal data,
    # 4 coders x 12 units with missing values; alpha = 0.743. The `krippendorff` package
    # gives 0.7434 on the same table (checked once, D-052).
    coders = [
        [1, 2, 3, 3, 2, 1, 4, 1, 2, N, N, N],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, N, 3],
        [N, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, N],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, N],
    ]
    alpha = krippendorff_alpha_nominal([list(u) for u in zip(*coders, strict=True)])
    assert alpha == pytest.approx(0.7434, abs=5e-5)


def test_alpha_edge_cases():
    assert krippendorff_alpha_nominal([["a", "a"], ["b", "b"]]) == 1.0
    assert krippendorff_alpha_nominal([["a", "a"], ["a", "a"]]) is None  # no variation
    assert krippendorff_alpha_nominal([["a", None], [N, "b"]]) is None  # nothing pairable
    assert krippendorff_alpha_nominal([["a", "b"], ["b", "a"]]) < 0  # systematic disagreement


def test_kappa_matches_scikit_learn_and_handles_one_label():
    a = ["faithful", "hallucinated", "hallucinated", "refusal", "faithful", "hallucinated"]
    b = ["faithful", "hallucinated", "faithful", "refusal", "faithful", "faithful"]
    assert cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))
    assert cohen_kappa(["x", "x"], ["x", "x"]) is None and cohen_kappa([], []) is None
    with pytest.raises(ValueError):
        cohen_kappa(["x"], [])


def test_identical_annotators_agree_perfectly():
    items = [
        rec("hi-1", H3, "hallucinated", ("8,000", "NUMERICAL", "conflict")),
        rec("hi-2", H11, "hallucinated", ("ग्वालियर", "LOCATION", "conflict")),
        rec("hi-3", H3, "faithful"),
    ]
    r = agreement(items, items)["pooled"]
    assert r["items_both"] == 3 and r["response"]["kappa"] == 1.0
    spans = r["spans"]
    assert spans["alpha_token"] == spans["alpha_char"] == spans["alpha_token_type"] == 1.0
    assert spans["char_f1"] == spans["token_iou"] == spans["exact_f1"] == 1.0


def test_a_wider_span_and_a_different_type_cost_what_they_should():
    a = [rec("hi-1", H3, "hallucinated", ("8,000", "NUMERICAL", "conflict"))]
    b = [rec("hi-1", H3, "hallucinated", ("8,000 रुपये", None, "conflict"))]
    r = agreement(a, b)["pooled"]
    assert r["response"]["observed"] == 1.0
    s = r["spans"]
    assert s["exact_f1"] == 0.0  # different offsets
    assert s["token_iou"] == 0.5  # 1 shared token of 2 marked
    assert s["char_f1"] == pytest.approx(2 * 5 / (5 + 11))  # "रुपये" adds 5 letters and a space
    assert 0 < s["alpha_token"] < 1
    # by type, the shared token is NUMERICAL for A and UNTYPED for B: worse than binary
    assert s["alpha_token_type"] < s["alpha_token"]


def test_span_units_count_tokens_and_non_space_characters():
    pair = pair_records([rec("hi-1", H3, "faithful")], [rec("hi-1", H3, "faithful")])
    assert len(span_units(pair, "char")) == sum(not c.isspace() for c in H3)
    tokens = span_units(pair, "token")
    assert all(u == ["O", "O"] for u in tokens) and len(tokens) >= len(H3.split())
    with pytest.raises(ValueError):
        span_units(pair, "word")


def test_pairs_need_labels_on_both_sides_and_the_same_answer():
    a = [rec("hi-1", H3, "faithful"), rec("hi-2", H11, "faithful")]
    b = [rec("hi-2", H11, "faithful"), rec("hi-3", H3, "faithful")]
    r = agreement(a, b)["pooled"]
    assert (r["items_both"], r["items_only_a"], r["items_only_b"]) == (1, 1, 1)
    with pytest.raises(ValueError, match="different answer"):
        pair_records([rec("hi-1", H3, "faithful")], [rec("hi-1", H3 + " ", "faithful")])


def test_nothing_in_common_gives_undefined_values():
    r = agreement([rec("hi-1", H3, "faithful")], [rec("hi-2", H3, "faithful")])["pooled"]
    assert r["items_both"] == 0 and r["response"]["kappa"] is None
    assert r["response"]["observed"] is None and r["spans"]["alpha_token"] is None


def test_one_annotator_marks_a_span_the_other_does_not():
    a = [rec("hi-1", H3, "hallucinated", ("8,000", "NUMERICAL", "conflict"))]
    b = [rec("hi-1", H3, "faithful")]
    r = agreement(a, b)["pooled"]
    assert r["response"]["confusion"] == {"hallucinated|faithful": 1}
    assert r["spans"]["token_iou"] == 0.0 and r["spans"]["exact_f1"] == 0.0
    assert r["spans"]["alpha_token"] < 1


def test_duplicate_ids_are_refused():
    one = rec("hi-1", H3, "faithful")
    with pytest.raises(ValueError, match="annotator A has duplicate"):
        pair_records([one, one], [one])
    with pytest.raises(ValueError, match="annotator B has duplicate"):
        pair_records([one], [one, one])


def test_overlap_scores_equal_the_detector_span_metrics():
    """Agreement and detector results are on one scale: B's spans scored as predictions
    against A's as gold give the same numbers through eval/spans.py."""
    a = rec("hi-1", H3, "hallucinated", ("8,000", "NUMERICAL", "conflict"))
    b = rec("hi-1", H3, "hallucinated", ("8,000 रुपये", None, "conflict"))
    s = H3.index("8,000 रुपये")
    claim = {"text": "8,000 रुपये", "start": s, "end": s + 11, "verdict": "UNSUPPORTED"}
    as_prediction = Record.model_validate({**a.model_dump(mode="json"), "claims": [claim]})
    m = span_metrics([as_prediction])
    o = span_overlap(pair_records([a], [b]))
    assert (o["char_f1"], o["token_iou"], o["exact_f1"]) == (
        m["span_f1"],
        m["token_iou"],
        m["exact_f1"],
    )


def test_every_measure_is_reported_per_language_and_pooled():
    """CodeRabbit on #100: a Hindi 1.0 and a Marathi 0.0 must not hide in a pooled 0.5."""
    a = [
        rec("hi-1", H3, "hallucinated", ("8,000", "NUMERICAL", "conflict")),
        rec("mr-1", H3, "faithful", lang="mr"),
        rec("mr-2", H11, "faithful", lang="mr"),
    ]
    b = [
        rec("hi-1", H3, "hallucinated", ("8,000", "NUMERICAL", "conflict")),
        rec("mr-1", H3, "hallucinated", ("8,000", "NUMERICAL", "conflict"), lang="mr"),
    ]
    r = agreement(a, b)
    assert set(r) == {"pooled", "per_language"} and set(r["per_language"]) == {"hi", "mr"}
    hi, mr = r["per_language"]["hi"], r["per_language"]["mr"]
    assert hi["response"]["observed"] == 1.0 and mr["response"]["observed"] == 0.0
    assert r["pooled"]["response"]["observed"] == 0.5
    assert (mr["items_both"], mr["items_only_a"], hi["items_only_a"]) == (1, 1, 0)
    assert hi["spans"]["exact_f1"] == 1.0 and mr["spans"]["exact_f1"] == 0.0


def test_pair_records_rejects_different_samples():
    a = rec("hi-000001", H3, "faithful")
    a = a.model_copy(update={"sample_id": "a" * 64})
    b = a.model_copy(update={"sample_id": "b" * 64})

    with pytest.raises(ValueError, match="different samples"):
        pair_records([a], [b])


def test_pair_records_rejects_missing_sample_id():
    a = rec("hi-000001", H3, "faithful")
    b = a.model_copy(update={"sample_id": "a" * 64})

    with pytest.raises(ValueError, match="different samples"):
        pair_records([a], [b])


def test_pair_records_rejects_different_passages():
    a = rec("hi-000001", H3, "faithful")
    a = a.model_copy(update={"sample_id": "a" * 64})

    changed = a.retrieved[0].model_copy(update={"text": "Different passage"})
    b = a.model_copy(update={"retrieved": [changed]})

    with pytest.raises(ValueError, match="different passages"):
        pair_records([a], [b])


def test_pair_records_accepts_matching_samples():
    a = rec("hi-000001", H3, "faithful")
    a = a.model_copy(update={"sample_id": "a" * 64})
    b = a.model_copy(deep=True)

    assert pair_records([a], [b]) == [(a, b)]
