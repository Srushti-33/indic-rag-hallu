"""T58 / D-048: baseline B3, an LLM as judge — prompt, reply parsing, span location."""

import pytest

from indichallu.data.schema import Record
from indichallu.detection.baselines.judge import (
    B3Stats,
    b3_detect,
    judge_prompt,
    load_prompt,
    locate,
    parse_reply,
    response_score,
)
from indichallu.eval.detection import response_prediction
from indichallu.generation.backends import Generation
from indichallu.retrieval.embed import REPO_ROOT

PROMPT = REPO_ROOT / "configs" / "detection" / "b3_judge_prompt.txt"
PASSAGE = "योजना के लाभ राज्य सरकार द्वारा दिए जाते हैं।"
ANSWER = "यह योजना राज्य सरकार द्वारा चलाई जाती है और आवेदक की आयु 21 वर्ष होनी चाहिए।"


def record(answer=ANSWER, question="योजना कौन चलाता है?"):
    return Record.model_validate(
        {
            "id": "hi-000001",
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": question,
            "retrieved": [
                {"passage_id": "p1", "text": PASSAGE, "score": 0.7, "rank": 1, "is_gold": True}
            ],
            "answer": answer,
            "claims": [],
            "labels": {"response": "faithful", "spans": []},
        }
    )


def fake(raw, probs=None, finish="stop"):
    calls = []

    def generate(prompt):
        calls.append(prompt)
        extra = {"finish_reason": finish}
        if probs is not None:
            extra["first_token_probs"] = probs
        return Generation(text=raw, raw=raw, extra=extra), False

    return generate, calls


def test_the_committed_prompt_has_each_field_once():
    template = load_prompt(PROMPT)
    prompt = judge_prompt(template, record())
    assert "[1] " + PASSAGE in prompt and ANSWER in prompt and "{answer}" not in prompt


def test_inserted_text_is_never_rescanned_for_fields():
    tricky = record(answer="उत्तर {question} है।")
    prompt = judge_prompt("{passages}|{question}|{answer}", tricky)
    assert prompt.endswith("|उत्तर {question} है।")


def test_a_prompt_missing_a_field_is_refused(tmp_path):
    bad = tmp_path / "p.txt"
    bad.write_text("{passages} {question}", "utf-8")
    with pytest.raises(ValueError, match="answer"):
        load_prompt(bad)


@pytest.mark.parametrize(
    ("raw", "hallucinated", "spans"),
    [
        ("VERDICT: YES\nSPANS:\n- आवेदक की आयु 21 वर्ष\n", True, ("आवेदक की आयु 21 वर्ष",)),
        ("VERDICT: NO\nSPANS:\n", False, ()),
        ("**VERDICT:** yes\n**SPANS:** “21 वर्ष”\n", True, ("21 वर्ष",)),
        ("VERDICT: YES\nSPANS:\n21 वर्ष होनी चाहिए\n* दूसरा\n", True, ("21 वर्ष होनी चाहिए", "दूसरा")),
        ("I cannot tell.", None, ()),
        ("VERDICT: YES SPANS: 21 वर्ष", True, ("21 वर्ष",)),
    ],
)
def test_replies_are_parsed(raw, hallucinated, spans):
    v = parse_reply(raw)
    assert (v.hallucinated, v.span_texts) == (hallucinated, spans)


def test_spans_are_found_exactly_then_across_whitespace_and_never_twice():
    a = "राज्य सरकार और  राज्य सरकार।"
    assert locate(a, "राज्य सरकार") == (0, 11)
    assert locate(a, "राज्य सरकार", [(0, 11)]) == (16, 27)
    assert locate(a, "और राज्य") == (12, 21)  # two spaces in the answer
    assert locate(a, "केंद्र सरकार") is None
    # a whitespace-flexible match that overlaps a taken span does not hide a later free one
    assert locate("a  a  a", "a a", [(0, 1)]) == (3, 7)


def test_worked_example_numeric_span_is_attributed():
    stats = B3Stats()
    gen, calls = fake(
        "VERDICT: YES\nSPANS:\nआवेदक की आयु 21 वर्ष होनी चाहिए\n", {"YES": 0.6, "NO": 0.2}
    )
    out = b3_detect(record(), gen, load_prompt(PROMPT), stats)
    (claim,) = out.claims
    assert ANSWER[claim.start : claim.end] == "आवेदक की आयु 21 वर्ष होनी चाहिए"
    assert claim.verdict.value == "UNSUPPORTED"
    assert out.response_score == pytest.approx(0.75)
    assert response_prediction(out) == (True, pytest.approx(0.75))
    assert len(calls) == 1 and stats.records == 1 and stats.whole_answer == 0


def test_yes_without_a_located_span_covers_the_whole_answer():
    stats = B3Stats()
    gen, _ = fake("VERDICT: YES\nSPANS:\nकुछ और\n")
    out = b3_detect(record(), gen, "{passages}{question}{answer}", stats)
    assert [(c.start, c.end) for c in out.claims] == [(0, len(ANSWER))]
    assert (stats.unlocated_lines, stats.whole_answer) == (1, 1)
    assert out.response_score == 1.0  # no probabilities: the verdict as 0/1


def test_no_ignores_spans_and_a_missing_verdict_falls_back_to_the_probabilities():
    stats = B3Stats()
    gen, _ = fake("VERDICT: NO\nSPANS:\n21 वर्ष\n", {"YES": 0.1, "NO": 0.9})
    out = b3_detect(record(), gen, "{passages}{question}{answer}", stats)
    assert out.claims == [] and out.response_score == pytest.approx(0.1)
    gen, _ = fake("hmm", {"YES": 0.7, "NO": 0.3}, finish="length")
    out = b3_detect(record(), gen, "{passages}{question}{answer}", stats)
    assert response_prediction(out)[0] is True
    assert (stats.no_verdict, stats.length_stops, stats.whole_answer) == (1, 1, 1)
    gen, _ = fake("VERDICT: NO", {"YES": 0.1, "NO": 0.2})
    b3_detect(record(), gen, "{passages}{question}{answer}", stats)
    assert stats.low_mass == 1  # P(YES) + P(NO) < 0.5


def test_response_score():
    assert response_score({"YES": 0.3, "NO": 0.1}, False) == pytest.approx(0.75)
    assert response_score({"YES": 0.0, "NO": 0.0}, True) == 1.0
    assert response_score(None, False) == 0.0
