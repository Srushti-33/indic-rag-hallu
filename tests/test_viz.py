"""T38: demo rendering (pure HTML; no Gradio needed)."""

import re

import pytest

from indichallu.data.schema import Record, Verdict
from indichallu.viz import (
    closest_sentence,
    render_answer,
    render_claim_cards,
    render_claims,
    render_claims_table,
    render_legend,
    render_passages,
    render_pipeline,
    render_score_matrix,
    render_summary,
)

ANSWER = "यह योजना राज्य सरकार द्वारा चलाई जाती है और आवेदक की आयु 21 वर्ष होनी चाहिए।"
C1, C2 = "योजना राज्य सरकार द्वारा चलाई जाती है", "आवेदक की आयु 21 वर्ष होनी चाहिए"


def rec():
    s1, s2 = ANSWER.index(C1), ANSWER.index(C2)
    return Record.model_validate(
        {
            "id": "hi-demo",
            "lang": "hi",
            "split": "test",
            "source": "injected",
            "question": "पात्रता?",
            "retrieved": [
                {
                    "passage_id": "p1",
                    "text": "<b>योजना</b> के लाभ।",
                    "score": 0.8,
                    "rank": 1,
                    "is_gold": True,
                },
                {"passage_id": "p2", "text": "अन्य।", "score": 0.4, "rank": 2, "is_gold": False},
            ],
            "answer": ANSWER,
            "claims": [
                {
                    "text": C1,
                    "start": s1,
                    "end": s1 + len(C1),
                    "verdict": "SUPPORTED",
                    "best_passage_id": "p1",
                    "scores": {"entail": 0.79, "neutral": 0.2, "contradict": 0.01},
                },
                {
                    "text": C2,
                    "start": s2,
                    "end": s2 + len(C2),
                    "verdict": "UNSUPPORTED",
                    "best_passage_id": "p2",
                    "type": "NUMERICAL",
                },
            ],
        }
    )


def test_answer_highlights_every_claim_and_keeps_the_rest():
    html = render_answer(rec())
    assert html.count("<mark") == 2
    assert "SUPPORTED · evidence [1] · entail 0.79" in html
    assert "UNSUPPORTED · NUMERICAL · evidence [2]" in html
    assert "यह " in html and "और" in html and "।" in html  # text outside claims kept


@pytest.mark.parametrize(
    ("verdict", "symbol"),
    [
        (Verdict.SUPPORTED, "✓"),
        (Verdict.UNSUPPORTED, "?"),
        (Verdict.CONTRADICTED, "✗"),
    ],
)
def test_answer_shows_accessible_verdict_mark(verdict, symbol):
    r = rec()
    r.claims[0] = r.claims[0].model_copy(update={"verdict": verdict})

    html = render_answer(r)
    highlights = re.findall(r"<mark\b[^>]*>(.*?)</mark>", html)

    assert len(highlights) == 2
    assert re.fullmatch(
        rf'<span role="img" aria-label="{verdict.value}" '
        rf'style="[^"]*">{re.escape(symbol)}</span>{re.escape(C1)}',
        highlights[0],
    )


def test_legend_shows_all_verdict_marks():
    html = render_legend()

    for verdict, symbol in (
        ("SUPPORTED", "✓"),
        ("UNSUPPORTED", "?"),
        ("CONTRADICTED", "✗"),
    ):
        assert re.search(
            rf'<span role="img" aria-label="{verdict}" '
            rf'style="[^"]*">{re.escape(symbol)}</span>{verdict}',
            html,
        )


def test_claims_table_and_passages_are_escaped():
    rows = render_claims(rec())
    assert rows[0] == [C1, "SUPPORTED", "—", "[1]", "0.79", "—", "—"]
    assert rows[1] == [C2, "UNSUPPORTED", "NUMERICAL", "[2]", "—", "—", "—"]
    html = render_passages(rec())
    assert "&lt;b&gt;योजना&lt;/b&gt;" in html and "gold" in html


def typed_rec():
    """rec() with the age claim caught by the numeric verifier: the span is "21"."""
    r = rec().model_dump()
    s21 = ANSWER.index("21")
    r["claims"][1].update(
        typed_checks={"numeric": "mismatch"},
        typed_spans=[{"start": s21, "end": s21 + 2, "type": "NUMERICAL", "verifier": "numeric"}],
    )
    return Record.model_validate(r)


def test_a_typed_mismatch_is_marked_inside_its_claim():
    html = render_answer(typed_rec())
    assert html.count("<mark") == 2  # still one highlight per claim
    assert ">21</span><sup" in html and "NUMERICAL</sup>" in html
    assert "not in the evidence (numeric check)" in html
    assert "आवेदक की आयु " in html and " वर्ष होनी चाहिए" in html  # the rest of the claim
    assert render_claims(typed_rec())[1][5:] == ["mismatch", "—"]


def test_summary_card_counts_verdicts_and_names_error_types():
    html = render_summary(typed_rec())
    assert "Hallucination found" in html and "1 of 2 claims not supported" in html
    assert "SUPPORTED 1" in html and "UNSUPPORTED 1" in html and "CONTRADICTED 0" in html
    assert "NUMERICAL" in html
    ok = Record.model_validate({**rec().model_dump(), "claims": [rec().claims[0].model_dump()]})
    assert "All 1 claims are supported by the evidence" in render_summary(ok)
    refused = Record.model_validate({**rec().model_dump(), "claims": [], "refusal": True})
    assert "refusal" in render_summary(refused)
    # Codex on #40: an answer with no claims (e.g. only punctuation) is not "all supported"
    empty = Record.model_validate({**rec().model_dump(), "answer": "।", "claims": []})
    html = render_summary(empty)
    assert "No claims to check" in html and "supported by the evidence" not in html


def test_passages_say_which_claims_use_them():
    html = render_passages(rec())
    assert "evidence for claim 1" in html and "evidence for claim 2" in html
    assert "retrieval score 0.800" in html


def test_static_parts():
    assert render_pipeline().count('1.4em">→</div>') == 4  # 5 stages, 4 arrows
    assert "Check values" in render_pipeline()
    assert all(v in render_legend() for v in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED"))


def test_claims_table_html_colours_verdicts_and_flags_mismatches():
    html = render_claims_table(typed_rec())
    assert html.count("<tr>") == 3  # header + 2 claims
    assert "mismatch" in html and "UNSUPPORTED" in html and "NUMERICAL" in html


def test_closest_sentence_is_found_by_shared_words_and_shown_with_the_full_passage():
    passage = "पहला वाक्य यहाँ है। उत्खनन 1815 ई. में हुआ। तीसरा वाक्य।"
    span = closest_sentence(passage, "उत्खनन 1804 ई. में हुआ", "hi")
    assert span is not None and passage[span[0] : span[1]].strip() == "उत्खनन 1815 ई. में हुआ।"
    assert closest_sentence(passage, "कुछ और", "hi") is None
    r = rec().model_dump()
    r["retrieved"][0]["text"] = passage
    r["claims"][0]["text"] = r["answer"][r["claims"][0]["start"] : r["claims"][0]["end"]]
    html = render_passages(Record.model_validate(r))
    assert "show full passage" in html and "claim 1" in html


def test_every_text_element_has_its_own_colour():
    """Dark theme (Gradio colours p, th, td, b and div text itself, which overrode the colour
    inherited from the white card and left pale text on white): each text element carries an
    explicit colour."""
    import re
    import sys
    from pathlib import Path

    from indichallu.viz import render_plain_answer

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
    import app  # noqa: PLC0415

    record = app.CHECKED[0]["record"]
    pages = [
        render_answer(record),
        render_plain_answer("उत्तर"),
        render_summary(record),
        render_claims_table(record),
        render_passages(record),
    ]
    for html in pages:
        for tag in re.findall(r"<(?:p|th|td|b)\b[^>]*>", html):
            assert "color:" in tag, tag
        # a text-holding div (passage body, snippet) must set its colour too
        for tag in re.findall(r'<div style="[^"]*line-height[^"]*">', html):
            assert "color:" in tag, tag


def test_a_passage_without_a_retrieval_score_says_so():
    r = rec()
    r.retrieved[0] = r.retrieved[0].model_copy(update={"score": None})
    html = render_passages(r)
    assert "no retrieval score" in html and "retrieval score 0.800" not in html


def test_summary_has_a_gauge_and_passages_have_score_rings():
    r = rec()
    assert 'aria-label="50% of claims supported"' in render_summary(r)
    assert render_passages(r).count("<svg") == len(r.retrieved)


def test_claim_cards_show_verdict_evidence_and_the_typed_mismatch():
    html = render_claim_cards(typed_rec())
    assert html.count("claim-card") == len(typed_rec().claims)
    assert "UNSUPPORTED" in html and "mismatch" in html and "evidence [" in html


def test_a_date_mismatch_is_marked_like_a_number_mismatch():
    r = rec().model_dump()
    r["claims"][1]["typed_checks"] = {"temporal": "mismatch"}
    html = render_claim_cards(Record.model_validate(r))
    assert "dates <b" in html and "mismatch</b>" in html


def test_score_matrix_lists_every_passage_for_every_claim_and_marks_the_used_one():
    r = rec().model_dump()
    r["claims"][0]["passage_scores"] = [
        {"passage_id": "p1", "entail": 0.79, "neutral": 0.2, "contradict": 0.01},
        {"passage_id": "p2", "entail": 0.1, "neutral": 0.8, "contradict": 0.1},
    ]
    html = render_score_matrix(Record.model_validate(r))
    # a header row per claim, and one row per passage for claim 1 (claim 2 has no scores)
    assert html.count("<tr>") == 2 + 2
    assert "0.79" in html and "0.10" in html and "scorematrix" in html
    assert "[1] ★</td>" in html and "[2] ★" not in html  # the used passage, not the legend
    assert "0.80" in html  # the retrieval score of p1 is shown next to its NLI scores


def test_score_matrix_says_so_when_there_are_no_claims():
    r = rec().model_dump()
    r["claims"] = []
    html = render_score_matrix(Record.model_validate(r))
    assert "No claims to score" in html and "<table" not in html


def test_score_matrix_shows_a_dash_for_a_passage_without_a_retrieval_score():
    r = rec().model_dump()
    r["retrieved"][0]["score"] = None
    html = render_score_matrix(Record.model_validate(r))
    assert "[1] ★</td>" in html and ">—</td>" in html
