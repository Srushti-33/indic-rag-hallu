"""T24-T27, T33-T34: decomposition, alignment, aggregation, B1, tuning, worked example."""

import numpy as np
import pytest

from indichallu.data.schema import Record, RetrievedPassage, SpanType, Verdict
from indichallu.detection.aggregate import Thresholds, decide, guess_type
from indichallu.detection.align import Aligner, premise_windows
from indichallu.detection.decompose import decompose
from indichallu.detection.detector import Detector, b1_claims, load_detection_config
from indichallu.detection.tune import redecide, tune_thresholds
from indichallu.text.sentseg import tokens

PASSAGE = "…योजना के लाभ राज्य सरकार द्वारा दिए जाते हैं।"
ANSWER = "यह योजना राज्य सरकार द्वारा चलाई जाती है और आवेदक की आयु 21 वर्ष होनी चाहिए।"
CLAIM_1 = "योजना राज्य सरकार द्वारा चलाई जाती है"
CLAIM_2 = "आवेदक की आयु 21 वर्ष होनी चाहिए"


class OverlapNLI:
    """Deterministic stand-in for CI: entailment = share of hypothesis tokens found in the
    premise; contradiction when the hypothesis has a number the premise contradicts."""

    def __init__(self):
        self.calls = 0

    def predict(self, pairs):
        self.calls += 1
        out = []
        for premise, hyp in pairs:
            h = [t.text for t in tokens(hyp)]
            p = {t.text for t in tokens(premise)}
            e = sum(t in p for t in h) / max(len(h), 1)
            nums_h = {t for t in h if t.isdigit()}
            nums_p = {t for t in p if t.isdigit()}
            c = 0.8 if nums_h and nums_p and not nums_h & nums_p else 0.0
            e = min(e, 1 - c)
            out.append([e, 1 - e - c, c])
        return np.array(out)


def record(answer=ANSWER, passages=(PASSAGE,), split="test", labels=None, rid=1):
    return Record.model_validate(
        {
            "id": f"hi-q{rid:06d}",
            "lang": "hi",
            "split": split,
            "source": "injected",
            "question": "इस योजना के लिए पात्रता क्या है?",
            "retrieved": [
                {
                    "passage_id": f"hi-p{i}",
                    "text": t,
                    "score": 0.9 - i / 10,
                    "rank": i + 1,
                    "is_gold": i == 0,
                }
                for i, t in enumerate(passages)
            ],
            "answer": answer,
            "labels": labels,
        }
    )


def detector(**kw):
    return Detector(OverlapNLI(), "hi", Thresholds(0.5, 0.5), **kw)


# --- decomposition (T24) ---------------------------------------------------------------


def test_worked_example_decomposes_into_the_deck_claims():
    claims = decompose(ANSWER, "hi")
    assert [c.text for c in claims] == [CLAIM_1, CLAIM_2]
    for c in claims:
        assert ANSWER[c.start : c.end] == c.text  # offsets into the original answer


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("राम और श्याम स्कूल गए।", ["राम और श्याम स्कूल गए"]),  # short noun phrase stays whole
        ("वह आया। वह गया।", ["वह आया", "वह गया"]),  # short: demonstrative kept
        ("मौसम अच्छा था; हम घूमने गए।", ["मौसम अच्छा था", "हम घूमने गए"]),
        ("दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है।", ["दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है"]),
        ("", []),
    ],
)
def test_decomposition_rules(answer, expected):
    assert [c.text for c in decompose(answer, "hi")] == expected


def test_unknown_language_falls_back_to_sentences():
    """Tamil now has rules (T53), but "I came" is too short a clause to split off."""
    text = "நான் வந்தேன் மற்றும் அவர் போனார். சரி."
    assert [c.text for c in decompose(text, "ta")] == ["நான் வந்தேன் மற்றும் அவர் போனார்", "சரி"]


# --- alignment (T25) -------------------------------------------------------------------


def test_every_claim_is_scored_against_every_passage():
    rec = record(passages=(PASSAGE, "हिमालय उत्तर में है।", "क्रिकेट खेल है।"))
    out = Aligner(OverlapNLI(), "hi").score([CLAIM_1, CLAIM_2], rec.retrieved)
    assert len(out) == 2 and all(len(row) == 3 for row in out)
    assert [s.passage_id for s in out[0]] == ["hi-p0", "hi-p1", "hi-p2"]
    for row in out:
        for s in row:
            assert s.entail + s.neutral + s.contradict == pytest.approx(1.0)


def test_long_passages_are_windowed_and_digits_normalised():
    sents = [f"वाक्य संख्या {i} यहाँ है।" for i in range(10)] + ["आवेदक की आयु २१ वर्ष होनी चाहिए।"]
    long_passage = " ".join(sents)
    assert len(premise_windows(long_passage, "hi", 3)) == len(sents) - 2
    rec = record(passages=(long_passage,))
    (row,) = Aligner(OverlapNLI(), "hi").score([CLAIM_2], rec.retrieved)
    assert row[0].entail == pytest.approx(1.0)  # found in the last window, २१ == 21


# --- aggregation (T26) -----------------------------------------------------------------


def ps(pid, e, c):
    from indichallu.data.schema import PassageScores

    return PassageScores(passage_id=pid, entail=e, neutral=1 - e - c, contradict=c)


@pytest.mark.parametrize(
    ("scores", "verdict", "best"),
    [
        ([ps("a", 0.2, 0.1), ps("b", 0.7, 0.0)], Verdict.SUPPORTED, "b"),
        ([ps("a", 0.2, 0.6), ps("b", 0.3, 0.0)], Verdict.CONTRADICTED, "a"),
        ([ps("a", 0.2, 0.1), ps("b", 0.3, 0.2)], Verdict.UNSUPPORTED, "b"),
        ([ps("a", 0.6, 0.0), ps("b", 0.0, 0.9)], Verdict.SUPPORTED, "a"),  # support wins
    ],
)
def test_decision_rule(scores, verdict, best):
    c = decide("x", 0, 1, scores, Thresholds(0.5, 0.5))
    assert c.verdict is verdict and c.best_passage_id == best
    assert len(c.passage_scores) == 2


def test_guess_type():
    assert guess_type("आयु 21 वर्ष") is SpanType.NUMERICAL
    assert guess_type("आयु २१ वर्ष") is SpanType.NUMERICAL
    assert guess_type("1947 में स्वतंत्रता") is SpanType.TEMPORAL
    assert guess_type("15 अगस्त को") is SpanType.TEMPORAL
    assert guess_type("राम दिल्ली गए") is None
    with pytest.raises(ValueError):
        Thresholds(1.5, 0.5)


# --- the detector, B1 and the worked example (T27, T33) --------------------------------


def test_worked_example_regression():
    """Deck slide 17: claim 1 SUPPORTED, claim 2 UNSUPPORTED (NUMERICAL), offsets on the
    age clause. CI version with the deterministic stand-in NLI; the real model is the
    slow test below."""
    out = detector().detect(record())
    c1, c2 = out.claims
    assert (c1.text, c1.verdict, c1.best_passage_id) == (CLAIM_1, Verdict.SUPPORTED, "hi-p0")
    assert (c2.text, c2.verdict, c2.type) == (CLAIM_2, Verdict.UNSUPPORTED, SpanType.NUMERICAL)
    assert ANSWER[c2.start : c2.end] == CLAIM_2


def test_b1_uses_whole_sentences():
    assert [c.text for c in b1_claims(ANSWER, "hi")] == [ANSWER[:-1]]
    out = detector(claim_fn=b1_claims).detect(record())
    assert len(out.claims) == 1  # one sentence-level verdict, no localisation


def test_detector_uses_only_retrieved_evidence():
    no_evidence = record(passages=("क्रिकेट भारत में लोकप्रिय खेल है।",))
    assert all(c.verdict is not Verdict.SUPPORTED for c in detector().detect(no_evidence).claims)
    with pytest.raises(ValueError):
        Detector(OverlapNLI(), "mr", Thresholds()).detect(record())


def test_m0_detection_config():
    cfg = load_detection_config("m0")
    assert len(cfg["nli"]["revision"]) == 40 and cfg["nli"]["licence"] == "MIT"
    assert set(cfg["thresholds"]) == {"entail", "contradict"}


# --- threshold tuning (T34) ------------------------------------------------------------


def _labelled(split, rid, hallucinated):
    span = {
        "start": ANSWER.index(CLAIM_2),
        "end": ANSWER.index(CLAIM_2) + len(CLAIM_2),
        "type": "NUMERICAL",
    }
    labels = (
        {"response": "hallucinated", "spans": [span]}
        if hallucinated
        else {"response": "faithful", "spans": []}
    )
    answer = ANSWER if hallucinated else CLAIM_1 + "।"
    return detector().detect(record(answer=answer, split=split, labels=labels, rid=rid))


def test_tuning_refuses_anything_but_val():
    with pytest.raises(ValueError, match="val split only"):
        tune_thresholds([_labelled("test", 1, True)])
    with pytest.raises(ValueError, match="val split only"):
        tune_thresholds([_labelled("val", 1, True), _labelled("train", 2, False)])


def test_tuning_finds_thresholds_that_separate_the_classes():
    val = [_labelled("val", i, i % 2 == 0) for i in range(6)]
    th, table = tune_thresholds(val, entail_grid=(0.3, 0.5, 0.9), contradict_grid=(0.5,))
    assert len(table) == 3
    best = max(table, key=lambda r: r["span_f1"] or 0)
    assert best["span_f1"] == 1.0 and th.entail in (0.3, 0.5)
    # re-deciding with the tuned thresholds reproduces those verdicts without new NLI calls
    assert all(redecide(r, th).claims for r in val)


def _as_lang(rec, lang):
    from indichallu.data.schema import Record

    data = rec.model_dump()
    return Record.model_validate({**data, "lang": lang, "id": f"{lang}-{data['id'][3:]}"})


def test_macro_response_objective_averages_over_languages():
    """D-028: M1 tunes on the mean over languages of response F1, not on span F1."""
    from indichallu.eval.detection import response_level_metrics
    from indichallu.eval.fairness import by_language

    hi = [_labelled("val", i, i % 2 == 0) for i in range(4)]
    mr = [_as_lang(_labelled("val", 10 + i, i % 2 == 0), "mr") for i in range(4)]
    grid = dict(entail_grid=(0.3, 0.5, 0.9), contradict_grid=(0.5,))
    th, table = tune_thresholds(hi + mr, objective="macro_response_f1", **grid)
    for row in table:  # every grid point carries the macro score it was ranked by
        decided = [redecide(r, Thresholds(row["entail"], row["contradict"])) for r in hi + mr]
        macro = by_language(decided, response_level_metrics)["macro"]["f1"]
        assert row["macro_response_f1"] == macro
    best = max(r["macro_response_f1"] or 0 for r in table)
    chosen = next(r for r in table if (r["entail"], r["contradict"]) == (th.entail, th.contradict))
    assert chosen["macro_response_f1"] == best


def test_unknown_objective_is_rejected():
    with pytest.raises(ValueError, match="unknown objective"):
        tune_thresholds([_labelled("val", 1, True)], objective="accuracy")


@pytest.mark.slow
def test_worked_example_with_the_real_nli_model():
    """Slide 17 with the real M0 aligner (mDeBERTa, pinned). If the real model disagrees
    with the deck, that is reported as a finding (DECISIONS / PROGRESS), never patched."""
    cfg = load_detection_config("m0")
    out = Detector.from_config(cfg, "hi").detect(record())
    c1, c2 = out.claims
    print({c.text: (c.verdict.value, c.scores.model_dump(), c.type) for c in out.claims})
    assert c1.verdict is Verdict.SUPPORTED
    assert c2.verdict is Verdict.UNSUPPORTED and c2.type is SpanType.NUMERICAL


# --- review fixes on #23 ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "size", "overlap"), [(10, 4, 1), (100, 30, 8), (31, 30, 8), (5, 30, 8)]
)
def test_chunks_cover_every_token_within_budget(n, size, overlap):
    from indichallu.detection.align import chunk_spans

    spans = chunk_spans(n, size, overlap)
    assert spans[0][0] == 0 and spans[-1][1] == n
    assert all(0 < b - a <= size for a, b in spans)
    covered = set()
    for a, b in spans:
        covered |= set(range(a, b))
    assert covered == set(range(n))
    for (_, b1), (a2, _) in zip(spans, spans[1:], strict=False):
        assert b1 - a2 == overlap  # consecutive chunks overlap exactly
    with pytest.raises(ValueError):
        chunk_spans(10, 4, 4)


def test_most_entailing_piece_wins_per_original_pair():
    """D-027: a confident contradiction from one piece never hides an entailing piece."""
    from indichallu.detection.align import reduce_max_entail

    probs = np.array(
        [[0.2, 0.7, 0.1], [0.9, 0.1, 0.0], [0.01, 0.01, 0.98], [0.3, 0.6, 0.1], [0.3, 0.1, 0.6]]
    )
    out = reduce_max_entail(probs, owner=[0, 0, 1, 1, 1], n=2)
    assert out[0].tolist() == [0.9, 0.1, 0.0]
    assert out[1].tolist() == [0.3, 0.6, 0.1]  # first of the tied most-entailing pieces


class _WindowNLI:
    """Entails a claim only from the window that contains it word for word; every other
    window "contradicts" it with high confidence (as mDeBERTa did on the M0 pilot)."""

    def predict(self, pairs):
        return np.array([[0.95, 0.04, 0.01] if h in p else [0.01, 0.01, 0.98] for p, h in pairs])


def test_a_verbatim_window_supports_the_claim_despite_contradicting_windows():
    """Regression for the first GPU pilot run: verbatim faithful answers were CONTRADICTED
    because an unrelated window's contradiction beat the window that states the claim."""
    from indichallu.detection.align import Aligner

    text = " ".join(f"वाक्य {i} में तथ्य {i} है।" for i in range(9))
    passage = RetrievedPassage(passage_id="p1", text=text, score=0.9, rank=1, is_gold=True)
    aligner = Aligner(_WindowNLI(), "hi", window_sentences=3, window_stride=2)
    (row,) = aligner.score(["वाक्य 4 में तथ्य 4 है"], [passage])
    assert row[0].entail == pytest.approx(0.95) and row[0].contradict == pytest.approx(0.01)


def test_window_stride_keeps_adjacent_sentences_together_and_reaches_the_end():
    text = " ".join(f"वाक्य {i} है।" for i in range(8))
    w1 = premise_windows(text, "hi", 3, stride=1)
    w2 = premise_windows(text, "hi", 3, stride=2)
    assert len(w1) == 6 and len(w2) == 4  # starts 0,2,4 + the final window at 5
    assert w2[-1] == w1[-1]  # the last sentences are always covered
    for i in range(7):  # every adjacent pair shares a stride-2 window
        assert any(f"वाक्य {i} है। वाक्य {i + 1} है।" in w for w in w2)
    with pytest.raises(ValueError):
        premise_windows(text, "hi", 3, stride=4)


def test_identical_pairs_are_scored_once():
    nli = OverlapNLI()
    calls = []
    real = nli.predict
    nli.predict = lambda pairs: calls.append(len(pairs)) or real(pairs)
    aligner = Aligner(nli, "hi")
    rec = record()
    aligner.score([CLAIM_1, CLAIM_1], rec.retrieved)
    aligner.score([CLAIM_1], rec.retrieved)
    assert calls == [1]  # one unique (window, claim) pair, scored once


@pytest.mark.parametrize("budget", [1, 2, 5, 40, 63, 64, 400])
def test_any_positive_budget_is_chunked_not_truncated(budget):
    from indichallu.detection.align import premise_chunk_spans

    spans = premise_chunk_spans(500, budget)
    assert spans[0][0] == 0 and spans[-1][1] == 500
    assert all(0 < b - a <= budget for a, b in spans)
    assert all(b1 >= a2 for (_, b1), (a2, _) in zip(spans, spans[1:], strict=False))  # no gaps


def test_load_nli_passes_the_configured_device(monkeypatch):
    """D-026: the NLI model runs on CUDA when available; the config can force a device."""
    from indichallu.detection import detector as det_module

    seen = []
    monkeypatch.setattr(det_module, "HFNLIModel", lambda *a, **kw: seen.append(kw["device"]))
    base = {"model_id": "m", "revision": "r"}
    det_module.load_nli({"nli": base})
    det_module.load_nli({"nli": {**base, "device": "cpu"}})
    assert seen == [None, "cpu"]
