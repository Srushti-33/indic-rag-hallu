"""T48 / D-030: the typed verifiers fused with NLI (contribution C2)."""

import numpy as np
import pytest
from pydantic import ValidationError

from indichallu.data.schema import (
    Claim,
    PassageScores,
    Record,
    SpanType,
    TypedChecks,
    TypedSpan,
    Verdict,
)
from indichallu.detection.aggregate import Thresholds, decide
from indichallu.detection.detector import Detector, load_detection_config
from indichallu.detection.tune import redecide
from indichallu.detection.typed.fuse import check_claim
from indichallu.eval.detection import claim_score, response_prediction
from indichallu.eval.spans import predicted_spans
from indichallu.text.sentseg import tokens


def record(answer, passages):
    return Record.model_validate(
        {
            "id": "hi-q000001",
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": "आवेदक की आयु कितनी होनी चाहिए?",
            "retrieved": [
                {
                    "passage_id": f"hi-p{i}",
                    "text": t,
                    "score": 0.9,
                    "rank": i + 1,
                    "is_gold": i == 0,
                }
                for i, t in enumerate(passages)
            ],
            "answer": answer,
        }
    )


class EntailAll:
    """NLI that entails everything: the M0 failure the typed verifiers exist for."""

    def predict(self, pairs):
        return np.array([[0.9, 0.05, 0.05] for _ in pairs])


class OverlapOnly:
    """Entailment = share of hypothesis tokens in the premise; never a contradiction."""

    def predict(self, pairs):
        out = []
        for premise, hyp in pairs:
            h = [t.text for t in tokens(hyp)]
            p = {t.text for t in tokens(premise)}
            e = sum(t in p for t in h) / max(len(h), 1)
            out.append([e, 1 - e, 0.0])
        return np.array(out)


def spans_text(answer, spans):
    return [(answer[s.start : s.end], s.type, s.verifier) for s in spans]


# --- check_claim ------------------------------------------------------------------------


def test_a_changed_number_is_a_numerical_span_in_answer_offsets():
    answer = "यह योजना है और आवेदक की आयु 21 वर्ष होनी चाहिए"
    start = answer.index("आवेदक")
    claim = answer[start:]
    r = check_claim(claim, start, ["आवेदक की आयु 18 वर्ष होनी चाहिए।"], "hi")
    assert r.checks == TypedChecks(numeric="mismatch", temporal=None)
    assert spans_text(answer, r.spans) == [("21", SpanType.NUMERICAL, "numeric")]


def test_numbers_inside_a_date_are_left_to_the_temporal_verifier():
    # 20 is not in the evidence, but the year 1947 supports the 20th century
    r = check_claim("यह 20वीं सदी में हुआ", 0, ["यह सन् 1947 में हुआ"], "hi")
    assert r.checks == TypedChecks(numeric=None, temporal="match") and not r.spans
    # a swapped month: one TEMPORAL span on the month; 10 and 1857 are not numeric spans
    claim = "10 मई 1857 को विद्रोह हुआ"
    r = check_claim(claim, 0, ["10 जून 1857 को विद्रोह हुआ"], "hi")
    assert r.checks == TypedChecks(numeric=None, temporal="mismatch")
    assert spans_text(claim, r.spans) == [("मई", SpanType.TEMPORAL, "temporal")]


def test_a_number_outside_any_date_is_still_checked_next_to_a_date():
    claim = "सन् 1857 में 300 सैनिक थे"
    r = check_claim(claim, 0, ["सन् 1857 में 200 सैनिक थे"], "hi")
    assert r.checks == TypedChecks(numeric="mismatch", temporal="match")
    assert spans_text(claim, r.spans) == [("300", SpanType.NUMERICAL, "numeric")]


def test_verifiers_can_be_chosen_and_unknown_ones_are_refused():
    claim = "10 मई 1857 को 300 सैनिक थे"
    r = check_claim(claim, 0, ["10 जून 1857 को 200 सैनिक थे"], "hi", verifiers=("numeric",))
    assert r.checks.temporal is None
    assert {s.verifier for s in r.spans} == {"numeric"}  # every number checked, dates too
    with pytest.raises(ValueError, match="unknown typed verifiers"):
        check_claim(claim, 0, [], "hi", verifiers=("entity",))


# --- decide: the fusion rule ------------------------------------------------------------


def scores(entail, contradict=0.05):
    return [
        PassageScores(
            passage_id="hi-p0",
            entail=entail,
            neutral=1 - entail - contradict,
            contradict=contradict,
        )
    ]


TEXT = "आयु 21 वर्ष"
SPAN = TypedSpan(start=4, end=6, type=SpanType.NUMERICAL, verifier="numeric")
CHECKS = TypedChecks(numeric="mismatch")


def test_a_typed_mismatch_overrides_entailment():
    th = Thresholds(0.5, 0.5)
    assert decide(TEXT, 0, len(TEXT), scores(0.9), th).verdict is Verdict.SUPPORTED
    c = decide(TEXT, 0, len(TEXT), scores(0.9), th, CHECKS, [SPAN])
    assert c.verdict is Verdict.UNSUPPORTED and c.type is SpanType.NUMERICAL
    assert c.best_passage_id == "hi-p0" and c.typed_spans == [SPAN]


def test_a_typed_mismatch_keeps_a_contradiction_and_names_its_type():
    c = decide(TEXT, 0, len(TEXT), scores(0.1, 0.8), Thresholds(0.5, 0.5), CHECKS, [SPAN])
    assert c.verdict is Verdict.CONTRADICTED and c.type is SpanType.NUMERICAL


def test_typed_matches_alone_change_nothing():
    c = decide(TEXT, 0, len(TEXT), scores(0.9), Thresholds(0.5, 0.5), TypedChecks(numeric="match"))
    assert c.verdict is Verdict.SUPPORTED and c.typed_checks.numeric == "match"


def test_the_schema_keeps_typed_spans_consistent():
    base = {"text": TEXT, "start": 0, "end": len(TEXT), "best_passage_id": "hi-p0"}
    with pytest.raises(ValidationError, match="cannot be SUPPORTED"):
        Claim(**base, verdict="SUPPORTED", typed_checks=CHECKS, typed_spans=[SPAN])
    outside = TypedSpan(start=20, end=22, type=SpanType.NUMERICAL, verifier="numeric")
    with pytest.raises(ValidationError, match="outside its claim"):
        Claim(**base, verdict="UNSUPPORTED", typed_checks=CHECKS, typed_spans=[outside])
    with pytest.raises(ValidationError, match="needs typed_checks.numeric"):
        Claim(**base, verdict="UNSUPPORTED", typed_spans=[SPAN])


# --- the detector -----------------------------------------------------------------------

PASSAGE = "आवेदक की आयु 18 वर्ष होनी चाहिए।"
ANSWER = "आवेदक की आयु 21 वर्ष होनी चाहिए।"


def test_the_detector_catches_a_number_that_nli_entails():
    rec = record(answer=ANSWER, passages=(PASSAGE,))
    plain = Detector(EntailAll(), "hi", Thresholds(0.5, 0.5)).detect(rec)
    assert [c.verdict for c in plain.claims] == [Verdict.SUPPORTED]
    fused = Detector(EntailAll(), "hi", Thresholds(0.5, 0.5), typed=("numeric", "temporal"))
    out = fused.detect(rec)
    (c,) = out.claims
    assert c.verdict is Verdict.UNSUPPORTED and c.type is SpanType.NUMERICAL
    assert [ANSWER[s:e] for s, e in predicted_spans(out)] == ["21"]  # token-level, not the claim
    assert predicted_spans(out, SpanType.TEMPORAL) == []
    assert claim_score(c) == 1.0 and response_prediction(out) == (True, 1.0)


def test_the_window_scope_is_stricter_than_all_evidence():
    """The value 21 occurs in the passage, but not in the window that matches the claim."""
    passage = PASSAGE + " यह नियम पुराना है। इसमें कई शर्तें हैं। राज्य में कुल 21 जिले हैं।"
    rec = record(answer=ANSWER, passages=(passage,))

    def run(scope):
        det = Detector(
            OverlapOnly(),
            "hi",
            Thresholds(0.5, 0.5),
            window_sentences=1,
            typed=("numeric",),
            typed_scope=scope,
        )
        return det.detect(rec).claims[0]

    assert run("window").typed_checks.numeric == "mismatch"
    assert run("passage").typed_checks.numeric == "match"
    assert run("all").typed_checks.numeric == "match"
    with pytest.raises(ValueError, match="typed_scope"):
        Detector(EntailAll(), "hi", Thresholds(), typed_scope="sentence")


def test_threshold_tuning_keeps_the_typed_result():
    det = Detector(EntailAll(), "hi", Thresholds(0.5, 0.5), typed=("numeric",))
    out = det.detect(record(answer=ANSWER, passages=(PASSAGE,)))
    for th in (Thresholds(0.05, 0.05), Thresholds(0.95, 0.95)):
        (c,) = redecide(out, th).claims
        assert c.verdict is not Verdict.SUPPORTED and len(c.typed_spans) == 1


def test_the_m1_config_turns_the_typed_verifiers_on_and_m0_does_not():
    m0, m1 = load_detection_config("m0"), load_detection_config("m1")
    assert "typed" not in m0
    assert m1["typed"] == {"verifiers": ["numeric", "temporal"], "scope": "all"}  # D-033
    assert {k: v for k, v in m1.items() if k != "typed"} == m0  # same NLI, same thresholds
    det = Detector.from_config(m1, "hi", nli=EntailAll())
    assert det.typed == ("numeric", "temporal") and det.typed_scope == "all"
    assert Detector.from_config(m0, "hi", nli=EntailAll()).typed == ()


def test_the_worked_example_with_typed_verifiers():
    """Slide 17: the age clause is UNSUPPORTED/NUMERICAL, now with the span on the age."""
    passage = "…योजना के लाभ राज्य सरकार द्वारा दिए जाते हैं।"
    answer = "यह योजना राज्य सरकार द्वारा चलाई जाती है और आवेदक की आयु 21 वर्ष होनी चाहिए।"
    det = Detector(OverlapOnly(), "hi", Thresholds(0.5, 0.5), typed=("numeric", "temporal"))
    out = det.detect(record(answer=answer, passages=(passage,)))
    age = [c for c in out.claims if "आयु" in c.text]
    assert len(age) == 1 and age[0].verdict is Verdict.UNSUPPORTED
    assert age[0].type is SpanType.NUMERICAL
    clause = answer.index("आवेदक"), answer.index("चाहिए") + len("चाहिए")
    (s,) = age[0].typed_spans
    assert answer[s.start : s.end] == "21" and clause[0] <= s.start < s.end <= clause[1]


# --- the evidence is exactly what NLI scored (Codex on #38) -----------------------------


class SentenceChunkNLI:
    """Splits each premise at the danda, like HFNLIModel's token chunks for long windows,
    and keeps the most entailing chunk."""

    def predict_with_pieces(self, pairs):
        rows, pieces = [], []
        for premise, hyp in pairs:
            chunks = [c.strip() + "।" for c in premise.split("।") if c.strip()]
            h = [t.text for t in tokens(hyp)]

            def share(c, h=h):
                p = {t.text for t in tokens(c)}
                return sum(t in p for t in h) / max(len(h), 1)

            best = max(chunks, key=share)  # first on ties
            rows.append([0.9, 0.05, 0.05])  # entails anyway (the M0 failure)
            pieces.append(best)
        return np.array(rows), pieces

    def predict(self, pairs):
        return self.predict_with_pieces(pairs)[0]


def test_a_value_outside_the_scored_chunk_does_not_rescue_the_claim():
    passage = "आवेदक की आयु 18 वर्ष होनी चाहिए। राज्य में कुल 21 जिले हैं।"  # one window
    rec = record(answer=ANSWER, passages=(passage,))
    det = Detector(SentenceChunkNLI(), "hi", Thresholds(0.5, 0.5), typed=("numeric",))
    (c,) = det.detect(rec).claims
    assert c.typed_checks.numeric == "mismatch" and c.verdict is Verdict.UNSUPPORTED
    # a model without chunks: the whole window is the evidence, and 21 is in it
    whole = Detector(EntailAll(), "hi", Thresholds(0.5, 0.5), typed=("numeric",))
    assert whole.detect(rec).claims[0].typed_checks.numeric == "match"


class _Enc(dict):
    def to(self, device):
        return self


class _Tok:
    """Whitespace tokenizer with the slice of the HF tokenizer API that HFNLIModel uses."""

    def __init__(self):
        self.vocab: list[str] = []

    def _ids(self, text):
        out = []
        for w in text.split():
            if w not in self.vocab:
                self.vocab.append(w)
            out.append(self.vocab.index(w))
        return out

    def __call__(self, a, b=None, **kw):
        if b is None:
            return {"input_ids": self._ids(a)}
        return _Enc(pairs=list(zip(a, b, strict=True)))

    def num_special_tokens_to_add(self, pair=True):
        return 3

    def decode(self, ids):
        return " ".join(self.vocab[i] for i in ids)


class _Model:
    def __init__(self, torch):
        self.torch = torch

    def __call__(self, pairs):
        rows = []
        for premise, hyp in pairs:
            inside = all(w in premise.split() for w in hyp.split())
            rows.append([4.0, 0.0, 0.0] if inside else [0.0, 4.0, 0.0])

        class Out:
            logits = self.torch.tensor(rows)

        return Out()


def test_hf_model_reports_the_token_chunk_it_scored():
    torch = pytest.importorskip("torch")
    from indichallu.detection.align import HFNLIModel

    m = object.__new__(HFNLIModel)  # no download: a stand-in tokenizer and model
    m.torch, m.tokenizer, m.model = torch, _Tok(), _Model(torch)
    m.order, m.max_length, m.batch_size, m.device = [0, 1, 2], 8, 4, "cpu"
    probs, pieces = m.predict_with_pieces([("d e f a b c", "a b"), ("a b", "a b")])
    assert pieces == ["a b c", "a b"]  # budget 3 tokens: chunks "d e f" and "a b c"
    assert probs[0, 0] > 0.9 and np.allclose(
        probs, m.predict([("d e f a b c", "a b"), ("a b", "a b")])
    )
