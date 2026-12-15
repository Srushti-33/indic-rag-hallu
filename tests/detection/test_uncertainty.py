"""T59 / D-031: baseline B4 (max token entropy and CCP) with stand-in models."""

import math
import re

import numpy as np
import pytest

from indichallu.data.schema import Record, Verdict
from indichallu.detection.baselines.uncertainty import (
    B4Stats,
    TeacherForcer,
    TokenInfo,
    candidate_thresholds,
    claim_scores,
    claim_tokens,
    combine_nli,
    cross_validated,
    decide,
    token_ccp_log,
    tune_threshold,
)
from indichallu.detection.detector import load_detection_config
from indichallu.generation.generate import load_generator_config

L = math.log
ANSWER = "दाम 8000 है।"
TOKENS = [
    TokenInfo(0, 3, 0.1, (("दाम", L(0.9)), ("मूल्य", L(0.05)), ("भाव", L(0.05)))),
    TokenInfo(
        3, 8, 0.6, ((" 8000", L(0.5)), (" 6000", L(0.3)), ("8000", L(0.1)), ("\ufffd", L(0.1)))
    ),
    TokenInfo(8, 11, 0.2, ((" है", L(0.99)), (" था", L(0.01)))),
    TokenInfo(11, 12, 0.9, (("।", L(0.9)), (".", L(0.1)))),
]


class FakeNLI:
    """Entailment unless the two texts hold different numbers (then contradiction)."""

    def __init__(self):
        self.calls = []

    def predict(self, pairs):
        self.calls.append(list(pairs))
        rows = []
        for a, b in pairs:
            same = re.findall(r"\d+", a) == re.findall(r"\d+", b)
            rows.append([0.8, 0.1, 0.1] if same else [0.1, 0.1, 0.8])
        return np.array(rows)


def test_claim_tokens_are_those_overlapping_the_claim():
    assert claim_tokens(TOKENS, 0, 11) == [0, 1, 2]
    assert claim_tokens(TOKENS, 4, 6) == [1]
    assert claim_tokens(TOKENS, 0, 12) == [0, 1, 2, 3]


def test_combined_nli_follows_lm_polygraph():
    assert combine_nli("contra", "contra") == "contra"
    assert combine_nli("neutral", "contra") == "contra"
    assert combine_nli("contra", "entail") == "neutral"
    assert combine_nli("neutral", "neutral") == "neutral"


def test_token_ccp_is_entailing_mass_over_entailing_and_contradicting_mass():
    alts = [("a", L(0.5)), ("b", L(0.3)), ("c", L(0.1)), ("d", L(0.1))]
    got = token_ccp_log(alts, ["entail", "contra", "entail", "neutral"])
    assert got == pytest.approx(L(0.6 / 0.9))
    assert token_ccp_log(alts, ["entail", "neutral", "neutral", "neutral"]) == pytest.approx(0)


def test_claim_scores_ccp_and_entropy_by_hand():
    nli, stats = FakeNLI(), B4Stats()
    a, b = claim_scores(ANSWER, [(0, 11), (0, 12)], TOKENS, nli.predict, stats)
    # token " 8000": " 6000" contradicts, "8000" is the same word (no NLI), "\ufffd" is
    # left out; CCP = (0.5 + 0.1) / (0.5 + 0.1 + 0.3); every other token's CCP is 1
    assert a["ccp"] == pytest.approx(1 - 0.6 / 0.9)
    assert b["ccp"] == pytest.approx(1 - 0.6 / 0.9)  # "।" has no letter: skipped
    assert a["max_token_entropy"] == pytest.approx(0.6)
    assert b["max_token_entropy"] == pytest.approx(0.9)
    # both claims start at 0, so their prefixes and pairs coincide and are scored once
    assert stats.nli_pairs == 8 and len(nli.calls) == 1 and len(set(nli.calls[0])) == 8
    assert ("दाम 8000", "दाम 6000") in nli.calls[0] and ("दाम 6000", "दाम 8000") in nli.calls[0]
    assert stats.skipped_tokens == 1 and stats.tokens == 7 and stats.claims == 2


def test_the_ccp_texts_start_at_the_claims_first_token():
    nli = FakeNLI()
    claim_scores(ANSWER, [(4, 11)], TOKENS, nli.predict)
    # the first token " 8000" begins one character before the claim: every text starts
    # there, so the original and the alternatives carry the same whole tokens
    assert (" 8000", " 6000") in nli.calls[0]
    assert (" 8000 है", " 8000 था") in nli.calls[0]


def test_a_claim_without_tokens_scores_zero_and_is_counted():
    stats = B4Stats()
    (s,) = claim_scores(ANSWER, [(20, 25)], TOKENS, FakeNLI().predict, stats)
    assert s == {"max_token_entropy": 0.0, "ccp": 0.0} and stats.empty_claims == 1


def record(rid, hallucinated, split="val"):
    answer = "दाम 8000 है।"
    return Record.model_validate(
        {
            "id": rid,
            "lang": "hi",
            "split": split,
            "source": "injected",
            "question": "दाम क्या है?",
            "retrieved": [
                {
                    "passage_id": f"p-{rid}",
                    "text": "दाम 6000 है।",
                    "score": 0.9,
                    "rank": 1,
                    "is_gold": True,
                }
            ],
            "answer": answer,
            "labels": {
                "response": "hallucinated" if hallucinated else "faithful",
                "spans": [{"start": 0, "end": 11, "type": "NUMERICAL"}] if hallucinated else [],
            },
        }
    )


def scored_claims(ccp):
    return [{"text": "दाम 8000 है", "start": 0, "end": 11, "ccp": ccp, "max_token_entropy": 0.5}]


def test_decide_flags_claims_at_or_above_the_threshold():
    r = record("hi-1", True)
    out = decide(r, scored_claims(0.4), "ccp", 0.4)
    (c,) = out.claims
    assert c.verdict is Verdict.UNSUPPORTED and c.type is None and (c.start, c.end) == (0, 11)
    assert out.response_score == pytest.approx(0.4)
    assert decide(r, scored_claims(0.39), "ccp", 0.4).claims == []
    assert decide(r, [], "ccp", 0.4).response_score == 0.0


def test_candidate_thresholds_are_quantiles_of_the_scores():
    assert candidate_thresholds([0.0, 1.0], n=3) == [0.25, 0.5, 0.75]
    assert candidate_thresholds([0.2, 0.2, 0.2]) == [0.2]
    with pytest.raises(ValueError):
        candidate_thresholds([])


def test_tuning_separates_the_classes_and_refuses_test_records():
    records = [record(f"hi-{i}", i % 2 == 0) for i in range(8)]
    scored = {r.id: scored_claims(0.8 if i % 2 == 0 else 0.1) for i, r in enumerate(records)}
    th, grid = tune_threshold(records, scored, "ccp", "macro_response_f1")
    assert 0.1 < th <= 0.8 and grid
    decided = [decide(r, scored[r.id], "ccp", th) for r in records]
    assert [bool(d.claims) for d in decided] == [i % 2 == 0 for i in range(8)]
    with pytest.raises(ValueError, match="val split only"):
        tune_threshold([record("hi-t", True, split="test")], scored, "ccp", "macro_response_f1")
    _, small = tune_threshold(records, scored, "ccp", "macro_response_f1", grid=3)
    assert len(small) <= 3
    with pytest.raises(ValueError, match="unknown objective"):
        tune_threshold(records, scored, "ccp", "accuracy")


def test_cross_validation_decides_each_record_once_with_other_folds_thresholds():
    records = [record(f"hi-{i}", i % 2 == 0) for i in range(10)]
    scored = {r.id: scored_claims(0.8 if i % 2 == 0 else 0.1) for i, r in enumerate(records)}
    fold = lambda r, k: int(r.id.split("-")[1]) % k  # noqa: E731
    out, folds = cross_validated(records, scored, "ccp", "macro_response_f1", 5, fold)
    assert [r.id for r in out] == [r.id for r in records]
    assert [f["fold"] for f in folds] == list(range(5))
    assert sum(f["n_held_out"] for f in folds) == 10


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        if text.startswith("CHAT:"):
            return {"input_ids": [1, 2, 3]}
        assert text == "ab" and return_offsets_mapping
        return {"input_ids": [5, 6], "offset_mapping": [(0, 1), (1, 2)]}

    def decode(self, ids):
        assert ids[0] < len(self), "a padding row was decoded"
        return f"t{ids[0]}"

    def __len__(self):
        return self.size

    size = 8


class FakeLM:
    def __init__(self, logits):
        self.logits, self.device, self.seen = logits, "cpu", None

    def __call__(self, input_ids, logits_to_keep):
        import torch

        self.seen = (input_ids.tolist(), logits_to_keep)
        return type("Out", (), {"logits": torch.tensor([self.logits])})()


class FakeBackend:
    def __init__(self, logits):
        self.tokenizer, self.model = FakeTokenizer(), FakeLM(logits)

    def chat_text(self, prompt):
        return "CHAT:" + prompt


def test_teacher_forcing_reads_the_distribution_before_each_answer_token():
    v = 8
    uniform = [0.0] * v
    peaked = [0.0] * v
    peaked[6], peaked[2] = 10.0, 9.0
    last = [0.0] * v  # predicts the token after the answer: not used
    backend = FakeBackend([uniform, peaked, last])
    toks = TeacherForcer(backend, k=3).tokens("प्रश्न", "ab")
    assert backend.model.seen == ([[1, 2, 3, 5, 6]], 3)
    first, second = toks
    assert (first.start, first.end, second.start, second.end) == (0, 1, 1, 2)
    assert first.entropy == pytest.approx(1.0)  # uniform: the maximum, ln |V| / ln |V|
    assert second.entropy < 0.5
    assert first.alternatives[0] == ("t5", pytest.approx(math.log(1 / v)))
    assert second.alternatives[0][0] == "t6" and second.alternatives[1][0] == "t2"
    assert len(second.alternatives) == 3 and "t6" not in [a for a, _ in second.alternatives[1:]]


def test_padding_rows_of_a_wider_output_layer_are_never_alternatives():
    v = 8
    peaked = [0.0] * v
    peaked[7], peaked[6] = 20.0, 10.0  # id 7 is a padding row: the tokenizer has 7 tokens
    backend = FakeBackend([peaked, [0.0] * v, [0.0] * v])
    backend.tokenizer.size = 7
    first, _ = TeacherForcer(backend, k=3).tokens("q", "ab")
    assert [a for a, _ in first.alternatives] == ["t5", "t6", first.alternatives[2][0]]
    assert first.alternatives[2][0] != "t7"


def test_teacher_forcing_refuses_non_finite_logits():
    bad = [[float("nan")] * 4, [0.0] * 4]
    backend = FakeBackend(bad)
    backend.tokenizer = type(
        "T",
        (FakeTokenizer,),
        {
            "__call__": lambda self, text, **kw: (
                {"input_ids": [1]}
                if text.startswith("CHAT:")
                else {"input_ids": [2], "offset_mapping": [(0, 1)]}
            )
        },
    )()
    with pytest.raises(FloatingPointError):
        TeacherForcer(backend).tokens("q", "a")


def test_b4_configs_point_at_the_m0_generator_weights():
    cfg = load_detection_config("b4_uncertainty")["b4"]
    gen = load_generator_config(cfg["generator"])
    m0 = load_generator_config("m0")
    assert gen.backend == "hf_transformers" and gen.model == m0.hf_source
    assert gen.hf_revision == m0.hf_revision and gen.context_passages == m0.context_passages
    assert cfg["alternatives"] == 10 and cfg["threshold_grid"] == 19 and gen.quantization is None
