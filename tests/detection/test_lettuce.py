"""T57 / D-035: baseline B2 (LettuceDetect v2) with a stand-in tokenizer and model."""

import importlib.util
from pathlib import Path

import pytest

from indichallu.data.schema import Record, Verdict
from indichallu.detection.baselines.lettuce import (
    LettuceModel,
    TokenProb,
    answer_token_probs,
    b2_detect,
    spans_of,
)
from indichallu.detection.detector import load_detection_config
from indichallu.eval.detection import response_prediction
from indichallu.eval.spans import predicted_spans

ANSWER = "भूटान ने 988 दीपक भेंट किए।"


def toks(*marks):
    """TokenProb per whitespace token of ANSWER, P = 0.9 where marked, else 0.1."""
    out, pos = [], 0
    for word, mark in zip(ANSWER.split(" "), marks, strict=True):
        start = ANSWER.index(word, pos)
        out.append(TokenProb(start, start + len(word), 0.9 if mark else 0.1))
        pos = start + len(word)
    return out


class FakeModel:
    def __init__(self, tokens):
        self.tokens = tokens
        self.seen = None

    def answer_tokens(self, context, question, answer):
        self.seen = (context, question, answer)
        return self.tokens


def record():
    return Record.model_validate(
        {
            "id": "hi-q000002-h",
            "lang": "hi",
            "split": "val",
            "source": "injected",
            "question": "कितने दीपक?",
            "retrieved": [
                {
                    "passage_id": f"hi-p{i}",
                    "text": t,
                    "score": 0.9,
                    "rank": i + 1,
                    "is_gold": i == 0,
                }
                for i, t in enumerate(["भूटान ने 1000 दीपक भेंट किए।", "अन्य अनुच्छेद।"])
            ],
            "answer": ANSWER,
            "labels": {
                "response": "hallucinated",
                "spans": [{"start": 9, "end": 12, "type": "NUMERICAL"}],
            },
        }
    )


def test_only_answer_segment_tokens_are_kept():
    seq = [None, 0, 0, None, 1, 1, 1, None]
    offs = [(0, 0), (0, 3), (3, 6), (0, 0), (0, 5), (5, 5), (6, 8), (0, 0)]
    probs = [0.1, 0.9, 0.9, 0.1, 0.2, 0.9, 0.8, 0.1]
    assert answer_token_probs(seq, offs, probs) == [TokenProb(0, 5, 0.2), TokenProb(6, 8, 0.8)]


def test_consecutive_unsupported_tokens_merge_into_spans():
    assert spans_of(toks(0, 0, 1, 1, 0, 0)) == [(9, 17)]
    assert spans_of(toks(1, 0, 1, 0, 0, 0)) == [(0, 5), (9, 12)]
    assert spans_of(toks(0, 0, 0, 0, 0, 0)) == []
    assert spans_of(toks(0, 0, 1, 0, 0, 0), threshold=0.95) == []


def test_b2_records_carry_spans_and_its_own_score():
    model = FakeModel(toks(0, 0, 1, 0, 0, 0))
    out = b2_detect(record(), model)
    assert model.seen[1] == "कितने दीपक?" and "1000" in model.seen[0] and "अन्य" in model.seen[0]
    (c,) = out.claims
    assert c.verdict is Verdict.UNSUPPORTED and c.text == "988" and c.type is None
    assert out.response_score == pytest.approx(0.9)
    assert response_prediction(out) == (True, pytest.approx(0.9))
    assert predicted_spans(out) == [(9, 12)]
    clean = b2_detect(record(), FakeModel(toks(0, 0, 0, 0, 0, 0)))
    assert clean.claims == [] and response_prediction(clean) == (False, pytest.approx(0.1))


def test_a_leading_space_in_a_token_is_not_part_of_the_span():
    out = b2_detect(record(), FakeModel([TokenProb(8, 12, 0.9)]))  # " 988"
    assert [(c.start, c.end, c.text) for c in out.claims] == [(9, 12, "988")]


class FakeEncoding(dict):
    def sequence_ids(self, i):
        return [None, 0, None, 1, 1, None]


class FakeTokenizer:
    sep_token = "[SEP]"

    def __init__(self):
        self.calls = []

    def __call__(self, first, second, **kw):
        import torch

        self.calls.append((first, second, kw))
        return FakeEncoding(
            input_ids=torch.zeros((1, 6), dtype=torch.long),
            attention_mask=torch.ones((1, 6), dtype=torch.long),
            offset_mapping=torch.tensor([[(0, 0), (0, 4), (0, 0), (0, 5), (6, 9), (0, 0)]]),
        )


class FakeModelOut:
    def __init__(self, logits):
        self.logits = logits


class FakeTokenModel:
    def __call__(self, **kw):
        import torch

        # token 4 (answer "988") unsupported, the rest supported
        logits = torch.tensor([[[2.0, -2.0]] * 4 + [[-2.0, 2.0]] + [[2.0, -2.0]]])
        return FakeModelOut(logits)


def test_lettuce_model_reads_the_answer_segment_with_the_card_input_format():
    pytest.importorskip("torch")
    tok = FakeTokenizer()
    m = LettuceModel("m", "r", device="cpu", build=lambda mid, rev, dev: (tok, FakeTokenModel()))
    got = m.answer_tokens("संदर्भ", "प्रश्न?", "भूटान 988")
    (first, second, kw) = tok.calls[0]
    assert first == "संदर्भ [SEP] प्रश्न?" and second == "भूटान 988"
    assert kw["truncation"] == "only_first" and kw["max_length"] == 4096
    assert [(t.start, t.end) for t in got] == [(0, 5), (6, 9)]
    assert got[1].p_unsupported > 0.9 > got[0].p_unsupported


def test_b2_config_is_pinned():
    cfg = load_detection_config("b2_lettuce")["b2"]
    assert cfg["model_id"] == "KRLabsOrg/lettucedect-v2-mmbert-base"
    assert cfg["revision"] == "e4b105921ef7e58340279ebd0b4d24af428ca197"
    assert cfg["threshold"] == 0.5


def test_readme_table_shows_a_zero_shot_system():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("mt", root / "scripts" / "make_tables.py")
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    block = {
        "response": {"pooled": {"f1": 0.5, "precision": 0.6, "recall": 0.4}},
        "spans": {"pooled": {"span_f1": 0.3}},
        "spans_by_type": {},
    }
    assert mt._block({"zero_shot": block}) is block
    assert mt._block({"cross_validated": block, "zero_shot": {}}) is block
