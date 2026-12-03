"""Baseline B2: LettuceDetect v2 (mmBERT-base), zero-shot (PLAN T57, CLAUDE.md §4.2, D-035).

``KRLabsOrg/lettucedect-v2-mmbert-base`` (Apache-2.0, not gated) is a token classifier over
``[CLS] context [SEP] question [SEP] answer [SEP]``: every answer token is labelled supported
(0) or unsupported (1). It was trained on English, code and multilingual PsiloQA prose
(Hindi included), not on our data, so it is run **zero-shot** with its own decision rule
(argmax, i.e. P(unsupported) > 0.5): no threshold is tuned on our val records.

Spans come from the tokenizer's offset mapping on the ORIGINAL answer string, so they are
answer character offsets like every other prediction (CLAUDE.md §2). The response score for
AUROC is the highest P(unsupported) over the answer's tokens.

A prediction is stored as a record whose ``claims`` are the predicted spans (UNSUPPORTED, no
evidence attribution, untyped since B2 emits binary spans) and whose ``response_score`` is
that maximum, so the shared span and response metrics apply unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from indichallu.data.schema import Record


@dataclass(frozen=True)
class TokenProb:
    start: int  # character offsets into the answer
    end: int
    p_unsupported: float


class TokenModel(Protocol):
    def answer_tokens(self, context: str, question: str, answer: str) -> list[TokenProb]:
        """P(unsupported) for every non-empty answer token, with answer offsets."""
        ...


class LettuceModel:
    """The pinned LettuceDetect checkpoint with plain transformers (no extra package).

    The context and the question form the first segment (joined by the tokenizer's separator,
    as in the model card's input format), the answer the second; only the context is
    truncated (``only_first``) to ``max_length``, so the answer is always scored whole.
    """

    def __init__(
        self,
        model_id: str,
        revision: str,
        device: str | None = None,
        max_length: int = 4096,
        build=None,
    ):
        import torch

        from indichallu.detection.align import resolve_device

        self.torch = torch
        self.device = resolve_device(device, torch.cuda.is_available())
        self.max_length = max_length
        self.tokenizer, self.model = (build or _hf_token_model)(model_id, revision, self.device)

    def answer_tokens(self, context: str, question: str, answer: str) -> list[TokenProb]:
        tok = self.tokenizer
        first = f"{context} {tok.sep_token} {question}" if question else context
        enc = tok(
            first,
            answer,
            truncation="only_first",
            max_length=self.max_length,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        with self.torch.no_grad():
            logits = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits[0]
        probs = self.torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist()
        return answer_token_probs(enc.sequence_ids(0), offsets, probs)


def _hf_token_model(model_id: str, revision: str, device: str):
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForTokenClassification.from_pretrained(model_id, revision=revision)
    return tokenizer, model.to(device).eval()


def answer_token_probs(
    sequence_ids: Sequence[int | None], offsets: Sequence[Sequence[int]], probs: Sequence[float]
) -> list[TokenProb]:
    """The answer segment's (sequence id 1) non-special tokens with their probabilities."""
    return [
        TokenProb(int(a), int(b), float(p))
        for sid, (a, b), p in zip(sequence_ids, offsets, probs, strict=True)
        if sid == 1 and a != b
    ]


def spans_of(tokens: Sequence[TokenProb], threshold: float = 0.5) -> list[tuple[int, int]]:
    """Consecutive unsupported tokens (P > threshold) merged into answer spans."""
    spans: list[list[int]] = []
    prev_unsupported = False
    for t in tokens:
        if t.p_unsupported > threshold:
            if prev_unsupported and spans:
                spans[-1][1] = t.end
            else:
                spans.append([t.start, t.end])
            prev_unsupported = True
        else:
            prev_unsupported = False
    return [(s, e) for s, e in spans]


def b2_detect(record: Record, model: TokenModel, threshold: float = 0.5) -> Record:
    """``record`` with B2's predicted spans as UNSUPPORTED claims and its response score."""
    context = "\n\n".join(p.text for p in record.retrieved)
    tokens = model.answer_tokens(context, record.question, record.answer)
    spans = spans_of(tokens, threshold)
    claims = []
    for s, e in spans:
        while s < e and record.answer[s].isspace():  # tokenizers may include a leading space
            s += 1
        if s < e:
            claims.append(
                {"text": record.answer[s:e], "start": s, "end": e, "verdict": "UNSUPPORTED"}
            )
    score = max((t.p_unsupported for t in tokens), default=0.0)
    return Record.model_validate({**record.model_dump(), "claims": claims, "response_score": score})
