"""Aggregation and span attribution -> SUPPORTED / UNSUPPORTED / CONTRADICTED (slides 16-17).

For each claim, over its scores against every retrieved passage:

* **SUPPORTED** if the highest entailment >= ``entail`` threshold; the evidence is that
  passage;
* else **CONTRADICTED** if the highest contradiction >= ``contradict`` threshold; the
  evidence is the contradicting passage;
* else **UNSUPPORTED**; ``best_passage_id`` points at the closest (most entailing)
  passage, for reference.

Thresholds come from config (tuned on VAL only, never test). With the typed verifiers
(C2, T48) a typed mismatch overrides entailment and names the error type; otherwise the
error type of a non-supported claim is the M0 heuristic :func:`guess_type`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from indichallu.data.schema import (
    Claim,
    NLIScores,
    PassageScores,
    SpanType,
    TypedChecks,
    TypedSpan,
    Verdict,
)
from indichallu.text.numerals import to_ascii_digits

HINDI_MONTHS = (
    "जनवरी",
    "फरवरी",
    "फ़रवरी",
    "मार्च",
    "अप्रैल",
    "मई",
    "जून",
    "जुलाई",
    "अगस्त",
    "सितंबर",
    "सितम्बर",
    "अक्टूबर",
    "अक्तूबर",
    "नवंबर",
    "नवम्बर",
    "दिसंबर",
    "दिसम्बर",
)
TEMPORAL_WORDS = HINDI_MONTHS + ("सदी", "शताब्दी", "ईस्वी", "ई.पू.", "सन्", "सन")
YEAR = re.compile(r"(?<!\d)(1[0-9]{3}|20[0-9]{2})(?!\d)")
DIGIT = re.compile(r"\d")


@dataclass(frozen=True)
class Thresholds:
    entail: float = 0.5
    contradict: float = 0.5
    # evidence-overlap guard (T65, D-038): a claim whose overlap is below this cannot be
    # SUPPORTED; 0 turns the guard off. Not tuned on the NLI grid (tune.tune_thresholds
    # carries it through unchanged).
    overlap: float = 0.0

    def __post_init__(self) -> None:
        for name in ("entail", "contradict", "overlap"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} threshold must be in [0, 1]")


def guess_type(text: str) -> SpanType | None:
    """M0 heuristic: years, months and era words -> TEMPORAL; other digits -> NUMERICAL;
    otherwise unknown (ENTITY/LOCATION need NER: typed verifiers in M1)."""
    ascii_text = to_ascii_digits(text).text
    if YEAR.search(ascii_text) or any(w in text for w in TEMPORAL_WORDS):
        return SpanType.TEMPORAL
    if DIGIT.search(ascii_text):
        return SpanType.NUMERICAL
    return None


def decide(
    text: str,
    start: int,
    end: int,
    scores: Sequence[PassageScores],
    th: Thresholds,
    typed_checks: TypedChecks | None = None,
    typed_spans: Sequence[TypedSpan] = (),
    overlap: float | None = None,
) -> Claim:
    """The claim's verdict from its NLI scores, fused with the typed verifiers (T48) and the
    evidence-overlap guard (T65).

    A typed mismatch (``typed_spans``: values the claim's evidence, per ``typed.scope``,
    does not support) overrides NLI entailment: the claim is UNSUPPORTED, not SUPPORTED.
    It does not turn CONTRADICTED into UNSUPPORTED. Whenever there is a typed mismatch the
    claim's error type is the type of its first mismatch (the verifier that found it), and
    the mismatches, not the whole claim, are its predicted spans (:mod:`eval.spans`).
    Likewise a claim whose evidence ``overlap`` (:mod:`detection.overlap`) is below
    ``th.overlap`` is UNSUPPORTED instead of SUPPORTED; its span stays the whole claim.
    The typed results and the overlap do not depend on the thresholds, so
    :func:`tune.redecide` passes them back in unchanged.
    """
    if not scores:
        raise ValueError("a claim needs scores against at least one passage")
    by_entail = max(scores, key=lambda s: s.entail)
    by_contra = max(scores, key=lambda s: s.contradict)
    if by_entail.entail >= th.entail:
        verdict, best = Verdict.SUPPORTED, by_entail
    elif by_contra.contradict >= th.contradict:
        verdict, best = Verdict.CONTRADICTED, by_contra
    else:
        verdict, best = Verdict.UNSUPPORTED, by_entail
    if typed_spans and verdict is Verdict.SUPPORTED:
        verdict = Verdict.UNSUPPORTED  # best stays the most entailing passage
    if overlap is None and th.overlap > 0:  # the guard is on but was never scored
        raise ValueError("an overlap threshold needs the claim's evidence overlap (T65)")
    if overlap is not None and overlap < th.overlap and verdict is Verdict.SUPPORTED:
        verdict = Verdict.UNSUPPORTED  # off-topic evidence (D-038)
    if verdict is Verdict.SUPPORTED:
        error_type = None
    elif typed_spans:
        error_type = typed_spans[0].type
    else:
        error_type = guess_type(text)
    return Claim(
        text=text,
        start=start,
        end=end,
        verdict=verdict,
        best_passage_id=best.passage_id,
        scores=NLIScores(entail=best.entail, neutral=best.neutral, contradict=best.contradict),
        passage_scores=list(scores),
        typed_checks=typed_checks or TypedChecks(),
        typed_spans=list(typed_spans),
        type=error_type,
        evidence_overlap=overlap,
    )
