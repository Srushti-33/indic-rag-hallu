"""Run the typed verifiers on one claim and turn their mismatches into spans (T48, D-030).

The evidence is chosen by the detector (``typed.scope`` in the detection config). By
default it is the **best-matching window**: the most entailing window of the most
entailing passage, the same text that NLI would call the claim's support. Checking a value
against all retrieved evidence was too lenient (D-030: 12 changed values also occurred
elsewhere in the three passages).

Each mismatch is typed by the verifier that found it: TEMPORAL for a date field, NUMERICAL
for a number. A number inside a date mention of the claim ("15 अगस्त 1947", "20वीं सदी")
is the temporal verifier's to judge, so the numeric verifier skips it; otherwise "20वीं
सदी" against evidence "1947 में" would be a numeric mismatch although the year supports
the century.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from indichallu.data.schema import SpanType, TypedChecks, TypedSpan
from indichallu.detection.typed.entity import NERModel, NERSpan, check_entities
from indichallu.detection.typed.numeric import check_numbers
from indichallu.detection.typed.temporal import check_dates, extract_dates

VERIFIERS = ("numeric", "temporal", "entity")
MODEL_FREE = ("numeric", "temporal")  # the entity check also needs a NER model (T49)


@dataclass(frozen=True)
class TypedResult:
    checks: TypedChecks
    spans: tuple[TypedSpan, ...]


def _result(matched: Sequence, mismatched: Sequence) -> str | None:
    if mismatched:
        return "mismatch"
    return "match" if matched else None


def check_claim(
    claim: str,
    start: int,
    evidence: Sequence[str],
    lang: str,
    verifiers: Sequence[str] = MODEL_FREE,
    names: Sequence[NERSpan] | None = None,
    ner: NERModel | None = None,
) -> TypedResult:
    """Typed checks of ``claim`` (which starts at ``start`` in the answer) against
    ``evidence``; the spans are in answer offsets, in order. The ``entity`` verifier needs the
    claim's ``names`` (NER spans in claim offsets) or a ``ner`` model to find them."""
    unknown = set(verifiers) - set(VERIFIERS)
    if unknown:
        raise ValueError(f"unknown typed verifiers {sorted(unknown)}; expected {VERIFIERS}")
    spans: list[TypedSpan] = []
    temporal = numeric = None
    dates: list[tuple[int, int]] = []
    if "temporal" in verifiers:
        tc = check_dates(claim, evidence, lang)
        temporal = tc.result
        dates = [(m.start, m.end) for m in extract_dates(claim, lang)]
        spans += [
            TypedSpan(
                start=start + m.start,
                end=start + m.end,
                type=SpanType.TEMPORAL,
                verifier="temporal",
            )
            for m in tc.mismatched
        ]
    if "numeric" in verifiers:
        nc = check_numbers(claim, evidence, lang)

        def outside_dates(m) -> bool:
            return not any(s < m.end and m.start < e for s, e in dates)

        matched = [m for m in nc.matched if outside_dates(m)]
        mismatched = [m for m in nc.mismatched if outside_dates(m)]
        numeric = _result(matched, mismatched)
        spans += [
            TypedSpan(
                start=start + m.start,
                end=start + m.end,
                type=SpanType.NUMERICAL,
                verifier="numeric",
            )
            for m in mismatched
        ]
    entity = None
    if "entity" in verifiers:
        if names is None and ner is None:
            raise ValueError("the entity verifier needs the claim's names or a NER model")
        found = names if names is not None else ner.predict([claim])[0]
        # a name inside a date ("मई" tagged as a place) is the temporal verifier's
        found = [n for n in found if not any(s < n.end and n.start < e for s, e in dates)]
        ec = check_entities(claim, evidence, names=found)
        entity = ec.result
        spans += [
            TypedSpan(start=start + n.start, end=start + n.end, type=n.type, verifier="entity")
            for n in ec.mismatched
        ]
    spans.sort(key=lambda s: (s.start, s.end))
    return TypedResult(TypedChecks(numeric=numeric, temporal=temporal, entity=entity), tuple(spans))
