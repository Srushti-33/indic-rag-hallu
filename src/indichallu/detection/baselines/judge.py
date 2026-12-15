"""Baseline B3: an open LLM as judge, zero-shot (PLAN T58, CLAUDE.md §4.2, DECISIONS D-048).

The judge (``configs/generation/b3_gemma.yaml``) reads the retrieved passages, the question
and the answer in their own language, under an English instruction fixed before any
evaluation (``configs/detection/b3_judge_prompt.txt``), and replies::

    VERDICT: YES|NO
    SPANS:
    <each unsupported part, copied from the answer>

The reply is made to start with ``VERDICT:`` (an assistant prefix), so the first generated
token is the verdict and its probability gives the response score for AUROC:
P(YES) / (P(YES) + P(NO)). The verdict decides the response; nothing is tuned on our data.

Spans are located in the ORIGINAL answer string (CLAUDE.md §2): an exact match first, else
the same words with any whitespace between them. A line that matches nowhere is counted as
unlocated. A YES verdict with no located span becomes one UNSUPPORTED claim over the whole
answer: the judge said the answer is unsupported but not where, and the span metrics charge
it for that. Spans after a NO verdict are ignored.

Like B2, a prediction is a record whose ``claims`` are the predicted spans (UNSUPPORTED, no
evidence attribution, untyped) with the judge's ``response_score``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from indichallu.data.schema import Record
from indichallu.generation.prompts import format_passages

_FIELD = re.compile(r"{(passages|question|answer)}")
_VERDICT = re.compile(r"^\W*verdict\W*\s*(yes|no)\b", re.IGNORECASE)
_SPANS = re.compile(r"^\W*spans\W*?:", re.IGNORECASE)
_BULLET = re.compile(r"^(?:[-*•]\s+)")
_QUOTES = "\"'“”‘’`«»"


def load_prompt(path: Path) -> str:
    template = path.read_text("utf-8")
    for name in ("{passages}", "{question}", "{answer}"):
        if template.count(name) != 1:
            raise ValueError(f"{path}: the judge prompt must contain {name} exactly once")
    return template


def judge_prompt(template: str, record: Record) -> str:
    """The template filled in one pass, so inserted text is never rescanned for fields."""
    values = {
        "passages": format_passages(record.retrieved),
        "question": record.question.strip(),
        "answer": record.answer,
    }
    return _FIELD.sub(lambda m: values[m.group(1)], template)


@dataclass(frozen=True)
class Verdict:
    hallucinated: bool | None  # None: no verdict could be read
    span_texts: tuple[str, ...]


def parse_reply(raw: str) -> Verdict:
    """The verdict line and the span lines after ``SPANS:`` (bullets and quotes stripped;
    numbers are kept, since a span may start with one)."""
    hallucinated, spans, in_spans = None, [], False
    for line in raw.splitlines():
        if hallucinated is None and (m := _VERDICT.match(line)):
            hallucinated = m.group(1).lower() == "yes"
            line = line[m.end() :]  # "VERDICT: YES SPANS: x" keeps its spans
            if not _SPANS.match(line):
                continue
        if _SPANS.match(line):
            in_spans = True
            line = line.split(":", 1)[1].lstrip("* ")  # "**SPANS:** x" leaves "** x"
        if in_spans:
            text = _BULLET.sub("", line.strip()).strip().strip(_QUOTES).strip()
            if text:
                spans.append(text)
    return Verdict(hallucinated, tuple(spans))


def locate(answer: str, text: str, taken: Sequence[tuple[int, int]] = ()) -> tuple[int, int] | None:
    """``text`` in ``answer``: the first exact match not overlapping ``taken``, else the
    same words with any whitespace between them."""

    def free(a: int, b: int) -> bool:
        return all(b <= s or a >= e for s, e in taken)

    start = answer.find(text)
    while start != -1:
        if free(start, start + len(text)):
            return start, start + len(text)
        start = answer.find(text, start + 1)
    words = text.split()
    if not words:
        return None
    pattern = re.compile(r"\s+".join(re.escape(w) for w in words))
    m = pattern.search(answer)
    while m is not None:  # not finditer: it would skip a free match overlapping a taken one
        if free(m.start(), m.end()):
            return m.start(), m.end()
        m = pattern.search(answer, m.start() + 1)
    return None


@dataclass
class B3Stats:
    records: int = 0
    no_verdict: int = 0  # verdict read from the first-token probabilities instead
    unlocated_lines: int = 0
    whole_answer: int = 0  # YES with no located span
    length_stops: int = 0  # replies cut at max_new_tokens
    low_mass: int = 0  # P(YES) + P(NO) < 0.5 at the first token: the score says little
    examples: list[dict] = field(default_factory=list)  # a few unlocated lines, for the log


def response_score(probs: dict[str, float] | None, hallucinated: bool) -> float:
    """P(YES) / (P(YES) + P(NO)) from the first generated token, else the verdict as 0/1."""
    if probs:
        yes, no = probs.get("YES", 0.0), probs.get("NO", 0.0)
        if yes + no > 0:
            return yes / (yes + no)
    return 1.0 if hallucinated else 0.0


def b3_detect(record: Record, generate, template: str, stats: B3Stats) -> Record:
    """``record`` with the judge's spans as UNSUPPORTED claims and its response score.
    ``generate(prompt)`` returns ``(Generation, from_cache)`` (a cached
    :class:`~indichallu.generation.generate.Generator`)."""
    gen, _ = generate(judge_prompt(template, record))
    stats.records += 1
    if gen.extra.get("finish_reason") == "length":
        stats.length_stops += 1
    verdict = parse_reply(gen.raw)
    probs = gen.extra.get("first_token_probs")
    if probs is not None and probs.get("YES", 0.0) + probs.get("NO", 0.0) < 0.5:
        stats.low_mass += 1
    hallucinated = verdict.hallucinated
    if hallucinated is None:
        stats.no_verdict += 1
        hallucinated = bool(probs) and probs.get("YES", 0.0) > probs.get("NO", 0.0)
    spans: list[tuple[int, int]] = []
    if hallucinated:
        for text in verdict.span_texts:
            found = locate(record.answer, text, spans)
            if found is None:
                stats.unlocated_lines += 1
                if len(stats.examples) < 20:
                    stats.examples.append({"id": record.id, "line": text})
            else:
                spans.append(found)
        if not spans:
            stats.whole_answer += 1
            spans = [(0, len(record.answer))]
    claims = []
    for s, e in sorted(spans):
        while s < e and record.answer[s].isspace():
            s += 1
        while e > s and record.answer[e - 1].isspace():
            e -= 1
        if s < e:
            claims.append(
                {"text": record.answer[s:e], "start": s, "end": e, "verdict": "UNSUPPORTED"}
            )
    score = response_score(probs, hallucinated)
    return Record.model_validate({**record.model_dump(), "claims": claims, "response_score": score})
