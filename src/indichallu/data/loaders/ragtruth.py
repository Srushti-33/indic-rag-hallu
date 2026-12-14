"""RAGTruth (Niu et al., ACL 2024; ParticleMedia/RAGTruth, MIT), the English source of
translated RAGTruth (PLAN T61, DECISIONS D-047).

``response.jsonl`` holds the responses with their hallucinated spans (character offsets into
the response) and ``source_info.jsonl`` the inputs they were generated from. For the QA task
an input is an MS MARCO question and its passages, written in one string as
``"passage 1:…\\n\\npassage 2:…"``; :func:`split_passages` separates them.

Span labels map to a ``relation``: "Evident Conflict" / "Subtle Conflict" -> ``conflict``
(contradicts the passages), "Evident Baseless Info" / "Subtle Baseless Info" -> ``baseless``
(says what the passages do not). Spans RAGTruth marks ``implicit_true`` (true in the world
but not in the passages) are kept: the contract is faithfulness to the evidence, not truth.
Overlapping spans are merged; the merged span is a ``conflict`` if any part was one.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

RELATIONS = {
    "Evident Conflict": "conflict",
    "Subtle Conflict": "conflict",
    "Evident Baseless Info": "baseless",
    "Subtle Baseless Info": "baseless",
}
_PASSAGE = re.compile(r"(?:^|\n\n)passage \d+:")


@dataclass(frozen=True)
class RTSpan:
    start: int
    end: int
    relation: str  # "conflict" | "baseless"


@dataclass(frozen=True)
class RTResponse:
    response_id: str
    source_id: str
    split: str  # RAGTruth's: "train" | "test"
    quality: str  # "good" | "incorrect_refusal" | "truncated"
    model: str
    question: str
    passages: tuple[str, ...]
    response: str
    spans: tuple[RTSpan, ...]  # sorted, non-overlapping


def split_passages(text: str) -> tuple[str, ...]:
    """``"passage 1:A\\n\\npassage 2:B\\n\\n"`` -> ``("A", "B")``; empty passages dropped."""
    parts = _PASSAGE.split(text)
    if parts and parts[0].strip():
        raise ValueError(f"text before the first 'passage N:' marker: {parts[0][:60]!r}")
    return tuple(p.strip() for p in parts[1:] if p.strip())


def merge_spans(spans: list[RTSpan]) -> tuple[RTSpan, ...]:
    """Overlapping spans become one; a merged span is a conflict if any part was one."""
    out: list[RTSpan] = []
    for s in sorted(spans, key=lambda s: (s.start, s.end)):
        if out and s.start < out[-1].end:
            last = out[-1]
            relation = "conflict" if "conflict" in (last.relation, s.relation) else "baseless"
            out[-1] = RTSpan(last.start, max(last.end, s.end), relation)
        else:
            out.append(s)
    return tuple(out)


def _spans(row: dict) -> tuple[RTSpan, ...]:
    text = row["response"]
    spans = []
    for label in row["labels"]:
        start, end = label["start"], label["end"]
        if not (0 <= start < end <= len(text)) or text[start:end] != label["text"]:
            raise ValueError(f"response {row['id']}: span {start}-{end} does not match its text")
        spans.append(RTSpan(start, end, RELATIONS[label["label_type"]]))
    return merge_spans(spans)


def load_ragtruth(response_path: Path, source_path: Path, task: str = "QA") -> list[RTResponse]:
    """The responses of one ``task``, sorted by numeric response id."""
    sources = {}
    for line in Path(source_path).read_text("utf-8").split("\n"):
        if line.strip():
            row = json.loads(line)
            sources[row["source_id"]] = row
    out = []
    for line in Path(response_path).read_text("utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        source = sources[row["source_id"]]
        if source["task_type"] != task:
            continue
        info = source["source_info"]
        out.append(
            RTResponse(
                response_id=str(row["id"]),
                source_id=str(row["source_id"]),
                split=row["split"],
                quality=row["quality"],
                model=row["model"],
                question=info["question"],
                passages=split_passages(info["passages"]),
                response=row["response"],
                spans=_spans(row),
            )
        )
    return sorted(out, key=lambda r: int(r.response_id))
