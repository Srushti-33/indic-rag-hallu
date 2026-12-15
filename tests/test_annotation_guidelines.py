"""T66 / D-049: the worked examples in the annotation guidelines are consistent.

Annotators copy these examples, so each span must occur in its answer on word boundaries,
the response label must agree with the spans, and types and relations must be valid.
"""

import re
from collections import Counter
from pathlib import Path

import pytest

from indichallu.data.schema import ResponseLabel, SpanType

GUIDE = Path(__file__).resolve().parents[1] / "docs" / "annotation_guidelines.md"
ROW = re.compile(
    r"^\| (?P<id>[HMS]\d+) \| (?P<answer>[^|]+) \| (?P<label>\w+) \| (?P<spans>[^|]+) \|"
)
SPAN = re.compile(r'"(?P<text>[^"]+)" \((?P<type>[^,]+), (?P<relation>\w+)\)')
ENTRY = r'"[^"]+" \([^,]+, \w+\)'
SPAN_CELL = re.compile(rf"{ENTRY}(?:; {ENTRY})*")
TYPES = {t.value for t in SpanType} | {"*none*"}
BEFORE = " \"'“‘(["  # a span starts a word: after a space, an opening quote or a bracket
AFTER = " ,।.?!;:)]\"'”’"  # whole words, no final punctuation


def examples():
    return [
        m.groupdict() for line in GUIDE.read_text("utf-8").splitlines() if (m := ROW.match(line))
    ]


def test_there_are_hindi_marathi_and_slide_17_examples():
    ids = [e["id"] for e in examples()]
    assert len(ids) == len(set(ids))
    assert sum(i.startswith("H") for i in ids) >= 10 and sum(i.startswith("M") for i in ids) >= 5
    assert "S17" in ids


@pytest.mark.parametrize("ex", examples(), ids=lambda e: e["id"])
def test_each_example_is_consistent(ex):
    answer = ex["answer"].strip()
    cell = ex["spans"].strip()
    assert ex["label"] in {label.value for label in ResponseLabel}
    # The cell is either a dash or nothing but span entries, so a typo cannot hide a span.
    assert (cell == "—") == (ex["label"] != "hallucinated")
    if cell == "—":
        return
    assert SPAN_CELL.fullmatch(cell), f"malformed span cell: {cell!r}"
    spans = list(SPAN.finditer(cell))
    listed = Counter(s["text"] for s in spans)
    for text, n in listed.items():
        # Every occurrence of a wrong value is a span (§4), so list it as often as it occurs.
        assert answer.count(text) == n, f"{text!r}: listed {n}x, occurs {answer.count(text)}x"
        for m in re.finditer(re.escape(text), answer):
            assert m.start() == 0 or answer[m.start() - 1] in BEFORE  # starts a word
            assert m.end() == len(answer) or answer[m.end()] in AFTER
    for s in spans:
        assert s["type"] in TYPES and s["relation"] in {"conflict", "baseless"}
