"""Where two annotators of the same items differ, as a sheet to discuss (T66 pilot, T70).

:func:`differences` names every difference between two labelled copies of one answer, in the
terms of the guidelines: response label, a part only one of them marked, span extent, error
type, relation. :func:`comparison_markdown` writes the sheet: one section per item they
differ on, flagged or wrote a note on (a note can ask about an unclear rule although both
labels agree), with both labelings, the passages, and empty lines for the cause and
the rule to change (guidelines §10).
"""

from __future__ import annotations

from collections import Counter

from indichallu.annotate.core import Annotation
from indichallu.annotate.spotcheck import _literal_block
from indichallu.data.schema import GoldSpan, Record

CAUSES = "rule unclear / rule missing / slip / evidence read differently"


def _quote(text: str) -> str:
    """Answer text inside a Markdown line: one line, and no backtick can end the code span."""
    return "`" + " ".join(text.split()).replace("`", "'") + "`"


def _span(answer: str, s: GoldSpan) -> str:
    kind = s.type.value if s.type else "no type"
    return f"{_quote(answer[s.start : s.end])} [{s.start}, {s.end}) {kind}, {s.relation}"


def differences(a: Record, b: Record) -> list[tuple[str, str]]:
    """``(kind, description)`` of every difference; empty when the labels are the same.
    Kinds: label, only one, extent, type, relation."""
    out: list[tuple[str, str]] = []
    la, lb = a.labels, b.labels
    if la.response is not lb.response:
        out.append(("label", f"A says {la.response.value}, B says {lb.response.value}"))
    answer = a.answer
    for x in la.spans:
        overlapping = [y for y in lb.spans if x.start < y.end and y.start < x.end]
        if not overlapping:
            out.append(("only one", f"only A marks {_span(answer, x)}"))
        for y in overlapping:
            if (x.start, x.end) != (y.start, y.end):
                out.append(
                    (
                        "extent",
                        f"A marks {_quote(answer[x.start : x.end])}, "
                        f"B marks {_quote(answer[y.start : y.end])}",
                    )
                )
            for name in ("type", "relation"):
                va, vb = getattr(x, name), getattr(y, name)
                if va != vb:
                    va, vb = (getattr(v, "value", v) or "none" for v in (va, vb))
                    out.append((name, f"{_quote(answer[x.start : x.end])}: A {va}, B {vb}"))
    for y in lb.spans:
        if not any(x.start < y.end and y.start < x.end for x in la.spans):
            out.append(("only one", f"only B marks {_span(answer, y)}"))
    return out


def _labels(name: str, record: Record | None, ann: Annotation) -> list[str]:
    if record is None:
        out = [f"- **{name}**: no label"]
    else:
        out = [f"- **{name}**: {record.labels.response.value}"]
        out += [f"  - {_span(record.answer, s)}" for s in record.labels.spans]
    if ann.flagged:
        out.append("  - flagged")
    if ann.note:
        out.append(f"  - note: {_quote(ann.note)}")
    return out


def comparison_markdown(
    items: dict[str, Record],
    labelled: tuple[dict[str, Record], dict[str, Record]],
    saves: tuple[dict[str, Annotation], dict[str, Annotation]],
    names: tuple[str, str],
    adjudication: bool = False,
) -> tuple[str, dict]:
    """The sheet, and the counts it opens with. The pilot's is for the two annotators to talk
    about; with ``adjudication`` it is for the third person who decides alone (D-079)."""
    sections, kinds = [], Counter()
    counts = {"items": len(items), "labelled_by_both": 0, "same_labels": 0, "to_discuss": 0}
    unfinished = [i for i in items if any(i not in s for s in saves)]
    for item_id, item in items.items():
        if item_id in unfinished:
            continue
        a, b = (side.get(item_id) for side in labelled)
        ann = tuple(s[item_id] for s in saves)
        diff = differences(a, b) if a and b else [("no label", "only one or neither gave a label")]
        if a and b:
            counts["labelled_by_both"] += 1
            counts["same_labels"] += not diff
        reasons = {k for k, _ in diff}
        reasons |= {"flagged"} if any(x.flagged for x in ann) else set()
        reasons |= {"note"} if any(x.note.strip() for x in ann) else set()
        if not reasons:
            continue
        counts["to_discuss"] += 1
        kinds.update(reasons)
        sections += [f"## {item_id}", "", "**Question:**", "", *_literal_block(item.question), ""]
        sections += ["**Answer:**", "", *_literal_block(item.answer), ""]
        for letter, name, rec, an in zip("AB", names, (a, b), ann, strict=True):
            sections += _labels(f"{letter} ({name})", rec, an)
        sections += ["", "**Differences:**", ""]
        sections += [f"- {k}: {text}" for k, text in diff] or ["- none (see the notes)"]
        sections += [""]
        if not adjudication:
            sections += [f"**Cause** ({CAUSES}):", "", "**Agreed label and rule to change:**", ""]
        sections += ["<details><summary>Passages</summary>", ""]
        for n, p in enumerate(item.retrieved, start=1):
            sections += [f"[{n}]", "", *_literal_block(p.text), ""]
        sections += ["</details>", ""]
    counts["items_with"] = dict(sorted(kinds.items()))
    counts["not_saved_by_both"] = unfinished
    purpose = (
        "Go through the items together; write the cause and the agreed label under each one. "
        "Agreement on a pilot is never a reported result (guidelines §10)."
    )
    if adjudication:
        purpose = (
            "For the third person who gives the final label (D-079), not for the two annotators. "
            "Decide from the passages and the guidelines; neither labeling has to be right. Save "
            "the label with the annotation tool, not here."
        )
    head = [
        f"# Comparison of {names[0]} (A) and {names[1]} (B)",
        "",
        f"_Private: annotator data. {purpose}_",
        "",
        f"- Items: {counts['items']}; labelled by both: {counts['labelled_by_both']}; "
        f"same labels and spans: {counts['same_labels']}; "
        f"to {'decide' if adjudication else 'discuss'}: {counts['to_discuss']}",
        "- Why (an item can have several reasons): "
        + (", ".join(f"{k} {n}" for k, n in counts["items_with"].items()) or "none"),
    ]
    if unfinished:
        head.append(f"- **Not saved by both yet:** {', '.join(unfinished)}")
    return "\n".join([*head, "", *sections]) + "\n", counts
