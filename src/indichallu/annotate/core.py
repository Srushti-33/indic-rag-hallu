"""T67 annotation tool, the logic: blind items, span offsets, validation and storage.

The Gradio app (``annotate/app.py``) only calls into this module, so everything here is
tested without a browser. Rules come from ``docs/annotation_guidelines.md`` (D-049):

* **Blind.** An item shows the question, the passages the generator saw ([1]-[k], in rank
  order) and the answer: never the detector's claims or scores, the gold-passage flag,
  the generator, or any existing labels (§2).
* **Offsets** are Python ``str`` indices (code points) into the ORIGINAL answer, as in
  ``data/schema.py`` (D-008). A browser reports a selection in UTF-16 code units on text
  whose line breaks became ``\\n``; :func:`from_browser` maps it back and checks the text.
* **Whole words** (§4): a span is widened to whole words, then edge punctuation, quotes
  and spaces are trimmed. A vowel sign, virama, nukta or ZWJ/ZWNJ never ends a word, and
  ``,``/``.`` between digits stay inside a number ("8,000", "1.5").
* **Storage** is append-only JSONL, one line per save; the last line for an item wins, so
  the history stays for adjudication. A flagged item (§8) needs a note and may have no
  labels.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from indichallu.data.schema import GoldSpan, Labels, Record, ResponseLabel, SpanType

REPO_ROOT = Path(__file__).resolve().parents[3]
GUIDELINES = REPO_ROOT / "docs" / "annotation_guidelines.md"

RELATIONS = ("conflict", "baseless")
ANNOTATOR_PATTERN = r"^[A-Za-z0-9_-]{1,32}$"
_JOINERS = {"\u200c", "\u200d"}  # ZWNJ, ZWJ: inside a word in Indic scripts
_NUMBER_INNER = {",", "."}  # "8,000", "1.5": inside a number when digits are on both sides
_WORD_INNER = {"'", "\u2019"}  # "don't": inside a word when letters are on both sides


def guidelines_version(path: Path = GUIDELINES) -> str:
    """The guidelines version an annotation was made under, e.g. ``"0.1"``, read from the
    status line of the guidelines file so the tool cannot drift from it."""
    text = path.read_text(encoding="utf-8")
    m = re.search(r"^\*\*Status:[^\n]*?\bv(\d+\.\d+)\b", text, flags=re.MULTILINE)
    if not m:
        raise ValueError(f"{path}: no 'Status: ... vX.Y' line")
    return m.group(1)


def check_annotator(name: str) -> str:
    """A pseudonym such as ``a1``: letters, digits, ``_`` and ``-`` only. It names the
    output file, so it can never be a path."""
    if not re.fullmatch(ANNOTATOR_PATTERN, name):
        raise ValueError(f"annotator {name!r}: use a short pseudonym such as a1 (A-Z, 0-9, _ -)")
    return name


def answer_hash(answer: str) -> str:
    """Ties stored offsets to the exact answer text they index."""
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()


def passages_hash(passages: tuple[str, ...]) -> str:
    """Hash the exact passage texts in rank order."""
    payload = json.dumps(passages, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --- blind items -----------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """What an annotator sees: nothing that hints at a label (guidelines §2)."""

    id: str
    lang: str
    question: str
    passages: tuple[str, ...]  # rank order: passage [i] is passages[i - 1]
    answer: str
    sample_id: str | None = None


def blind_item(record: Record) -> Item:
    ordered = sorted(record.retrieved, key=lambda p: p.rank)
    return Item(
        id=record.id,
        lang=record.lang,
        question=record.question,
        passages=tuple(p.text for p in ordered),
        answer=record.answer,
        sample_id=record.sample_id,
    )


def load_items(path: str | Path) -> tuple[list[Item], dict[str, Record]]:
    """Items to label, in file order, and the full records by id (for export only)."""
    from indichallu.data.schema import read_jsonl

    records = list(read_jsonl(path))
    ids = [r.id for r in records]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"{path}: duplicate record ids {dupes[:5]}")
    if not records:
        raise ValueError(f"{path}: no records")
    return [blind_item(r) for r in records], {r.id: r for r in records}


# --- offsets ---------------------------------------------------------------------------


def _browser_view(answer: str) -> tuple[str, list[int]]:
    """The answer as a browser textarea holds it (CRLF and CR become LF), and for each of
    its code points the index of the original code point it came from."""
    view, origin = [], []
    i = 0
    while i < len(answer):
        if answer[i] == "\r":
            view.append("\n")
            origin.append(i)
            i += 2 if answer[i + 1 : i + 2] == "\n" else 1
            continue
        view.append(answer[i])
        origin.append(i)
        i += 1
    return "".join(view), origin


def _utf16_to_index(text: str, unit: int) -> int:
    """Code-point index of a UTF-16 offset into ``text``; it must not split a pair."""
    units = 0
    for i, ch in enumerate(text):
        if units == unit:
            return i
        units += 2 if ord(ch) > 0xFFFF else 1
        if units > unit:
            raise ValueError(f"UTF-16 offset {unit} splits a character")
    if units == unit:
        return len(text)
    raise ValueError(f"UTF-16 offset {unit} is past the end of the answer")


def from_browser(answer: str, start: int, end: int, selected: str) -> tuple[int, int]:
    """Map a browser selection ``[start, end)`` (UTF-16 units on the textarea's text) to
    code-point offsets into the original ``answer``, checking that the text matches."""
    if not 0 <= start < end:
        raise ValueError("select some text in the answer first")
    view, origin = _browser_view(answer)
    s, e = _utf16_to_index(view, start), _utf16_to_index(view, end)
    if view[s:e] != selected:
        raise ValueError("the selection does not match the answer; reload the item")
    return _to_answer(answer, origin, s, e)


def _to_answer(answer: str, origin: list[int], s: int, e: int) -> tuple[int, int]:
    """Offsets in the original answer of the browser-view range ``[s, e)``."""
    last = origin[e - 1]
    # a line break that was CRLF in the answer covers both characters
    return origin[s], last + (2 if answer[last : last + 2] == "\r\n" else 1)


def find_text(answer: str, text: str, occurrence: int = 1) -> tuple[int, int]:
    """Offsets of the ``occurrence``-th (1-based) match of ``text``: the keyboard way to
    mark a span when a mouse selection is awkward. Line breaks match as the annotator
    sees them (``\\n``), also where the answer has CRLF."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if not text:
        raise ValueError("type the text to find")
    view, origin = _browser_view(answer)
    starts, i = [], view.find(text)
    while i != -1:
        starts.append(i)
        i = view.find(text, i + 1)
    if not starts:
        raise ValueError("that text is not in the answer")
    if not 1 <= occurrence <= len(starts):
        raise ValueError(
            f"the text occurs {len(starts)} time(s); occurrence must be 1-{len(starts)}"
        )
    s = starts[occurrence - 1]
    return _to_answer(answer, origin, s, s + len(text))


def _in_word(text: str, i: int) -> bool:
    """Is ``text[i]`` part of a word (letter, digit, combining mark, ZWJ/ZWNJ, a
    separator between two digits, or an apostrophe between two letters)? Anything else,
    ``_`` included, is trimmed from a span's edges."""
    ch = text[i]
    if ch.isalnum() or unicodedata.category(ch).startswith("M") or ch in _JOINERS:
        return True
    if not 0 < i < len(text) - 1:
        return False
    before, after = text[i - 1], text[i + 1]
    if ch in _NUMBER_INNER:
        return before.isdigit() and after.isdigit()
    return ch in _WORD_INNER and before.isalpha() and after.isalpha()


def snap(answer: str, start: int, end: int) -> tuple[int, int]:
    """Widen ``[start, end)`` to whole words, then trim non-word characters (spaces,
    punctuation, quotes, danda) at both edges (guidelines §4)."""
    if not 0 <= start < end <= len(answer):
        raise ValueError(f"span [{start}, {end}) is empty or outside the answer")
    while start > 0 and _in_word(answer, start) and _in_word(answer, start - 1):
        start -= 1
    while end < len(answer) and _in_word(answer, end - 1) and _in_word(answer, end):
        end += 1
    while start < end and not _in_word(answer, start):
        start += 1
    while end > start and not _in_word(answer, end - 1):
        end -= 1
    if start == end:
        raise ValueError("the selection has no word in it")
    return start, end


# --- annotations -----------------------------------------------------------------------


class Annotation(BaseModel):
    """One save of one item by one annotator."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    # a pseudonym ("a1"), never a name: the file is shared for adjudication
    annotator: str = Field(pattern=ANNOTATOR_PATTERN)
    answer_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sample_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    passages_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    labels: Labels | None = None
    flagged: bool = False
    note: str = ""
    guidelines: str = Field(pattern=r"^\d+\.\d+$")
    saved_at: str

    @model_validator(mode="after")
    def _complete(self) -> Annotation:
        if self.flagged and not self.note.strip():
            raise ValueError("a flagged item needs a note saying why (guidelines §8)")
        if not self.flagged and self.labels is None:
            raise ValueError("choose a response label, or flag the item with a note")
        if self.labels is not None:
            for s in self.labels.spans:
                if s.relation is None:
                    raise ValueError("every span needs a relation: conflict or baseless")
        return self


def check_against(ann: Annotation, item: Item) -> None:
    """Validate the annotation's sample, answer, passages and spans."""
    if ann.item_id != item.id:
        raise ValueError(f"annotation is for {ann.item_id!r}, not {item.id!r}")
    if ann.sample_id != item.sample_id:
        raise ValueError(f"{item.id}: annotation sample ID mismatch")
    if ann.answer_sha256 != answer_hash(item.answer):
        raise ValueError(f"{item.id}: the answer changed since it was annotated")
    if ann.passages_sha256 != passages_hash(item.passages):
        raise ValueError(f"{item.id}: passages changed or annotation is missing a passage hash")
    for s in ann.labels.spans if ann.labels else []:
        if s.end > len(item.answer):
            raise ValueError(f"{item.id}: span [{s.start}, {s.end}) is past the answer")
        if snap(item.answer, s.start, s.end) != (s.start, s.end):
            raise ValueError(f"{item.id}: span [{s.start}, {s.end}) is not whole words")


def make_annotation(
    item: Item,
    annotator: str,
    response: ResponseLabel | str | None,
    spans: list[dict],
    flagged: bool = False,
    note: str = "",
    guidelines: str | None = None,
    now: datetime | None = None,
) -> Annotation:
    """Build and check an annotation from the app's state; raises ``ValueError`` with a
    message an annotator can act on."""
    try:
        labels = None
        if response:
            labels = Labels(
                response=ResponseLabel(response),
                spans=[GoldSpan(**s) for s in sorted(spans, key=lambda s: s["start"])],
            )
        elif spans:
            # never drop marked spans silently, also not on a flag-only save
            raise ValueError("choose a response label, or remove the spans before flagging")
        ann = Annotation(
            item_id=item.id,
            annotator=annotator,
            answer_sha256=answer_hash(item.answer),
            sample_id=item.sample_id,
            passages_sha256=passages_hash(item.passages),
            labels=labels,
            flagged=flagged,
            note=note.strip(),
            guidelines=guidelines or guidelines_version(),
            saved_at=(now or datetime.now(UTC)).isoformat(timespec="seconds"),
        )
    except ValidationError as err:
        raise ValueError("; ".join(_plain(e) for e in err.errors())) from None
    check_against(ann, item)
    return ann


def _plain(error: dict) -> str:
    msg = str(error.get("msg", error))
    return msg.removeprefix("Value error, ")


def new_span(
    item: Item,
    spans: list[dict],
    start: int,
    end: int,
    type_: SpanType | str | None,
    relation: Literal["conflict", "baseless"] | str | None,
) -> list[dict]:
    """``spans`` plus one snapped span; refuses an overlap or a missing choice."""
    if relation not in RELATIONS:
        raise ValueError("choose the relation: conflict or baseless (guidelines §6)")
    s, e = snap(item.answer, start, end)
    for o in spans:
        if s < o["end"] and o["start"] < e:
            raise ValueError(
                f"overlaps the span «{item.answer[o['start'] : o['end']]}»: "
                "mark touching errors as two adjacent spans (guidelines §4)"
            )
    span = {"start": s, "end": e, "type": SpanType(type_) if type_ else None, "relation": relation}
    return sorted([*spans, span], key=lambda x: x["start"])


# --- storage ---------------------------------------------------------------------------


class Store:
    """Append-only JSONL of one annotator's saves; the latest save per item counts."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.latest: dict[str, Annotation] = {}
        if not self.path.exists():
            return
        data = self.path.read_bytes()
        if data and not data.endswith(b"\n"):
            data = self._repair_tail(data)
        # split at LF only: a note may hold U+2028, U+2029 or U+0085, which json writes
        # literally and str.splitlines() would split on
        for n, line in enumerate(data.decode("utf-8").split("\n"), 1):
            if line.strip():
                try:
                    ann = Annotation.model_validate_json(line)
                except ValidationError as err:
                    raise ValueError(f"{self.path}:{n}: {err}") from None
                self.latest[ann.item_id] = ann

    def _repair_tail(self, data: bytes) -> bytes:
        """A last line without its newline was cut off by a crash mid-save, or is complete
        but unterminated. A complete one gets its newline; a cut one is moved to
        ``<file>.torn`` (kept as bytes, never deleted: the cut may split a character) and
        the file is truncated to the earlier saves, so one interrupted save cannot lock the
        annotator out. A bad line elsewhere still raises."""
        cut = data.rfind(b"\n") + 1
        head, tail = data[:cut], data[cut:]
        try:
            Annotation.model_validate_json(tail.decode("utf-8"))
        except (UnicodeDecodeError, ValidationError):
            torn = self.path.with_name(self.path.name + ".torn")
            with torn.open("ab") as f:
                f.write(tail + b"\n")
            self.path.write_bytes(head)
            print(f"warning: {self.path}: an interrupted last save was moved to {torn}")
            return head
        self.path.write_bytes(data + b"\n")
        return data + b"\n"

    def save(self, ann: Annotation) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(ann.model_dump(mode="json"), ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.latest[ann.item_id] = ann

    def done(self) -> set[str]:
        return set(self.latest)


def first_open(items: list[Item], done: set[str]) -> int:
    """Where to resume: the first item without a save, or the last item if all are done."""
    return next((i for i, it in enumerate(items) if it.id not in done), len(items) - 1)


def labelled_records(
    records: dict[str, Record], annotations: dict[str, Annotation]
) -> list[Record]:
    """Records with the annotator's labels, for agreement and the gold set (T70). The
    detector's predictions are dropped; flagged items without labels are left out."""
    out = []
    for item_id, ann in annotations.items():
        rec = records[item_id]
        check_against(ann, blind_item(rec))
        if ann.labels is None:
            continue
        out.append(
            rec.model_copy(
                update={"labels": ann.labels, "claims": [], "refusal": None, "response_score": None}
            )
        )
    return out
