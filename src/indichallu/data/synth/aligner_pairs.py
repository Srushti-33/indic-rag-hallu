"""Premise-hypothesis pairs for fine-tuning the claim-evidence aligner (PLAN T63, C3;
DECISIONS D-053).

The aligner scores a claim against windows of up to three consecutive sentences of a
retrieved passage (:func:`indichallu.detection.align.premise_windows`). The pairs here are
built the same way, so training looks like inference. Three sources:

* **IndicXNLI** (:func:`xnli_pairs`): MNLI/XNLI translated into each language. General NLI,
  sampled with the same number of pairs per label.
* **IndicQA passages** (:func:`indicqa_pairs`): for every sentence of a passage into which a
  TEMPORAL or NUMERICAL error can be injected (:func:`indichallu.data.synth.inject.inject`):

  - the sentence against a window that contains it: ``entailment``;
  - the injected sentence against the same window: ``contradiction``;
  - the sentence against a window that does not contain it: ``neutral``. Half of the time
    (seeded) a window of the same passage ("near-topic"), otherwise a window of a passage
    from another split group ("off-topic", the T65 finding: an off-the-shelf model entailed
    claims from passages that never mention them). Groups are the split's own
    (:func:`indichallu.data.split.group_key`): IndicQA's titles are empty, so each passage
    is its own group.

* **Translated RAGTruth** (:func:`ragtruth_pairs`, T61): every sentence of a response
  against the window of its passages that shares the most tokens with it. A sentence that
  overlaps a ``conflict`` span is ``contradiction``, one that overlaps only ``baseless``
  spans is ``neutral``, and one with no span is ``entailment``.

Known noise, recorded in D-053: a near-topic window can restate the sentence (Wikipedia
repeats itself), and RAGTruth's best-overlap window is a heuristic; neither is checked
by hand. IndicQA entailments are verbatim copies, so they are easy; the paraphrase comes
from IndicXNLI and RAGTruth.

Each pair keeps its split, and a ``group`` (passage, response or premise) that never
crosses splits (:func:`check_groups`). Pairs are built from raw text; the trainer applies
the aligner's normalisation, as inference does.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from indichallu.data.loaders.indicqa import IndicQA
from indichallu.data.schema import Record, SpanType, Split
from indichallu.data.split import SplitAssignment, group_key
from indichallu.data.synth.inject import inject
from indichallu.detection.align import window_ranges
from indichallu.text.normalize import normalize
from indichallu.text.sentseg import sentences, tokens

LABELS = ("entailment", "neutral", "contradiction")
XNLI_LABELS = {0: "entailment", 1: "neutral", 2: "contradiction"}  # IndicXNLI dataset card
SOURCES = ("indicxnli", "indicqa", "ragtruth")


@dataclass(frozen=True)
class NLIPair:
    premise: str
    hypothesis: str
    label: str  # one of LABELS
    lang: str
    split: str  # "train" or "val"
    source: str  # one of SOURCES
    kind: str  # how the pair was made, e.g. "copy", "injected-NUMERICAL", "off-topic"
    group: str  # passage, response or premise id; never in two splits

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"unknown label {self.label!r}")
        if self.source not in SOURCES:
            raise ValueError(f"unknown source {self.source!r}")
        if not self.premise.strip() or not self.hypothesis.strip():
            raise ValueError("empty premise or hypothesis")


# --- IndicXNLI ---------------------------------------------------------------------------


def load_xnli(path: str | Path) -> list[dict]:
    """The rows of one IndicXNLI file: ``{"<split>": [{premise, hypothesis, label}, ...]}``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or len(raw) != 1:
        raise ValueError(f"{path}: expected one top-level split key, got {list(raw)[:5]}")
    (rows,) = raw.values()
    return rows


def xnli_pairs(
    rows: Sequence[Mapping],
    lang: str,
    split: Split,
    per_label: int | None,
    seed: int,
) -> tuple[list[NLIPair], Counter]:
    """Up to ``per_label`` pairs of each label (all of them when None), chosen with a seeded
    shuffle, in file order. Rows with an empty text or an unknown label are skipped and
    counted, and so is a repeat of an earlier (premise, hypothesis): the Tamil dev file
    holds 3,238 rows but 2,489 distinct pairs."""
    stats: Counter = Counter()
    by_label: dict[str, list[int]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for i, row in enumerate(rows):
        label = XNLI_LABELS.get(row.get("label"))
        if label is None:
            stats["skipped: unknown label"] += 1
            continue
        if (
            not str(row.get("premise") or "").strip()
            or not str(row.get("hypothesis") or "").strip()
        ):
            stats["skipped: empty text"] += 1
            continue
        key = (str(row["premise"]), str(row["hypothesis"]))
        if key in seen:
            stats["skipped: repeated pair"] += 1
            continue
        seen.add(key)
        by_label[label].append(i)
    chosen: list[int] = []
    for label in LABELS:
        idx = by_label.get(label, [])
        if per_label is not None:
            idx = list(idx)
            random.Random(f"{seed}-xnli-{lang}-{split.value}-{label}").shuffle(idx)
            idx = idx[:per_label]
        chosen.extend(idx)
    pairs = []
    for i in sorted(chosen):
        row = rows[i]
        premise = str(row["premise"])
        pairs.append(
            NLIPair(
                premise=premise,
                hypothesis=str(row["hypothesis"]),
                label=XNLI_LABELS[row["label"]],
                lang=lang,
                split=split.value,
                source="indicxnli",
                kind="xnli",
                # MNLI/XNLI pair several hypotheses with one premise: keep them together
                group=f"xnli-{lang}-{hashlib.sha256(premise.encode('utf-8')).hexdigest()[:12]}",
            )
        )
    for p in pairs:
        stats[f"used {p.label}"] += 1
    return pairs, stats


# --- IndicQA passages ----------------------------------------------------------------------


MIN_TOKENS = 3  # shorter sentences ("1857.", list fragments) say too little to be claims


def _window(texts: Sequence[str], rng_range: tuple[int, int]) -> str:
    a, b = rng_range
    return " ".join(texts[a:b])


def indicqa_pairs(
    ds: IndicQA,
    assignment: SplitAssignment,
    split: Split,
    seed: int,
    window_sentences: int = 3,
    stride: int = 1,
    near_topic_share: float = 0.5,
) -> tuple[list[NLIPair], Counter]:
    """Entailment, contradiction and neutral pairs from the passages of ``split`` (see the
    module docstring). Passages are read in id order and every choice comes from one seeded
    generator, so the output is reproducible."""
    rng = random.Random(f"{seed}-indicqa-{ds.lang}-{split.value}")
    stats: Counter = Counter()
    passages = sorted(
        (p for p in ds.passages if assignment.of_passage(p.passage_id) is split),
        key=lambda p: p.passage_id,
    )
    sents = {p.passage_id: [s.text for s in sentences(p.text, ds.lang)] for p in passages}
    ranges = {pid: window_ranges(len(s), window_sentences, stride) for pid, s in sents.items()}
    group_of = {p.passage_id: group_key(p, assignment.config.group_by) for p in passages}
    by_group: dict[str, list[str]] = defaultdict(list)
    for p in passages:
        if sents[p.passage_id]:
            by_group[group_of[p.passage_id]].append(p.passage_id)
    groups = sorted(by_group)

    def off_topic(group: str, sentence: str) -> str | None:
        others = [g for g in groups if g != group]
        if not others:
            return None
        pid = rng.choice(by_group[rng.choice(others)])
        # another passage can repeat the sentence (boilerplate, near-duplicate articles)
        clean = [r for r in ranges[pid] if sentence not in _window(sents[pid], r)]
        return _window(sents[pid], rng.choice(clean)) if clean else None

    pairs: list[NLIPair] = []
    for p in passages:
        texts = sents[p.passage_id]
        for i, sentence in enumerate(texts):
            if len(tokens(sentence)) < MIN_TOKENS:
                stats["skipped: short sentence"] += 1
                continue
            prefer = (SpanType.TEMPORAL, SpanType.NUMERICAL)[len(pairs) // 3 % 2]
            injected = inject(sentence, rng, prefer=prefer, lang=ds.lang)
            if injected is None:
                stats["skipped: nothing to inject"] += 1
                continue
            containing = [r for r in ranges[p.passage_id] if r[0] <= i < r[1]]
            window = _window(texts, rng.choice(containing))
            # near-topic: a window of the same passage without this sentence (or a copy of it)
            near = [
                r
                for r in ranges[p.passage_id]
                if not r[0] <= i < r[1] and sentence not in _window(texts, r)
            ]
            kind, neutral = "near-topic", None
            if near and rng.random() < near_topic_share:
                neutral = _window(texts, rng.choice(near))
            else:
                kind, neutral = "off-topic", off_topic(group_of[p.passage_id], sentence)
            if neutral is None:
                stats["skipped: no window for a neutral pair"] += 1
                continue
            common = {"lang": ds.lang, "split": split.value, "source": "indicqa"}
            group = p.passage_id
            pairs += [
                NLIPair(window, sentence, "entailment", kind="copy", group=group, **common),
                NLIPair(
                    window,
                    injected.text,
                    "contradiction",
                    kind=f"injected-{injected.type.value}",
                    group=group,
                    **common,
                ),
                NLIPair(neutral, sentence, "neutral", kind=kind, group=group, **common),
            ]
            stats["sentences used"] += 1
            stats[f"injected {injected.type.value}"] += 1
            stats[f"neutral {kind}"] += 1
    return pairs, stats


# --- Translated RAGTruth ---------------------------------------------------------------------


def _token_set(text: str, lang: str) -> set[str]:
    norm = normalize(text, lang, ascii_digits=True).text
    return {t.text.casefold() for t in tokens(norm)}


def best_window(hypothesis: str, windows: Sequence[str], lang: str) -> int:
    """Index of the window sharing the largest share of the hypothesis's tokens (first on
    ties), after the aligner's normalisation, so "२१" and "21" count as one token."""
    h = _token_set(hypothesis, lang)
    if not h:
        return 0
    scores = [len(h & _token_set(w, lang)) / len(h) for w in windows]
    return max(range(len(windows)), key=lambda k: (scores[k], -k))


def ragtruth_pairs(
    records: Iterable[Record],
    lang: str,
    split: Split,
    window_sentences: int = 3,
    stride: int = 1,
    exclude_passages: Collection[str] = (),
) -> tuple[list[NLIPair], Counter]:
    """One pair per response sentence of the ``split`` records (see the module docstring).
    Refusals are skipped, and so is a sentence overlapping a span with no relation. A
    response with a passage text in ``exclude_passages`` is skipped whole: RAGTruth splits by
    question, and two questions can share a passage, so val responses whose passage is also
    a train passage are left out (CodeRabbit on #102). Blank passages give no window and
    are never counted as shared.

    A sentence overlapping a span by any character is labelled by that span: it states part
    of the unsupported content, so the sentence as a whole is not entailed."""
    stats: Counter = Counter()
    pairs: list[NLIPair] = []
    for r in records:
        if r.split is not split or r.lang != lang:
            continue
        if r.labels is None:
            stats["skipped: unlabelled response"] += 1
            continue
        if r.labels.response == "refusal":
            stats["skipped: refusal"] += 1
            continue
        if any(p.text.strip() and p.text in exclude_passages for p in r.retrieved):
            stats["skipped: passage shared with train"] += 1
            continue
        windows = [
            _window(texts, rng_range)
            for p in r.retrieved
            if p.text.strip()
            for texts in [[s.text for s in sentences(p.text, lang)] or [p.text]]
            for rng_range in window_ranges(len(texts), window_sentences, stride)
        ]
        if not windows:
            stats["skipped: no passage"] += 1
            continue
        for s in sentences(r.answer, lang):
            if len(tokens(s.text)) < MIN_TOKENS:
                stats["skipped: short sentence"] += 1
                continue
            relations = {
                sp.relation for sp in r.labels.spans if sp.start < s.end and s.start < sp.end
            }
            if None in relations:
                stats["skipped: span without relation"] += 1
                continue
            if "conflict" in relations:
                label, kind = "contradiction", "conflict"
            elif relations:
                label, kind = "neutral", "baseless"
            else:
                label, kind = "entailment", "span-free"
            pairs.append(
                NLIPair(
                    premise=windows[best_window(s.text, windows, lang)],
                    hypothesis=s.text,
                    label=label,
                    lang=lang,
                    split=split.value,
                    source="ragtruth",
                    kind=kind,
                    group=r.id,
                )
            )
            stats[f"used {kind}"] += 1
    return pairs, stats


# --- Files, checks and counts ----------------------------------------------------------------


def check_groups(train: Iterable[NLIPair], val: Iterable[NLIPair]) -> None:
    """Raise if a group (passage, response, premise) has pairs in both splits, or if a
    claim-evidence premise text (IndicQA, RAGTruth) occurs in both: ids differ when two
    RAGTruth questions share a passage (CodeRabbit on #102). IndicXNLI is checked by group
    only; its train and dev come from different corpora (MNLI and XNLI)."""
    train, val = list(train), list(val)
    seen = {(p.source, p.group) for p in train}
    shared = sorted({(p.source, p.group) for p in val} & seen)
    if shared:
        raise ValueError(f"{len(shared)} groups in both train and val, e.g. {shared[:3]}")
    evidence = {p.premise for p in train if p.source != "indicxnli"}
    common = sorted({p.premise for p in val if p.source != "indicxnli"} & evidence)
    if common:
        raise ValueError(f"{len(common)} premises in both train and val, e.g. {common[:1]}")


def write_pairs(pairs: Iterable[NLIPair], path: str | Path) -> tuple[int, str]:
    """Write JSONL atomically; returns (count, sha256 of the file), so a training run can
    record exactly which pairs it read."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, n = hashlib.sha256(), 0
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            for p in pairs:
                line = (json.dumps(asdict(p), ensure_ascii=False) + "\n").encode("utf-8")
                f.write(line)
                h.update(line)
                n += 1
        os.chmod(tmp, 0o644)  # mkstemp makes 0600; the files are copied to an upload
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return n, h.hexdigest()


def read_pairs(path: str | Path) -> Iterator[NLIPair]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield NLIPair(**json.loads(line))


def counts(pairs: Iterable[NLIPair]) -> dict:
    """``{lang: {source: {label: n}}}`` and ``{lang: {source: {kind: n}}}``, sorted."""
    labels: dict = defaultdict(lambda: defaultdict(Counter))
    kinds: dict = defaultdict(lambda: defaultdict(Counter))
    for p in pairs:
        labels[p.lang][p.source][p.label] += 1
        kinds[p.lang][p.source][p.kind] += 1

    def plain(d: dict) -> dict:
        return {
            k: {s: dict(sorted(c.items())) for s, c in sorted(v.items())}
            for k, v in sorted(d.items())
        }

    return {"labels": plain(labels), "kinds": plain(kinds)}
