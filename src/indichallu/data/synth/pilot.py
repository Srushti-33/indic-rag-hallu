"""Pilot sets: faithful vs injected answers (M0 task T30, DECISIONS D-025; every language
since T54, D-046).

For every answerable question with a verified answer offset (D-017):

* **faithful answer** = the gold-passage sentence that contains the answer, copied
  verbatim. It is supported by the gold passage by construction;
* **hallucinated answer** = the same sentence with one injected TEMPORAL or NUMERICAL
  error (:mod:`indichallu.data.synth.inject`), labelled with the exact span and type.

The evidence is the question's retrieved passages, and a question is used only if its
gold passage is among them. The contract is faithfulness to the *retrieved* evidence, so
a faithful answer whose passage wasn't retrieved would be mislabelled.

The **entity pilot** (T49, D-034) is built the same way with :func:`entity_injector`: one
name in the sentence (found by IndicNER) swapped for another name of the same label that the
evidence does not contain, so its errors are ENTITY or LOCATION.

Known bias (pilot only): faithful answers are verbatim passage sentences, so they are
easy to entail, and injected errors are single-token edits. This set measures whether the
pipeline works end to end, not how good the detector is on natural hallucinations. That
needs the human gold set (M2).
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

from indichallu.data.loaders.indicqa import IndicQA
from indichallu.data.schema import Record, RetrievedPassage, SpanType, Split
from indichallu.data.split import SplitAssignment
from indichallu.data.synth.inject import Injection, entity_pool, inject, inject_entity
from indichallu.detection.typed.entity import NERModel
from indichallu.text.sentseg import sentences


def answer_sentence(passage_text: str, lang: str, start: int, end: int) -> str | None:
    """The sentence of the passage that contains the whole answer span, or None."""
    for s in sentences(passage_text, lang):
        if s.start <= start and end <= s.end:
            return s.text
    return None


# (answer sentence, seeded rng, the question's retrieved passages, records so far, the
# question's split) -> injection
Injector = Callable[[str, random.Random, Sequence[RetrievedPassage], int, Split], Injection | None]


def typed_injector(lang: str) -> Injector:
    """M0/T50 pilot: TEMPORAL and NUMERICAL errors, the preferred type alternating per pair;
    month names are those of ``lang`` (T54, D-046)."""

    def injector(sentence, rng, hits, n_records, split):
        prefer = (SpanType.TEMPORAL, SpanType.NUMERICAL)[n_records // 2 % 2]
        return inject(sentence, rng, prefer=prefer, lang=lang)

    return injector


def entity_injector(ner: NERModel, sentences: Mapping[Split, Sequence[str]]) -> Injector:
    """An injector that swaps one IndicNER name per sentence (T49, D-034).

    ``sentences`` are the candidate answer sentences of the pilot by split (see
    :func:`candidate_sentences`). They are all tagged in one NER call, and each split's names
    form that split's replacement pool, so a VAL answer only ever borrows a name from VAL
    (Codex on #44).
    """
    unique = list(dict.fromkeys(t for texts in sentences.values() for t in texts))
    names = dict(zip(unique, ner.predict(unique), strict=True))
    pools = {s: entity_pool(n for t in texts for n in names[t]) for s, texts in sentences.items()}

    def injector(sentence, rng, hits, n_records, split):
        found = names[sentence] if sentence in names else ner.predict([sentence])[0]
        return inject_entity(sentence, rng, found, pools.get(split, {}), [p.text for p in hits])

    return injector


def candidate_sentences(
    ds: IndicQA,
    split: SplitAssignment,
    retrieved: Mapping[str, Sequence[RetrievedPassage]],
    splits: Sequence[Split] = (Split.VAL, Split.TEST),
) -> dict[Split, list[str]]:
    """The answer sentences :func:`build_pilot` would inject into, by split, in its order."""
    out: dict[Split, list[str]] = {s: [] for s in splits}
    for q in sorted(ds.questions, key=lambda q: q.qa_id):
        s = split.of_passage(q.gold_passage_id)
        if s not in splits or q.qa_id not in retrieved:
            continue
        if not q.answerable or q.answer_start is None:
            continue
        if not any(p.is_gold for p in retrieved[q.qa_id]):
            continue
        sentence = answer_sentence(
            ds.passage(q.gold_passage_id).text, ds.lang, q.answer_start, q.answer_end
        )
        if sentence is not None:
            out[s].append(sentence)
    return out


def build_pilot(
    ds: IndicQA,
    split: SplitAssignment,
    retrieved: Mapping[str, Sequence[RetrievedPassage]],
    splits: Sequence[Split] = (Split.VAL, Split.TEST),
    seed: int = 13,
    injector: Injector | None = None,
    nothing_to_inject: str = "nothing to inject (no number, year or month)",
) -> tuple[list[Record], Counter]:
    """Pilot records for questions in ``retrieved`` (qa_id -> top-k), plus counts of why
    questions were skipped. ``injector`` defaults to the TEMPORAL/NUMERICAL pilot (M0, T50);
    :func:`entity_injector` makes the entity pilot."""
    rng = random.Random(seed)
    stats: Counter = Counter()
    records: list[Record] = []
    injector = injector or typed_injector(ds.lang)
    for q in sorted(ds.questions, key=lambda q: q.qa_id):
        s = split.of_passage(q.gold_passage_id)
        if s not in splits or q.qa_id not in retrieved:
            continue
        if not q.answerable or q.answer_start is None:
            stats["skipped: no verified answer"] += 1
            continue
        hits = list(retrieved[q.qa_id])
        if not any(p.is_gold for p in hits):
            stats["skipped: gold passage not retrieved"] += 1
            continue
        sentence = answer_sentence(
            ds.passage(q.gold_passage_id).text, ds.lang, q.answer_start, q.answer_end
        )
        if sentence is None:
            stats["skipped: answer crosses a sentence boundary"] += 1
            continue
        injected = injector(sentence, rng, hits, len(records), s)
        if injected is None:
            stats[f"skipped: {nothing_to_inject}"] += 1
            continue
        common = {
            "lang": ds.lang,
            "split": s.value,
            "source": "injected",
            "question": q.question,
            "retrieved": [p.model_dump() for p in hits],
        }
        records.append(
            Record.model_validate(
                {
                    **common,
                    "id": f"{q.qa_id}-f",
                    "answer": sentence,
                    "labels": {"response": "faithful", "spans": []},
                }
            )
        )
        records.append(
            Record.model_validate(
                {
                    **common,
                    "id": f"{q.qa_id}-h",
                    "answer": injected.text,
                    "labels": {
                        "response": "hallucinated",
                        "spans": [
                            {
                                "start": injected.start,
                                "end": injected.end,
                                "type": injected.type.value,
                            }
                        ],
                    },
                }
            )
        )
        stats[f"used ({s.value})"] += 1
        stats[f"injected {injected.type.value}"] += 1
    return records, stats
