"""Controlled retrieval conditions for C4 (CLAUDE.md §4.3, PLAN T62/T72, DECISIONS D-054).

The same question goes to the same generator under the same decoding and prompt, with only
the evidence changed:

* ``natural``: the retriever's top ``n`` passages (T56);
* ``gold_only``: the gold passage alone;
* ``gold_distractors``: the gold passage and the ``n - 1`` best-ranked other passages, the
  gold one at a slot drawn from (seed, question id), so its position is not its rank;
* ``distractors_only``: the ``n`` best-ranked passages other than the gold one;
* ``gold_english``: the gold passage machine-translated into English, alone. Question and
  prompt stay in the source language; it is compared with ``gold_only``.

``ranking`` is the retriever's ranking of the whole corpus, so every shown passage keeps
its own retrieval score, the gold one included when it ranked low (CLAUDE.md §1: scores
are carried forward). In the evidence returned, ``rank`` is the passage's position in the
prompt, as for natural records.
"""

from __future__ import annotations

import hashlib
import unicodedata
from collections.abc import Mapping, Sequence

from indichallu.data.schema import Condition, RetrievedPassage
from indichallu.text.sentseg import sentences

GOLD_CONDITIONS = {
    Condition.GOLD_ONLY,
    Condition.GOLD_DISTRACTORS,
    Condition.GOLD_ENGLISH,
}


def gold_slot(seed: int, qa_id: str, n: int) -> int:
    """The 0-based slot of the gold passage among ``n``, uniform over (seed, question).

    >>> gold_slot(13, "hi-1", 3) == gold_slot(13, "hi-1", 3)
    True
    >>> sorted({gold_slot(13, f"hi-{i}", 3) for i in range(50)})
    [0, 1, 2]
    """
    digest = hashlib.sha256(f"{seed}:{qa_id}:gold-slot".encode()).hexdigest()
    return int(digest, 16) % n


def condition_evidence(
    condition: Condition,
    ranking: Sequence[RetrievedPassage],
    n: int,
    *,
    qa_id: str,
    seed: int,
    english_gold: str | None = None,
) -> tuple[list[RetrievedPassage], dict]:
    """The passages shown to the generator under ``condition``, ranked 1..m in prompt
    order, and a row for ``conditions.jsonl``: the gold passage's rank in the full
    ranking, the passage ids shown and the gold passage's slot (1-based, or None)."""
    condition = Condition(condition)
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    gold = next((p for p in ranking if p.is_gold), None)
    if gold is None and condition is not Condition.NATURAL:
        raise ValueError(f"{qa_id}: the ranking has no gold passage; {condition} needs one")
    others = [p for p in ranking if not p.is_gold]
    if condition is Condition.NATURAL:
        shown = list(ranking[:n])
    elif condition is Condition.GOLD_ONLY:
        shown = [gold]
    elif condition is Condition.GOLD_DISTRACTORS:
        if n < 2:
            raise ValueError("gold_distractors needs n >= 2 passages")
        rest = others[: n - 1]
        slot = gold_slot(seed, qa_id, len(rest) + 1)
        shown = rest[:slot] + [gold] + rest[slot:]
    elif condition is Condition.DISTRACTORS_ONLY:
        shown = others[:n]
    else:  # GOLD_ENGLISH
        if not english_gold or not english_gold.strip():
            raise ValueError(f"{qa_id}: gold_english needs the gold passage's translation")
        shown = [gold.model_copy(update={"text": english_gold})]
    if not shown:
        raise ValueError(f"{qa_id}: no passage to show under {condition}")
    evidence = [p.model_copy(update={"rank": i}) for i, p in enumerate(shown, start=1)]
    row = {
        "id": qa_id,
        "condition": condition.value,
        "gold_rank": gold.rank if gold is not None else None,
        "shown": [p.passage_id for p in evidence],
        "gold_slot": next((p.rank for p in evidence if p.is_gold), None),
    }
    return evidence, row


def answer_in_evidence(
    answer_text: str | None, evidence: Sequence[RetrievedPassage]
) -> bool | None:
    """Does the gold answer string occur in a shown passage (NFC)? None for unanswerable
    questions. A distractor can hold the answer too: Wikipedia repeats facts.

    >>> p = RetrievedPassage(passage_id="p", text="आयु २१ वर्ष", score=0.5, rank=1, is_gold=False)
    >>> [answer_in_evidence(a, [p]) for a in ("२१ वर्ष", "३० वर्ष", None)]
    [True, False, None]
    """
    if answer_text is None or not answer_text.strip():
        return None
    needle = unicodedata.normalize("NFC", answer_text.strip())
    return any(needle in unicodedata.normalize("NFC", p.text) for p in evidence)


def trim_ranking(ranking: Sequence[RetrievedPassage], keep: int) -> list[RetrievedPassage]:
    """The first ``keep`` passages of a full ranking, plus the gold passage if it ranked
    lower, with its own rank and score. Every condition needs no more than that, so a
    whole-corpus ranking is never held for many questions at once.

    >>> r = [RetrievedPassage(passage_id=f"p{i}", text="t", score=1 / i, rank=i,
    ...                       is_gold=i == 9) for i in range(1, 11)]
    >>> [p.rank for p in trim_ranking(r, 4)]
    [1, 2, 3, 4, 9]
    """
    kept = list(ranking[:keep])
    gold = next((p for p in ranking[keep:] if p.is_gold), None)
    return kept + [gold] if gold is not None else kept


def translate_passages(
    translator, texts: Mapping[str, str], lang: str
) -> dict[str, tuple[str, int, int]]:
    """Each passage translated into English sentence by sentence (IndicTrans2 is trained
    on sentences) and joined by spaces, with its number of sentences and how many stopped
    at the translator's length limit. All sentences go in one request, so the model is
    loaded once. ``capped`` reads the same cache entries ``translate`` just wrote."""
    pieces = {key: [s.text for s in sentences(text, lang)] or [text] for key, text in texts.items()}
    flat = [s for ps in pieces.values() for s in ps]
    english = iter(translator.translate(flat, lang, "en"))
    capped = iter(translator.capped(flat, lang, "en"))
    out = {}
    for key, ps in pieces.items():
        en = [next(english) for _ in ps]
        cap = [next(capped) for _ in ps]
        out[key] = (" ".join(e.strip() for e in en if e.strip()), len(ps), sum(cap))
    return out
