"""Baseline B5: translate-test (PLAN T60, CLAUDE.md §4.2, DECISIONS D-036).

1. Translate the retrieved passages, the question and every answer sentence into English
   with IndicTrans2, sentence by sentence (:mod:`indichallu.translation`).
2. Run an English LettuceDetect (:class:`~indichallu.detection.baselines.lettuce.LettuceModel`)
   zero-shot on LettuceDetect's own QA prompt + the translated answer; its argmax rule gives
   unsupported English spans, its maximum P(unsupported) the response score.
3. Project every flagged English word back through a word alignment of its answer sentence
   (:mod:`indichallu.text.wordalign`): the aligned source words are the predicted spans, on
   the ORIGINAL answer's character offsets. A sentence with flagged words of which none
   aligns falls back to the whole source sentence (counted in :class:`B5Stats`).

As for B2, the prediction is a record whose claims are the predicted spans (UNSUPPORTED,
untyped) with ``response_score`` set, so the shared metrics apply unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from indichallu.data.schema import Record
from indichallu.detection.baselines.lettuce import TokenModel, spans_of
from indichallu.text.sentseg import sentence_spans
from indichallu.text.wordalign import WordEmbedder, align, words
from indichallu.translation import Translator

# LettuceDetect's English QA prompt (lettucedetect/prompts/qa_prompt_en.txt and
# PromptUtils.format_context, KRLabsOrg/LettuceDetect, MIT): the format the English model
# was trained on (RAGTruth).
QA_PROMPT_EN = (
    "Briefly answer the following question:\n"
    "{question}\n"
    "Bear in mind that your response should be strictly based on the following "
    "{num_passages} passages:\n"
    "{context}\n"
    "In case the passages do not contain the necessary information to answer the question, "
    'please reply with: "Unable to answer based on given passages."\n'
    "output:"
)


def qa_prompt(passages: Sequence[str], question: str) -> str:
    context = "\n".join(f"passage {i + 1}: {p}" for i, p in enumerate(passages))
    return QA_PROMPT_EN.format(question=question, num_passages=len(passages), context=context)


def source_texts(record: Record) -> list[str]:
    """Every text of ``record`` that B5 translates: passage sentences, the question, answer
    sentences (so all records' translations can be requested in one call up front)."""
    out = [p.text[s:e] for p in record.retrieved for s, e in sentence_spans(p.text, record.lang)]
    out.append(record.question.strip())
    out += [record.answer[s:e] for s, e in sentence_spans(record.answer, record.lang)]
    return out


@dataclass
class B5Stats:
    """Projection counts over all records (reported with the result, D-036)."""

    answer_sentences: int = 0
    flagged_sentences: int = 0  # sentences with at least one flagged English word
    fallback_sentences: int = 0  # ... of which no flagged word aligned: whole sentence used
    flagged_words: int = 0
    aligned_flagged_words: int = 0
    examples: list[dict] = field(default_factory=list)  # a few translations, for inspection

    def as_dict(self) -> dict:
        return {k: v for k, v in vars(self).items() if k != "examples"}


def _merge_words(segs: Sequence, idx: Sequence[int]) -> list[tuple[int, int]]:
    """Spans over the words at ``idx``; consecutive word indices form one span."""
    spans: list[list[int]] = []
    last = None
    for i in sorted(set(idx)):
        if last is not None and i == last + 1:
            spans[-1][1] = segs[i].end
        else:
            spans.append([segs[i].start, segs[i].end])
        last = i
    return [(s, e) for s, e in spans]


def b5_detect(
    record: Record,
    translator: Translator,
    model: TokenModel,
    embedder: WordEmbedder,
    threshold: float = 0.5,
    stats: B5Stats | None = None,
) -> Record:
    """``record`` with B5's projected spans as UNSUPPORTED claims and its response score."""
    stats = stats if stats is not None else B5Stats()
    lang = record.lang

    def tr(texts: list[str]) -> list[str]:
        return translator.translate(texts, lang, "en")

    passages_en = [
        " ".join(tr([p.text[s:e] for s, e in sentence_spans(p.text, lang)]))
        for p in record.retrieved
    ]
    (question_en,) = tr([record.question.strip()])
    sents = sentence_spans(record.answer, lang)
    sents_en = tr([record.answer[s:e] for s, e in sents])
    # the English answer: translated sentences joined by spaces, with each one's range
    ranges, pos = [], 0
    for t in sents_en:
        ranges.append((pos, pos + len(t)))
        pos += len(t) + 1
    answer_en = " ".join(sents_en)

    toks = model.answer_tokens(qa_prompt(passages_en, question_en), "", answer_en)
    flagged = spans_of(toks, threshold)
    spans: list[tuple[int, int]] = []
    for (s, e), (es, ee) in zip(sents, ranges, strict=True):
        stats.answer_sentences += 1
        en_words = words(answer_en, es, ee)
        hit = [
            i for i, w in enumerate(en_words) if any(a < w.end and w.start < b for a, b in flagged)
        ]
        if not hit:
            continue
        stats.flagged_sentences += 1
        stats.flagged_words += len(hit)
        src_words = words(record.answer, s, e)
        pairs = align([w.text for w in src_words], [w.text for w in en_words], embedder)
        hit_set = set(hit)
        src_idx = [i for i, j in pairs if j in hit_set]
        stats.aligned_flagged_words += len({j for _, j in pairs if j in hit_set})
        if src_idx:
            spans += _merge_words(src_words, src_idx)
        else:
            stats.fallback_sentences += 1
            spans.append((s, e))
    if len(stats.examples) < 5:
        stats.examples.append(
            {
                "id": record.id,
                "question_en": question_en,
                "answer_en": answer_en,
                "flagged_en": [answer_en[a:b] for a, b in flagged],
            }
        )
    claims = [
        {"text": record.answer[s:e], "start": s, "end": e, "verdict": "UNSUPPORTED"}
        for s, e in sorted(set(spans))
    ]
    score = max((t.p_unsupported for t in toks), default=0.0)
    return Record.model_validate({**record.model_dump(), "claims": claims, "response_score": score})
