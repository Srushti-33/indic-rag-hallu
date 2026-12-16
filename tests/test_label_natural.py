"""scripts/label_natural.py: T62 answers labelled by the judge, by the annotation rules (D-059)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from indichallu.data.schema import GeneratorInfo, Record, RetrievedPassage, write_jsonl
from indichallu.generation.backends import Generation

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t62", ROOT / "scripts" / "label_natural.py")
t62 = importlib.util.module_from_spec(spec)
sys.modules["t62"] = t62  # dataclasses look the module up
spec.loader.exec_module(t62)

TEMPLATE = "{passages}\n{question}\n{answer}"
REFUSAL = "दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है।"
ANSWER = "आंबेडकर का राजनीतिक कैरियर 1926 में शुरू हुआ। वे 1950 तक मंत्री रहे।"


def record(qid: str, answer: str) -> Record:
    return Record(
        id=qid,
        lang="hi",
        split="train",
        source="natural",
        question="अम्बेडकर ने राजनीतिक जीवन कब शुरू किया?",
        retrieved=[
            RetrievedPassage(
                passage_id="hi-p1",
                text="आंबेडकर का राजनीतिक कैरियर 1926 में शुरू हुआ।",
                score=0.7,
                rank=1,
                is_gold=True,
            )
        ],
        generator=GeneratorInfo(
            model="org/m", revision="r", decoding={"temperature": 0, "max_new_tokens": 8}
        ),
        answer=answer,
        condition="distractors_only",
    )


def reply(raw: str, yes: float = 0.9) -> Generation:
    return Generation(text=raw, raw=raw, extra={"first_token_probs": {"YES": yes, "NO": 1 - yes}})


def label(answer: str, raw: str | None):
    stats = t62.LabelStats()
    calls = []

    def judge(prompt):
        calls.append(prompt)
        return reply(raw), False

    out = t62.label_record(
        record("hi-q1", answer), "qwen25_7b", "distractors_only", judge, TEMPLATE, stats
    )
    return out, stats, calls


def test_hallucinated_spans_are_located_and_whole_words():
    (rec, reason, rep), stats, _ = label(ANSWER, "VERDICT: YES\nSPANS:\n- 1950 तक मंत्री")
    assert reason is None and rec.labels.response == "hallucinated"
    assert rec.id == "hi-q1-qwen25_7b-distractors_only" and rec.split == "train"
    [span] = rec.labels.spans
    assert ANSWER[span.start : span.end] == "1950 तक मंत्री"
    assert span.type is None and span.relation is None
    assert rep["score"] == pytest.approx(0.9)
    # a partial word is widened to the whole word, like the annotation tool (D-050)
    (rec, _, _), _, _ = label(ANSWER, "VERDICT: YES\nSPANS:\n- मंत्र")
    assert [ANSWER[s.start : s.end] for s in rec.labels.spans] == ["मंत्री"]
    assert stats.labels == {"qwen25_7b/distractors_only/hallucinated": 1}


def test_faithful_and_refusal():
    (rec, _, _), _, calls = label(ANSWER, "VERDICT: NO\nSPANS:")
    assert rec.labels.response == "faithful" and rec.labels.spans == [] and len(calls) == 1
    (rec, _, rep), _, calls = label(REFUSAL, "VERDICT: YES\nSPANS:\n- उत्तर")
    assert rec.labels.response == "refusal" and calls == [] and rep is None  # no judge


def test_partial_refusal_never_spans_the_refusal_sentence():
    answer = "आंबेडकर का राजनीतिक कैरियर 1926 में शुरू हुआ। " + REFUSAL
    (rec, reason, _), _, _ = label(answer, "VERDICT: YES\nSPANS:\n- प्रश्न का उत्तर नहीं")
    assert rec is None and reason == "unlocated"  # its only span was in the refusal


def test_drops_are_counted_not_guessed():
    (rec, reason, _), stats, _ = label(ANSWER, "I think it is fine")
    assert rec is None and reason == "no_verdict" and stats.dropped["no_verdict"] == 1
    (rec, reason, _), stats, _ = label(ANSWER, "VERDICT: YES\nSPANS:\n- कुछ और")
    assert rec is None and reason == "unlocated" and stats.unlocated_lines == 1
    (rec, reason, rep), _, calls = label("  ", "VERDICT: NO")
    assert rec is None and reason == "empty_answer" and calls == [] and rep is None


def fake_run(root: Path, name: str, split: str = "train", status: str = "completed") -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"status": status}), "utf-8")
    conf = {"generator": name, "split": split, "condition": "distractors_only"}
    (d / "config.yaml").write_text(yaml.safe_dump(conf), "utf-8")
    write_jsonl(
        [record("hi-q1", ANSWER), record("hi-q2", REFUSAL), record("hi-q3", "")],
        d / "records.jsonl",
    )
    return d


def test_label_runs_counts_everything(tmp_path):
    runs = [fake_run(tmp_path, "m0_hf"), fake_run(tmp_path, "llama31_8b")]
    summary = t62.label_runs(runs, lambda p: (reply("VERDICT: NO"), False), TEMPLATE, None)
    assert summary["answers"] == 6 and summary["labelled"] == 4
    assert summary["labels"] == {
        "llama31_8b/distractors_only/faithful": 1,
        "llama31_8b/distractors_only/refusal": 1,
        "m0_hf/distractors_only/faithful": 1,
        "m0_hf/distractors_only/refusal": 1,
    }
    assert summary["dropped"] == {"empty_answer": 2, "no_verdict": 0, "unlocated": 0}
    assert summary["judge"]["judged"] == 2
    with pytest.raises(ValueError, match="share a generator"):
        t62.label_runs([runs[0], runs[0]], lambda p: (reply("VERDICT: NO"), False), TEMPLATE, None)


def test_only_completed_train_runs(tmp_path):
    for split in ("val", "test"):
        with pytest.raises(ValueError, match="train answers only"):
            t62.load_run(fake_run(tmp_path, f"g-{split}", split=split))
    with pytest.raises(ValueError, match="not completed"):
        t62.load_run(fake_run(tmp_path, "g-failed", status="failed"))


def test_refusal_sentence_is_skipped_not_the_whole_search():
    """CodeRabbit on #114: the first match is in the refusal, a later one is not."""
    answer = REFUSAL + " प्रश्न का उत्तर नहीं देने पर 1950 में जुर्माना लगा।"
    (rec, _, _), _, _ = label(answer, "VERDICT: YES\nSPANS:\n- प्रश्न का उत्तर नहीं")
    [span] = rec.labels.spans
    assert span.start > len(REFUSAL)
    assert answer[span.start : span.end] == "प्रश्न का उत्तर नहीं"


def test_span_across_a_refusal_sentence_is_not_kept():
    answer = "आंबेडकर का राजनीतिक कैरियर 1926 में शुरू हुआ। " + REFUSAL
    (rec, reason, _), _, _ = label(answer, "VERDICT: YES\nSPANS:\n- " + answer)
    assert rec is None and reason == "unlocated"


def test_wordless_span_is_skipped_not_fatal():
    (rec, reason, _), stats, _ = label(ANSWER, "VERDICT: YES\nSPANS:\n- ।\n- 1950 तक मंत्री")
    assert [ANSWER[s.start : s.end] for s in rec.labels.spans] == ["1950 तक मंत्री"]
    assert stats.wordless_lines == 1
    (rec, reason, _), _, _ = label(ANSWER, "VERDICT: YES\nSPANS:\n- ।")
    assert rec is None and reason == "unlocated"


def test_cached_replies_are_not_timed(tmp_path):
    runs = [fake_run(tmp_path, "m0_hf")]
    summary = t62.label_runs(runs, lambda p: (reply("VERDICT: NO"), True), TEMPLATE, None)
    assert summary["judge"]["cache_hits"] == summary["judge"]["judged"] == 1
    assert summary["judge_fresh_replies"] == 0
    assert summary["judge_seconds_per_answer"] is None
    summary = t62.label_runs(runs, lambda p: (reply("VERDICT: NO"), False), TEMPLATE, None)
    assert summary["judge"]["cache_hits"] == 0 and summary["judge_seconds_per_answer"] is not None
