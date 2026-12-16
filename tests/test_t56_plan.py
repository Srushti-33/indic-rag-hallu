"""scripts/t56_plan.py: pilot runs -> speed summary and the per-language estimate (D-051)."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t56", ROOT / "scripts" / "t56_plan.py")
t56 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t56)

REFUSAL = "दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है।"


def fake_run(root: Path, generator: str, seconds: list[float], **cfg) -> Path:
    d = root / generator
    d.mkdir(parents=True)
    ids = cfg.pop("ids", [f"hi-q{i:06d}" for i in range(len(seconds))])
    (d / "meta.json").write_text(
        json.dumps(
            {
                "run_id": f"run-{generator}",
                "status": cfg.pop("status", "completed"),
                "started_at": "2026-12-16T12:00:00+00:00",
                "finished_at": "2026-12-16T12:05:00+00:00",
                "git": {"commit": "abc", "dirty": False},
            }
        ),
        "utf-8",
    )
    conf = {"generator": generator, "lang": "hi", "split": "val", "condition": "natural", **cfg}
    (d / "config.yaml").write_text(yaml.safe_dump(conf), "utf-8")
    total = sum(seconds)
    summary = {
        "seconds_total": total,
        "seconds_mean": total / len(seconds),
        "seconds_max": max(seconds),
        "prompt_tokens_mean": 8000.0,
        "prompt_tokens_max": 9000,
        "cut_at_max_new_tokens": 0,
        "empty_answers": 0,
        "answers_without_letters": 0,
        "sdpa_repeat_kv": True,
    }
    (d / "summary.json").write_text(json.dumps(summary), "utf-8")
    rows = [
        {"id": i, "cached": False, "seconds": s, "prompt_tokens": 8000, "completion_tokens": 20}
        for i, s in zip(ids, seconds, strict=True)
    ]
    (d / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    answers = [REFUSAL] + ["अम्बेडकर ने 1926 में राजनीति शुरू की।"] * (len(ids) - 1)
    recs = [{"id": i, "lang": "hi", "answer": a} for i, a in zip(ids, answers, strict=True)]
    (d / "records.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), "utf-8"
    )
    return d


def test_pilot_summary_reads_speed_refusals_and_overhead(tmp_path):
    p = t56.pilot_summary(fake_run(tmp_path, "m0_hf", [10.0, 20.0, 30.0]))
    assert p["generator"] == "m0_hf" and p["seconds_per_answer"] == 20.0
    assert p["seconds_median"] == 20.0 and p["answers_with_a_refusal"] == 1
    assert p["overhead_seconds"] == 300 - 60  # wall time minus generation time
    assert p["question_ids"] == ["hi-q000000", "hi-q000001", "hi-q000002"]


def test_pilots_must_be_complete_and_comparable(tmp_path):
    with pytest.raises(ValueError, match="not completed"):
        t56.pilot_summary(fake_run(tmp_path, "x", [1.0], status="failed"))
    with pytest.raises(ValueError, match="val runs only"):  # Claude review on #112
        t56.pilot_summary(fake_run(tmp_path, "y", [1.0], split="test"))
    a = t56.pilot_summary(fake_run(tmp_path, "a", [1.0, 2.0]))
    b = t56.pilot_summary(fake_run(tmp_path, "b", [1.0, 2.0], condition="gold_only"))
    with pytest.raises(ValueError, match="differ in condition"):
        t56.check_pilots([a, b])
    c = t56.pilot_summary(fake_run(tmp_path, "c", [1.0, 2.0], ids=["hi-1", "hi-2"]))
    with pytest.raises(ValueError, match="differ in question_ids"):
        t56.check_pilots([a, c])
    with pytest.raises(ValueError, match="more than one pilot"):
        t56.check_pilots([a, a])
    t56.check_pilots([a, t56.pilot_summary(fake_run(tmp_path, "d", [3.0, 4.0]))])


def test_estimate_caps_each_split_and_scales_by_prompt_length():
    pilots = [
        {"generator": "fast", "seconds_per_answer": 6.0},
        {"generator": "slow", "seconds_per_answer": 12.0},
    ]
    counts = {"hi": {"val": 282, "test": 315}, "kn": {"val": 100, "test": 302}}
    est = t56.estimate(pilots, counts, {"hi": 1.0, "kn": 0.5}, cap=150)
    hi, kn = est["langs"]["hi"], est["langs"]["kn"]
    assert hi["questions"] == {"val": 150, "test": 150}
    assert kn["questions"] == {"val": 100, "test": 150}  # fewer than the cap: all of them
    assert hi["hours"] == {"fast": 0.5, "slow": 1.0}  # 300 x 6 s, 300 x 12 s
    assert kn["hours"] == {"fast": 0.21, "slow": 0.42}  # 250 x 6 s x 0.5
    assert est["questions_total"] == 550 and est["processes"] == 2 * 2 * 2
    assert est["hours_total"] == round(1.5 + 250 * 18 * 0.5 / 3600, 2)  # rounded once
    with pytest.raises(ValueError, match="positive"):
        t56.estimate(pilots, counts, {"hi": 1.0, "kn": 0.5}, cap=0)


def test_committed_summary_matches_the_cap_and_three_generators():
    d = json.loads((ROOT / "results" / "m1" / "t56_pilot.json").read_text("utf-8"))
    assert set(d["pilot"]) == {"m0_hf", "qwen25_7b", "llama31_8b"}
    assert d["estimate"]["cap_per_split"] == 150
    assert all(p["sdpa_repeat_kv"] for p in d["pilot"].values())  # D-057 on the T4
    assert len(d["estimate"]["langs"]) == 9
    assert d["estimate"]["questions_total"] == 9 * 2 * 150  # every split has 150+ questions
    # the D-051 outcome quotes these numbers; they must be the committed ones
    d051 = (ROOT / "docs" / "DECISIONS.md").read_text("utf-8")
    assert f"about {d['estimate']['hours_total']:.1f} GPU-hours" in d051
    for p in d["pilot"].values():
        assert f"{p['seconds_per_answer']:.1f} s per answer" in d051
        assert f"{p['answers_with_a_refusal']} of 20 answers refuse" in d051
