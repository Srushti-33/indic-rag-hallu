"""scripts/t62_probe.py: a person checks the judge's T62 labels against a fixed bar (D-072)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from indichallu.annotate import core
from indichallu.data.schema import (
    GeneratorInfo,
    GoldSpan,
    Labels,
    Record,
    RetrievedPassage,
    write_jsonl,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("t62_probe", ROOT / "scripts" / "t62_probe.py")
probe = importlib.util.module_from_spec(spec)
sys.modules["t62_probe"] = probe
spec.loader.exec_module(probe)

CFG = probe.load_config()
ANSWER = "वे 1950 तक मंत्री रहे।"


def labels(response: str) -> Labels:
    spans = [GoldSpan(start=3, end=7, type=None)] if response == "hallucinated" else []
    return Labels(response=response, spans=spans)


def record(qid: str, generator: str, condition: str, response: str) -> Record:
    return Record(
        id=f"{qid}-{generator}-{condition}",
        lang="hi",
        split="train",
        source="natural",
        question="प्रश्न?",
        retrieved=[RetrievedPassage(passage_id="p1", text="पाठ।", score=0.5, rank=1, is_gold=True)],
        generator=GeneratorInfo(
            model="org/m", revision="r", decoding={"temperature": 0, "max_new_tokens": 8}
        ),
        answer=ANSWER,
        condition=condition,
        labels=labels(response),
    )


def records(n_hall: int = 30) -> list[Record]:
    """150 answers: 25 questions in each of the six cells, 6 of them refusals."""
    cells = [(g, c) for g in CFG["generators"] for c in CFG["conditions"]]
    kinds = ["hallucinated"] * n_hall + ["faithful"] * (144 - n_hall) + ["refusal"] * 6
    return [
        record(f"hi-q{i // len(cells)}", *cells[i % len(cells)], k) for i, k in enumerate(kinds)
    ]


def label_run(tmp_path: Path, rows: list[Record], **meta) -> Path:
    write_jsonl(rows, tmp_path / "labelled.jsonl")
    meta = {"status": "completed", "run_id": "r1", "git": {"commit": "c", "dirty": False}} | meta
    (tmp_path / "meta.json").write_text(json.dumps(meta), "utf-8")
    summary = {"judge": {"judged": 146}, "dropped": {"no_verdict": 1, "unlocated": 1}}
    (tmp_path / "dropped.jsonl").write_text("", "utf-8")
    (tmp_path / "summary.json").write_text(json.dumps(summary), "utf-8")
    return tmp_path


def test_the_pass_mark_is_fixed():
    assert CFG["per_judge_label"] == 20 and CFG["questions_per_cell"] == 25
    assert CFG["conditions"] == ["gold_distractors", "distractors_only"]
    assert CFG["pass"] == {
        "min_judged_hallucinated": 10,
        "min_precision_hallucinated": 0.80,
        "min_precision_faithful": 0.80,
        "min_recall": 0.50,
        "max_unreadable_fraction": 0.20,
    }


def test_items_are_blind_and_load_in_the_annotation_tool(tmp_path):
    files = probe.build(label_run(tmp_path, records()), CFG)
    text = files["t62-probe-hi.jsonl"]
    key = json.loads(files["t62-probe-hi-key.json"])
    for leak in (*CFG["generators"], *CFG["conditions"], '"is_gold":true', "faithful"):
        assert leak not in text
    (tmp_path / "items.jsonl").write_text(text, "utf-8")
    items, _ = core.load_items(tmp_path / "items.jsonl")
    assert [i.id for i in items] == [r["item_id"] for r in key["items"]]
    judged = [r["judge"] for r in key["items"]]
    assert judged.count("hallucinated") == judged.count("faithful") == 20
    assert judged != sorted(judged)  # shuffled, so the position says nothing
    assert probe.build(tmp_path, CFG) == files  # deterministic


def test_a_short_class_is_not_made_up_from_the_other(tmp_path):
    files = probe.build(label_run(tmp_path, records(n_hall=4)), CFG)
    judged = [r["judge"] for r in json.loads(files["t62-probe-hi-key.json"])["items"]]
    assert (judged.count("hallucinated"), judged.count("faithful")) == (4, 20)


@pytest.mark.parametrize(
    "meta,match",
    [
        ({"status": "running"}, "not completed"),
        ({"git": {"commit": "c", "dirty": True}}, "uncommitted"),
    ],
)
def test_an_unusable_run_is_refused(tmp_path, meta, match):
    with pytest.raises(ValueError, match=match):
        probe.build(label_run(tmp_path, records(), **meta), CFG)


def test_a_missing_generator_condition_is_refused(tmp_path):
    rows = [r for r in records() if not r.id.endswith("llama31_8b-distractors_only")]
    with pytest.raises(ValueError, match="no answers for"):
        probe.build(label_run(tmp_path, rows), CFG)


def checked(key: dict, wrong_hall: int = 0, missed: int = 0) -> dict[str, Record]:
    """A person who agrees with the judge except on the first ``wrong_hall`` items it called
    hallucinated and the first ``missed`` items it called faithful."""
    left = {"hallucinated": wrong_hall, "faithful": missed}
    other = {"hallucinated": "faithful", "faithful": "hallucinated"}
    out = {}
    for row in key["items"]:
        response = row["judge"]
        if left[response]:
            left[response] -= 1
            response = other[response]
        rec = record(row["item_id"], "m0_hf", "distractors_only", response)
        out[row["item_id"]] = rec
    return out


def key_of(tmp_path: Path, **counts) -> dict:
    files = probe.build(label_run(tmp_path, records(**counts)), CFG)
    return json.loads(files["t62-probe-hi-key.json"])


def test_an_agreeing_judge_passes(tmp_path):
    key = key_of(tmp_path)
    result = probe.score(key, checked(key))
    assert result["passed"] and all(result["checks"].values())
    assert result["precision_hallucinated"] == result["precision_faithful"] == 1.0
    assert result["recall_estimate"] == 1.0
    assert result["span_overlap"] == {"both_hallucinated": 20, "with_overlapping_span": 20}
    assert result["unreadable_fraction"] == round(2 / 146, 4)


def test_recall_is_weighted_by_the_size_of_each_stratum(tmp_path):
    key = key_of(tmp_path)  # 30 judged hallucinated, 114 faithful
    result = probe.score(key, checked(key, missed=4))
    # faithful precision 16/20 passes, but 4/20 of 114 are misses: 30 / (30 + 22.8)
    assert result["precision_faithful"] == 0.8 and result["checks"]["precision_faithful"]
    assert result["recall_estimate"] == round(30 / (30 + 114 * 4 / 20), 4)
    result = probe.score(key, checked(key, missed=7))
    assert not result["checks"]["recall"] and not result["passed"]


def test_false_alarms_fail(tmp_path):
    key = key_of(tmp_path)
    result = probe.score(key, checked(key, wrong_hall=5))
    assert result["precision_hallucinated"] == 0.75
    assert not result["checks"]["precision_hallucinated"] and not result["passed"]


def test_a_judge_that_says_no_to_everything_fails(tmp_path):
    key = key_of(tmp_path, n_hall=0)
    result = probe.score(key, checked(key))
    assert result["precision_hallucinated"] is None and result["recall_estimate"] is None
    assert not result["passed"]


def test_every_item_must_be_labelled(tmp_path):
    key = key_of(tmp_path)
    human = checked(key)
    human.pop(key["items"][0]["item_id"])
    with pytest.raises(ValueError, match="not labelled"):
        probe.score(key, human)


def test_a_cell_whose_replies_were_all_dropped_still_counts_as_run(tmp_path):
    kept, gone = [], []
    for r in records():
        (gone if r.id.endswith("llama31_8b-distractors_only") else kept).append(r)
    run = label_run(tmp_path, kept)
    lines = [json.dumps({"id": r.id, "reason": "no_verdict"}) + "\n" for r in gone]
    (run / "dropped.jsonl").write_text("".join(lines), "utf-8")
    assert probe.build(run, CFG)


@pytest.mark.parametrize("n,passes", [(9, False), (10, True)])
def test_the_minimum_of_judged_hallucinated_answers(tmp_path, n, passes):
    key = key_of(tmp_path, n_hall=n)
    result = probe.score(key, checked(key))
    assert result["checks"].pop("judged_hallucinated") is passes
    assert all(result["checks"].values()) and result["passed"] is passes


@pytest.mark.parametrize("n,passes", [(30, True), (31, False)])
def test_the_unreadable_limit(tmp_path, n, passes):
    key = key_of(tmp_path) | {"judged": 150, "dropped": {"no_verdict": n, "unlocated": 0}}
    result = probe.score(key, checked(key))
    assert result["checks"].pop("unreadable") is passes
    assert all(result["checks"].values()) and result["passed"] is passes


def test_the_pass_mark_is_applied_before_rounding(tmp_path):
    key = key_of(tmp_path) | {"judged": 100_000, "dropped": {"no_verdict": 20_001, "unlocated": 0}}
    result = probe.score(key, checked(key))
    assert result["unreadable_fraction"] == 0.2 and not result["checks"]["unreadable"]


def test_a_key_from_another_sample_is_refused(tmp_path):
    files = probe.build(label_run(tmp_path, records()), CFG)
    (tmp_path / "items.jsonl").write_text(files["t62-probe-hi.jsonl"], "utf-8")
    _, items = core.load_items(tmp_path / "items.jsonl")
    probe.check_key(files["t62-probe-hi-key.json"], items)
    other = probe.build(label_run(tmp_path, records(), run_id="r2"), CFG)
    with pytest.raises(ValueError, match="different samples"):
        probe.check_key(other["t62-probe-hi-key.json"], items)


@pytest.mark.parametrize("change", ["fewer", "other_question", "twice"])
def test_a_run_of_another_design_is_refused(tmp_path, change):
    rows = records()
    if change == "fewer":
        rows = rows[:-6]
    elif change == "other_question":
        rows[0] = record("hi-q999", "m0_hf", "gold_distractors", "hallucinated")
    else:
        rows.append(rows[0])
    with pytest.raises(ValueError, match="same 25 questions"):
        probe.build(label_run(tmp_path, rows), CFG)


def test_the_cli_records_which_human_labels_it_scored(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "OUT_DIR", tmp_path / "private")
    monkeypatch.setattr(probe, "OUT", tmp_path / "out.json")
    run = tmp_path / "run"
    run.mkdir()
    assert probe.main(["sample", "--labelled", str(label_run(run, records()))]) == 0
    items, _ = core.load_items(tmp_path / "private" / "t62-probe-hi.jsonl")
    saves = tmp_path / "private" / "t62-probe-hi.a1.jsonl"
    store = core.Store(saves)
    for n, item in enumerate(items):
        store.save(core.make_annotation(item, "a1", "faithful", [], flagged=n == 0, note="why"))
    # the flagged item is decided and saved again without its flag: still counted
    store.save(core.make_annotation(items[0], "a1", "faithful", [], note="decided with a2"))
    assert probe.main(["score", "--saves", str(saves)]) == 0
    text = (tmp_path / "out.json").read_text("utf-8")
    result = json.loads(text)
    assert not result["passed"] and result["precision_hallucinated"] == 0.0
    human = result["human_labels"]
    assert human["annotators"] == ["a1"] and human["flagged_items"] == 1
    assert human["sample_id"] == items[0].sample_id
    assert ANSWER not in text

    # an item flagged without a label stops the rescore, and the old verdict goes
    store.save(core.make_annotation(items[1], "a1", None, [], flagged=True, note="unsure"))
    with pytest.raises(ValueError, match="only flagged"):
        probe.main(["score", "--saves", str(saves)])
    assert not (tmp_path / "out.json").exists()
