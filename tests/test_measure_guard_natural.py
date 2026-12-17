"""scripts/measure_guard_natural.py: the guard on natural T56 val answers (D-061)."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from indichallu.data.schema import Split
from indichallu.detection.overlap import IdfTable
from indichallu.eval.offtopic import GRID

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "measure_guard_natural", ROOT / "scripts" / "measure_guard_natural.py"
)
guard = importlib.util.module_from_spec(_spec)
sys.modules["measure_guard_natural"] = guard
_spec.loader.exec_module(guard)

PASSAGE = "किसान सहायता योजना की शुरुआत 2019 में राजस्थान सरकार ने की थी।"
IDF = IdfTable.from_texts([PASSAGE, "गंगा नदी उत्तर भारत में बहती है।", "वाराणसी एक प्राचीन शहर है।"])


def record(answer, split="val", rid="hi-q1"):
    from indichallu.data.schema import Record

    return Record.model_validate(
        {
            "id": rid,
            "lang": "hi",
            "split": split,
            "source": "natural",
            "question": "q",
            "retrieved": [
                {"passage_id": "p1", "text": PASSAGE, "score": 0.9, "rank": 1, "is_gold": True}
            ],
            "generator": {
                "model": "m",
                "revision": "r",
                "decoding": {"temperature": 0.0, "max_new_tokens": 8},
            },
            "answer": answer,
        }
    )


def test_claim_overlap_separates_backed_and_unbacked_claims():
    backed = guard.claim_overlaps(record("योजना की शुरुआत राजस्थान सरकार ने की थी।"), IDF)
    unbacked = guard.claim_overlaps(record("फेसबुक के सीईओ सुंदर पिचाई हैं।"), IDF)
    assert min(o for _, o in backed) > 0.5
    assert min(o for _, o in unbacked) < 0.5


def test_refusal_only_answer_is_not_scored():
    assert guard.claim_overlaps(record("दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है।"), IDF) is None


def test_flagged_share_and_empty_input():
    assert guard.flagged_share([0.9, 0.4, 0.2, 0.7], 0.5) == 0.5
    assert guard.flagged_share([], 0.5) is None


def test_table_and_choose_follow_d038_rule():
    off = [0.1, 0.2, 0.3, 0.4, 0.9]  # off-topic answers: lowest claim overlap
    proxy = [1.0, 0.95, 0.9, 0.8, 0.35]  # proxy-faithful answers
    rows = guard.table(proxy + [0.2], proxy, off)
    assert [r["overlap"] for r in rows] == list(GRID)
    at = {r["overlap"]: r for r in rows}
    assert at[0.5]["offtopic_flagged"] == 0.8
    assert at[0.5]["proxy_faithful_flagged"] == 0.2
    assert at[0.5]["balanced_accuracy"] == pytest.approx(0.8)
    best = max(r["balanced_accuracy"] for r in rows)
    # ties go to the lowest threshold: the guard that is least aggressive
    assert guard.choose(rows) == min(r["overlap"] for r in rows if r["balanced_accuracy"] == best)
    assert guard.choose(guard.table([], [], [])) is None


def test_exactly_tied_scores_pick_the_lowest_threshold():
    # every threshold scores exactly 2/3; floats computed the long way differ in the last bit
    rows = guard.table([], [0.9, 1.0, 1.0], [0.025, 0.9, 1.0])
    assert {r["balanced_accuracy_exact"] for r in rows} == {"2/3"}
    assert guard.choose(rows) == 0.05


def test_by_category_counts_and_shares():
    acc = {
        "aie_true": [1.0, 0.4],
        "aie_false": [0.2],
        "aie_unknown": [],
    }
    out = guard.by_category(acc)
    assert out["true"]["answers"] == 2
    assert out["true"]["flagged"]["0.5"] == 0.5
    assert out["false"]["flagged"]["0.5"] == 1.0
    assert out["unknown"]["flagged"]["0.5"] is None


def _write_run(tmp_path, name, status, split):
    run = tmp_path / f"20261217-000000-{name}-abcd1234"
    run.mkdir()
    (run / "meta.json").write_text(json.dumps({"name": name, "status": status}), encoding="utf-8")
    (run / "conditions.jsonl").write_text(
        json.dumps({"id": "hi-q1", "answer_in_evidence": True}) + "\n", encoding="utf-8"
    )
    (run / "records.jsonl").write_text(
        record("योजना की शुरुआत राजस्थान सरकार ने की थी।", split=split).model_dump_json() + "\n",
        encoding="utf-8",
    )
    return run


def test_load_run_reads_a_completed_val_run(tmp_path):
    run = _write_run(tmp_path, "t56-qwen3-4b-hi-val", "completed", "val")
    lang, generator, records, conditions = guard.load_run(run)
    assert (lang, generator, len(records)) == ("hi", "qwen3-4b", 1)
    assert conditions["hi-q1"]["answer_in_evidence"] is True


def test_two_runs_of_the_same_generator_and_language_are_refused(tmp_path):
    _write_run(tmp_path, "t56-qwen3-4b-hi-val", "completed", "val")
    second = tmp_path / "20261217-010000-t56-qwen3-4b-hi-val-ffff0000"
    second.mkdir()
    for f in (tmp_path / "20261217-000000-t56-qwen3-4b-hi-val-abcd1234").iterdir():
        (second / f.name).write_bytes(f.read_bytes())
    with pytest.raises(ValueError, match="two completed val runs"):
        guard.measure(sorted(tmp_path.iterdir()), None)


def test_examples_keep_claims_below_the_raw_threshold(tmp_path, monkeypatch):
    # a claim at 0.499 is listed, with its score rounded only for display
    monkeypatch.setattr(
        guard, "claim_overlaps", lambda rec, idf: [("एक दावा", 0.499), ("दूसरा", 0.9)]
    )
    run = _write_run(tmp_path, "t56-qwen3-4b-hi-val", "completed", "val")
    monkeypatch.setattr(guard, "load_pinned_dataset", lambda: None)
    monkeypatch.setattr(guard, "verified_local_path", lambda *a: None)

    ds = SimpleNamespace(passages=[SimpleNamespace(passage_id="p1", text=PASSAGE)])
    monkeypatch.setattr(guard, "load_indicqa", lambda *a: ds)
    monkeypatch.setattr(
        guard, "split_dataset", lambda ds: SimpleNamespace(of_passage=lambda pid: Split.TRAIN)
    )
    out = tmp_path / "ex.jsonl"
    guard.measure([run], out)
    (example,) = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert example["claims"] == [[0.5, "एक दावा"]]


@pytest.mark.parametrize(
    ("name", "status", "split"),
    [
        ("t56-qwen3-4b-hi-val", "failed", "val"),  # not completed
        ("t56-qwen3-4b-hi-test", "completed", "test"),  # a test run is never read
        ("t56-pilot-qwen3-4b", "completed", "val"),  # the speed pilot, not a T56 val run
        ("t56-qwen3-4b-hi-val", "completed", "test"),  # a val run holding a test record
    ],
)
def test_load_run_refuses_what_it_must_not_read(tmp_path, name, status, split):
    run = _write_run(tmp_path, name, status, split)
    with pytest.raises(ValueError):
        guard.load_run(run)
