"""scripts/sample_gold.py: T56 test answers -> blind, stratified gold item files (D-058)."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from indichallu.annotate.core import load_items
from indichallu.data.schema import GeneratorInfo, Labels, Record, RetrievedPassage, write_jsonl
from indichallu.eval.final import gold_fingerprint

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gold", ROOT / "scripts" / "sample_gold.py")
gold = importlib.util.module_from_spec(spec)
sys.modules["gold"] = gold  # dataclasses look the module up while building Answer
spec.loader.exec_module(gold)

GENERATORS = ["llama31_8b", "m0_hf", "qwen25_7b"]
CFG = {
    "seed": 68,
    "langs": ["hi", "mr"],
    "generators": GENERATORS,
    "per_language": 30,
    "double_fraction": 0.2,
    "sets": 2,
}
N_QUESTIONS = 30  # gold passage shown for 20 of them (i % 3 != 0)


def fake_run(root: Path, generator: str, n: int = N_QUESTIONS, **cfg) -> Path:
    d = root / generator
    d.mkdir(parents=True)
    status = cfg.pop("status", "completed")
    dirty = cfg.pop("dirty", False)
    empty = cfg.pop("empty", set())
    ids = cfg.pop("ids", [f"hi-q{i:06d}" for i in range(n)])
    git = {"commit": "abc", "dirty": dirty}
    meta = {"run_id": f"run-{generator}", "status": status, "git": git}
    (d / "meta.json").write_text(json.dumps(meta), "utf-8")
    conf = {"generator": generator, "lang": "hi", "split": "test", "condition": "natural", **cfg}
    (d / "config.yaml").write_text(yaml.safe_dump(conf), "utf-8")
    info = GeneratorInfo(
        model=f"org/{generator}", revision="r1", decoding={"temperature": 0, "max_new_tokens": 8}
    )
    records = [
        Record(
            id=qid,
            lang="hi",
            split="test",
            source="natural",
            question=f"प्रश्न {i}?",
            retrieved=[
                RetrievedPassage(
                    passage_id=f"hi-p{i}", text="अनुच्छेद", score=0.5, rank=1, is_gold=i % 3 != 0
                )
            ],
            generator=info,
            answer="" if i in empty else f"{generator} का उत्तर {i}।",
            answerable=i % 5 != 0,
            condition="natural",
        )
        for i, qid in enumerate(ids)
    ]
    write_jsonl(records, d / "records.jsonl")
    return d


@pytest.fixture
def runs(tmp_path):
    return [fake_run(tmp_path, g) for g in GENERATORS]


def test_allocate_by_largest_remainder():
    assert gold.allocate(10, {"a": 20, "b": 10}) == {"a": 7, "b": 3}  # 6.67, 3.33
    assert gold.allocate(3, {"a": 1, "b": 1, "c": 1}) == {"a": 1, "b": 1, "c": 1}
    assert gold.allocate(1, {"a": 1, "b": 1}) == {"a": 1, "b": 0}  # tie: first key
    assert gold.allocate(0, {"a": 5}) == {"a": 0}
    with pytest.raises(ValueError, match="cannot draw"):
        gold.allocate(6, {"a": 5})


def test_sample_is_stratified_split_and_blind(runs, tmp_path):
    files = gold.build("hi", runs, CFG)
    key = json.loads(files["gold-hi-key.json"])
    # 10 per generator; gold shown for 2/3 of questions -> 6.67 -> 7 shown, 3 not
    for g in ("llama31_8b", "m0_hf", "qwen25_7b"):
        assert key["sample"][f"{g}/gold_shown"] == 7
        assert key["sample"][f"{g}/gold_not_shown"] == 3
    assert sum(key["double"].values()) == 6  # ceil(0.2 * 30)
    assert key["set_sizes"] == {"set1": 18, "set2": 18}  # 6 double + 12 single each
    assert key["population"]["m0_hf/gold_shown"] == 20

    gold.write(files, tmp_path / "out")
    items, records = load_items(tmp_path / "out" / "gold-hi.jsonl")  # the tool accepts them
    assert [it.id for it in items] == [f"hi-g{i:03d}" for i in range(1, 31)]
    assert {r.generator.model for r in records.values()} == {
        "org/llama31_8b",
        "org/m0_hf",
        "org/qwen25_7b",
    }
    for s in (1, 2):
        part, blind = load_items(tmp_path / "out" / f"gold-hi-set{s}.jsonl")
        assert len(part) == 18
        # blind in the file, not only in the tool (CodeRabbit, #113)
        for item_id, rec in blind.items():
            assert rec.generator.model == rec.generator.revision == "blind"
            assert rec.generator.decoding.max_new_tokens == 8
            assert not any(p.is_gold for p in rec.retrieved) and rec.answerable is None
            assert rec.answer == records[item_id].answer
            assert rec.question == records[item_id].question
    # every row maps back to the answer it was copied from
    rows = {r["item_id"]: r for r in key["items"]}
    for item_id, rec in records.items():
        row = rows[item_id]
        assert rec.answer == f"{row['generator']} का उत्तर {int(row['question_id'][4:])}।"
        assert rec.retrieved[0].is_gold == row["gold_shown"]
    # each annotator's single items have the same mix of strata, to one item
    for name in key["sample"]:
        g, shown = name.split("/")
        per_set = [
            sum(
                1
                for r in key["items"]
                if not r["double"]
                and s in r["sets"]
                and r["generator"] == g
                and r["gold_shown"] == (shown == "gold_shown")
            )
            for s in (1, 2)
        ]
        assert abs(per_set[0] - per_set[1]) <= 1, (name, per_set)
    # the order mixes generators: the first ten items are not all from one of them
    assert len({rows[f"hi-g{i:03d}"]["generator"] for i in range(1, 11)}) > 1


def test_same_runs_same_sample_and_no_silent_overwrite(runs, tmp_path):
    files = gold.build("hi", runs, CFG)
    assert files == gold.build("hi", runs, CFG)
    out = tmp_path / "out"
    assert gold.write(files, out) is True
    assert gold.write(files, out) is False  # unchanged
    assert gold.build("hi", runs[::-1], CFG) == files  # run order does not matter
    other = gold.build("hi", runs, {**CFG, "seed": 69})
    with pytest.raises(FileExistsError, match="different content"):
        gold.write(other, out)
    # moved aside, but the old sample's label files are still there: refused
    for name in files:
        (out / name).rename(out / f"old-{name}")
    (out / "gold-hi-set1.a1.jsonl").write_text("{}\n", "utf-8")
    with pytest.raises(FileExistsError, match="earlier sample"):
        gold.write(other, out)
    assert not list(out.glob("gold-hi*.tmp")) and not (out / "gold-hi.jsonl").exists()


def test_the_labelled_sample_has_the_fingerprint_in_the_key(runs):
    """D-078: the test run accepts the drawn answers with labels added, and nothing else."""
    files = gold.build("hi", runs, CFG)
    want = json.loads(files["gold-hi-key.json"])["items_sha256"]
    drawn = [Record.model_validate_json(x) for x in files["gold-hi.jsonl"].splitlines()]
    labels = Labels(response="faithful", spans=[])
    labelled = [r.model_copy(update={"labels": labels}) for r in reversed(drawn)]
    assert gold_fingerprint(labelled) == want
    assert gold_fingerprint(labelled[1:]) != want
    changed = labelled[0].model_copy(update={"answer": labelled[0].answer + " "})
    assert gold_fingerprint([changed, *labelled[1:]]) != want


def test_empty_answers_are_left_out(tmp_path):
    runs = [
        fake_run(tmp_path, GENERATORS[0], empty={1, 2}),
        fake_run(tmp_path, GENERATORS[1]),
        fake_run(tmp_path, GENERATORS[2]),
    ]
    key = json.loads(gold.build("hi", runs, CFG)["gold-hi-key.json"])
    assert key["excluded_empty_answers"] == 2
    sampled = {r["question_id"] for r in key["items"] if r["generator"] == GENERATORS[0]}
    assert not sampled & {"hi-q000001", "hi-q000002"}


def test_refuses_runs_that_are_not_one_languages_natural_test_answers(tmp_path):
    for n, (kwargs, msg) in enumerate(
        (
            ({"status": "failed"}, "not completed"),
            ({"split": "val"}, "this sample is test answers"),
            ({"condition": "gold_only"}, "gold set is natural"),
            ({"lang": "mr"}, "expected 'hi'"),
            ({"dirty": True}, "uncommitted changes"),
        )
    ):
        d = fake_run(tmp_path / f"r{n}", "g", **kwargs)
        with pytest.raises(ValueError, match=msg):
            gold.load_run(d, "hi")
    a, b, c = (fake_run(tmp_path / "x", g) for g in GENERATORS)
    with pytest.raises(ValueError, match="more than one run"):
        gold.build("hi", [a, b, fake_run(tmp_path / "y", GENERATORS[0])], CFG)
    with pytest.raises(ValueError, match="the gold set needs"):  # CodeRabbit, #113
        gold.build("hi", [a, b], CFG)
    with pytest.raises(ValueError, match="the gold set needs"):
        gold.build("hi", [a, b, c, fake_run(tmp_path / "z", "other")], CFG)
    d = fake_run(tmp_path / "w", GENERATORS[2], ids=[f"hi-x{i}" for i in range(N_QUESTIONS)])
    with pytest.raises(ValueError, match="different questions"):
        gold.build("hi", [a, b, d], CFG)
    with pytest.raises(ValueError, match="does not split equally"):
        gold.build("hi", [a, b, c], {**CFG, "per_language": 31})


def test_committed_config_is_the_maintainers_choice(tmp_path):
    """D-058: 300 per language, at least 20% double, hi and mr, two annotators."""
    cfg = gold.load_config()
    assert cfg["per_language"] == 300 and cfg["double_fraction"] == 0.2
    assert cfg["langs"] == ["hi", "mr"] and cfg["sets"] == 2
    assert sorted(cfg["generators"]) == GENERATORS
    bad = ROOT / "configs" / "annotation" / "gold.yaml"
    odd = tmp_path / "odd.yaml"
    odd.write_text(
        bad.read_text("utf-8").replace("per_language: 300", "per_language: 297"), "utf-8"
    )
    with pytest.raises(ValueError, match="split equally between"):  # 297 - 60 = 237 singles
        gold.load_config(odd)
    for g in cfg["generators"]:  # the T56 generation configs exist
        assert (ROOT / "configs" / "generation" / f"{g}.yaml").exists()
    decision = (ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    assert "## D-058" in decision and "300 answers per language" in decision


def test_sample_id_matches_key_and_is_shared(runs):
    files = gold.build("hi", runs, CFG)
    expected = hashlib.sha256(files["gold-hi-key.json"].encode("utf-8")).hexdigest()

    for name in (
        "gold-hi.jsonl",
        "gold-hi-set1.jsonl",
        "gold-hi-set2.jsonl",
    ):
        records = [json.loads(line) for line in files[name].splitlines()]
        assert records
        assert all(r["sample_id"] == expected for r in records)


def test_changed_passages_change_sample_id(runs):
    before = gold.build("hi", runs, CFG)

    path = runs[0] / "records.jsonl"
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    for rec in records:
        rec["retrieved"][0]["text"] += " Changed passage."

    write_jsonl(
        [Record.model_validate(rec) for rec in records],
        path,
    )

    after = gold.build("hi", runs, CFG)

    old = json.loads(before["gold-hi.jsonl"].splitlines()[0])
    new = json.loads(after["gold-hi.jsonl"].splitlines()[0])

    assert old["id"] == new["id"]
    assert old["answer"] == new["answer"]
    assert old["sample_id"] != new["sample_id"]
