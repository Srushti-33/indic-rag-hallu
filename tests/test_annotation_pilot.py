"""T66 guideline pilot (D-066): the sampler (scripts/sample_pilot.py) and the comparison of two
annotators (annotate/compare.py, scripts/compare_annotations.py)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from indichallu.annotate import core
from indichallu.annotate.compare import comparison_markdown, differences
from indichallu.data.schema import Record, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look the module up
    spec.loader.exec_module(module)
    return module


load("sample_gold")
sp = load("sample_pilot")
ca = load("compare_annotations")

GENERATORS = ["llama31_8b", "m0_hf", "qwen25_7b"]
REFUSAL = "दिए गए अनुच्छेदों में इस प्रश्न का उत्तर नहीं है।"
ANSWER = "यह योजना 2019 में राजस्थान में शुरू हुई।"
CFG = {
    "seed": 66,
    "langs": ["hi"],
    "generators": GENERATORS,
    "items": {"refusal": 3, "answer_unavailable": 4, "answer_available": 4},
}


def rec(i, answer=ANSWER, gold=True, answerable=True, split="val", generator="g"):
    return Record.model_validate(
        {
            "id": f"hi-q{i:06d}",
            "lang": "hi",
            "split": split,
            "source": "natural",
            "question": f"प्रश्न {i}?",
            "retrieved": [
                {
                    "passage_id": f"hi-p{i}",
                    "text": "अनुच्छेद",
                    "score": 0.5,
                    "rank": 1,
                    "is_gold": gold,
                }
            ],
            "generator": {
                "model": generator,
                "revision": "r",
                "decoding": {"temperature": 0.0, "max_new_tokens": 8},
            },
            "answer": answer,
            "answerable": answerable,
        }
    )


def make_runs(root, n=24, split="val"):
    """Per generator: a third refusals, a third without the gold passage, a third with it."""
    runs = []
    for g in GENERATORS:
        d = root / g
        d.mkdir(parents=True)
        git = {"commit": "abc", "dirty": False}
        meta = {"run_id": f"run-{g}", "status": "completed", "git": git}
        (d / "meta.json").write_text(json.dumps(meta), "utf-8")
        conf = {"generator": g, "lang": "hi", "split": split, "condition": "natural"}
        (d / "config.yaml").write_text(yaml.safe_dump(conf), "utf-8")
        write_jsonl(
            [
                rec(i, REFUSAL if i % 3 == 0 else ANSWER, i % 3 == 2, split=split, generator=g)
                for i in range(n)
            ],
            d / "records.jsonl",
        )
        runs.append(d)
    return runs


# --- the sampler -------------------------------------------------------------------------


def test_the_committed_pilot_is_20_items_in_the_gold_languages():
    cfg = sp.load_config()
    gold = yaml.safe_load((ROOT / "configs" / "annotation" / "gold.yaml").read_text("utf-8"))
    assert sum(cfg["items"].values()) == 20
    assert (cfg["langs"], cfg["generators"]) == (gold["langs"], gold["generators"])


def test_kinds():
    assert sp.kind(rec(1, REFUSAL)) == "refusal"
    assert sp.kind(rec(1)) == "answer_available"
    assert sp.kind(rec(1, gold=False)) == "answer_unavailable"
    assert sp.kind(rec(1, answerable=False)) == "answer_unavailable"
    assert sp.kind(rec(1, f"{ANSWER} {REFUSAL}")) == "answer_available"  # partial refusal
    assert sp.kind(rec(1, "")) is None


def test_the_pilot_has_the_fixed_mix_one_question_once_and_is_blind(tmp_path):
    runs = make_runs(tmp_path)
    files = sp.build("hi", runs, CFG)
    assert files == sp.build("hi", runs[::-1], CFG)  # the order of --runs does not matter
    key = json.loads(files["pilot-hi-key.json"])
    assert key["kinds"] == CFG["items"]
    assert sorted(key["generators"].values()) == [3, 4, 4]  # they take turns
    questions = [r["question_id"] for r in key["items"]]
    assert len(set(questions)) == len(questions) == 11

    path = tmp_path / "pilot-hi.jsonl"
    path.write_text(files["pilot-hi.jsonl"], encoding="utf-8")
    items, records = core.load_items(path)  # the tool accepts the file
    assert [it.id for it in items] == [f"hi-pilot{i:02d}" for i in range(1, 12)]
    for r in records.values():
        assert r.generator.model == "blind" and r.answerable is None
        assert not any(p.is_gold for p in r.retrieved)


def test_no_detector_output_reaches_an_annotators_file():
    claim = {"text": ANSWER, "start": 0, "end": len(ANSWER), "verdict": "UNSUPPORTED"}
    full = Record.model_validate(
        {
            **rec(1).model_dump(mode="json"),
            "claims": [claim],
            "labels": {"response": "faithful", "spans": []},
            "refusal": False,
            "response_score": 0.9,
        }
    )
    blind = sp.blind_copy(full)
    assert (blind.claims, blind.labels, blind.refusal, blind.response_score) == (
        [],
        None,
        None,
        None,
    )


def test_test_answers_and_too_small_pools_are_refused(tmp_path):
    with pytest.raises(ValueError, match="this sample is val answers"):
        sp.build("hi", make_runs(tmp_path / "test", split="test"), CFG)
    with pytest.raises(ValueError, match="not enough 'refusal'"):
        sp.build("hi", make_runs(tmp_path / "small", n=6), CFG)


# --- the comparison ----------------------------------------------------------------------


def span(text, type_=None, relation="baseless", answer=ANSWER):
    start = answer.index(text)
    return {"start": start, "end": start + len(text), "type": type_, "relation": relation}


def labelled(spans, response="hallucinated"):
    return rec(1).model_copy(
        update={
            "labels": Record.model_validate(
                {
                    **rec(1).model_dump(mode="json"),
                    "labels": {"response": response, "spans": spans},
                }
            ).labels
        }
    )


@pytest.mark.parametrize(
    ("a", "b", "kinds"),
    [
        ([span("2019", "TEMPORAL")], [span("2019", "TEMPORAL")], []),
        ([span("2019", "TEMPORAL")], [span("2019", "NUMERICAL")], ["type"]),
        ([span("2019", "TEMPORAL")], [span("2019", "TEMPORAL", "conflict")], ["relation"]),
        ([span("2019", "TEMPORAL")], [span("2019 में", "TEMPORAL")], ["extent"]),
        ([span("2019", "TEMPORAL")], [span("राजस्थान", "LOCATION")], ["only one", "only one"]),
        ([span("2019", "TEMPORAL")], [span("2019 में")], ["extent", "type"]),
    ],
)
def test_every_kind_of_difference_is_named(a, b, kinds):
    assert [k for k, _ in differences(labelled(a), labelled(b))] == kinds


def test_a_different_response_label_is_a_difference():
    diff = differences(labelled([], "faithful"), labelled([span("2019", "TEMPORAL")]))
    assert diff[0] == ("label", "A says faithful, B says hallucinated")
    assert diff[1][0] == "only one" and "only B marks `2019`" in diff[1][1]


def annotate(items, choices, name):
    """``choices``: per item (response, spans[, flagged, note]), or None for an unsaved item."""
    return {
        it.id: core.make_annotation(it, name, *choice, guidelines="0.2")
        for it, choice in zip(items, choices, strict=True)
        if choice is not None
    }


def four_items(tmp_path):
    path = tmp_path / "pilot-hi.jsonl"
    write_jsonl([rec(i) for i in range(4)], path)
    items, records = core.load_items(path)
    bad = [span("2019", "TEMPORAL")]
    a = annotate(
        items,
        [
            ("faithful", []),
            ("hallucinated", bad),
            ("faithful", [], True, "`odd`"),
            ("faithful", []),
        ],
        "a1",
    )
    b = annotate(items, [("faithful", []), ("faithful", []), ("faithful", []), None], "a2")
    return path, records, a, b


def test_the_sheet_holds_what_to_discuss_and_nothing_else(tmp_path):
    _, records, a, b = four_items(tmp_path)
    sides = tuple({r.id: r for r in core.labelled_records(records, s)} for s in (a, b))
    text, counts = comparison_markdown(records, sides, (a, b), ("a1", "a2"))
    ids = list(records)
    assert f"## {ids[0]}" not in text  # same labels
    assert f"## {ids[1]}" in text and "only A marks `2019`" in text
    assert f"## {ids[2]}" in text and "note: `'odd'`" in text  # same labels, but flagged
    assert f"## {ids[3]}" not in text and f"Not saved by both yet:** {ids[3]}" in text
    assert counts == {
        "items": 4,
        "labelled_by_both": 3,
        "same_labels": 2,
        "to_discuss": 2,
        "items_with": {"flagged": 1, "label": 1, "note": 1, "only one": 1},
        "not_saved_by_both": [ids[3]],
    }
    assert text.count("**Cause**") == 2


def test_a_note_is_discussed_even_if_the_labels_agree(tmp_path):
    """Guidelines §10 step 2: an unclear rule goes into the note (Claude review, #136)."""
    path = tmp_path / "pilot-hi.jsonl"
    write_jsonl([rec(0)], path)
    items, records = core.load_items(path)
    a = annotate(items, [("faithful", [])], "a1")
    b = annotate(items, [("faithful", [], False, "is a paraphrase enough?")], "a2")
    sides = tuple({r.id: r for r in core.labelled_records(records, s)} for s in (a, b))
    text, counts = comparison_markdown(records, sides, (a, b), ("a1", "a2"))
    assert "note: `is a paraphrase enough?`" in text
    assert (counts["same_labels"], counts["to_discuss"]) == (1, 1)
    assert counts["items_with"] == {"note": 1}


def test_one_long_span_against_two_short_ones():
    diff = differences(
        labelled([span("2019 में राजस्थान", "TEMPORAL")]),
        labelled([span("2019", "TEMPORAL"), span("राजस्थान", "LOCATION")]),
    )
    assert [k for k, _ in diff] == ["extent", "extent", "type"]


def write_saves(tmp_path, name, saves):
    store = core.Store(tmp_path / f"pilot-hi.{name}.jsonl")
    for ann in saves.values():
        store.save(ann)
    return str(store.path)


def test_the_script_writes_once_and_stays_private(tmp_path, monkeypatch, capsys):
    path, _, a, b = four_items(tmp_path)
    saves = [write_saves(tmp_path, "a1", a), write_saves(tmp_path, "a2", b)]
    args = ["--items", str(path), "--saves", *saves]
    with pytest.raises(SystemExit):  # outside data/annotations
        ca.main(args)
    assert not (tmp_path / "pilot-hi.compare.md").exists()

    monkeypatch.setattr(ca, "PRIVATE", tmp_path)
    with pytest.raises(SystemExit):
        ca.main(["--items", str(path), "--saves", saves[0], saves[0]])
    assert "both files are by annotator 'a1'" in capsys.readouterr().err

    assert ca.main(args) == 0
    report = json.loads((tmp_path / "pilot-hi.compare.json").read_text("utf-8"))
    assert report["annotators"] == {"A": "a1", "B": "a2"}
    assert report["agreement"]["pooled"]["items_both"] == 3
    with pytest.raises(SystemExit):  # the filled-in sheet is never replaced
        ca.main(args)


def test_the_sheet_goes_next_to_the_real_file_not_a_link_to_it(tmp_path, monkeypatch):
    private, outside = tmp_path / "private", tmp_path / "outside"
    private.mkdir()
    outside.mkdir()
    path, _, a, b = four_items(private)
    saves = [write_saves(private, "a1", a), write_saves(private, "a2", b)]
    link = outside / path.name
    link.symlink_to(path)
    monkeypatch.setattr(ca, "PRIVATE", private)
    assert ca.main(["--items", str(link), "--saves", *saves]) == 0
    assert [p.name for p in outside.iterdir()] == [path.name]
    assert (private / "pilot-hi.compare.md").exists()


def test_the_pilot_script_writes_to_the_private_folder_only(tmp_path, monkeypatch):
    runs = [str(d) for d in make_runs(tmp_path / "runs", n=60)]
    monkeypatch.setattr(sp, "OUT_DIR", tmp_path / "annotations")
    assert sp.main(["--lang", "hi", "--runs", *runs]) == 0
    names = {p.name for p in (tmp_path / "annotations").iterdir()}
    assert names == {"pilot-hi.jsonl", "pilot-hi-key.json"}
    with pytest.raises(SystemExit):
        sp.main(["--lang", "hi", "--runs", *runs, "--out", str(tmp_path)])
