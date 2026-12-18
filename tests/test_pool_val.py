"""T64: the per-language val runs are combined from their own records, and only when they are
comparable (D-065)."""

import importlib.util
import json
from pathlib import Path

import pytest

from indichallu.data.schema import Record, write_jsonl
from indichallu.eval.fairness import by_language
from indichallu.eval.offtopic import flagged

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pv = load("pool_val")
mt = load("make_tables")

ANSWER = "सन 1947"


def record(lang, i, hallucinated, predicted, entail):
    """One answer of one claim; a hallucinated one has its year as the gold span."""
    claim = {
        "text": ANSWER,
        "start": 0,
        "end": len(ANSWER),
        "verdict": "UNSUPPORTED" if predicted else "SUPPORTED",
        "best_passage_id": f"{lang}-p{i}",
        "scores": {"entail": entail, "neutral": round(1 - entail, 6), "contradict": 0.0},
    }
    spans = [{"start": 3, "end": 7, "type": "NUMERICAL"}] if hallucinated else []
    return Record.model_validate(
        {
            "id": f"{lang}-{i}",
            "lang": lang,
            "split": "val",
            "source": "injected",
            "question": "कब?",
            "retrieved": [
                {
                    "passage_id": f"{lang}-p{i}",
                    "text": ANSWER,
                    "score": 0.5,
                    "rank": 1,
                    "is_gold": True,
                }
            ],
            "answer": ANSWER,
            "claims": [claim],
            "labels": {
                "response": "hallucinated" if hallucinated else "faithful",
                "spans": spans,
            },
            "refusal": False,
        }
    )


# (hallucinated, predicted, entail): hi has F1 1.0 on 2 records, bn 0.5 on 4
DATA = {
    "hi": [(True, True, 0.1), (False, False, 0.9)],
    "bn": [(True, True, 0.2), (True, False, 0.8), (False, True, 0.3), (False, False, 0.7)],
}


def make_run(tmp_path, lang, rows, systems=("ours",), zero_shot=(), offtopic=False):
    records = [record(lang, i, *row) for i, row in enumerate(rows)]
    run_id = f"run-{lang}"
    folder = tmp_path / "runs" / run_id
    folder.mkdir(parents=True)
    detection = {}
    for name in systems:
        write_jsonl(records, folder / f"{name}.val.cv.jsonl")
        detection[name] = {
            "cross_validated": {"k": 5, "folds": [], **pv.metrics(records)},
            "refusals": None,
        }
    for name in zero_shot:
        write_jsonl(records, folder / f"{name}.val.zero_shot.jsonl")
        detection[name] = {"zero_shot": {"threshold": 0.5, **pv.untyped(pv.metrics(records))}}
    n, pos = len(rows), sum(r[0] for r in rows)
    reference = {"n": n, "positives": pos, "f1": 2 * pos / (n + pos)}
    summary = {
        "pilot": "typed",
        "run_id": run_id,
        "git_commit": "abcdef1234",
        "dirty": False,
        "protocol": {"name": "m1"},
        "embedder": {"name": "bge-m3", "model_id": "e", "revision": "r"},
        "nli": {"model_id": "nli", "revision": "r", "device": "cuda"},
        "typed": {"scope": "all", "verifiers": ["numeric", "temporal"]},
        "dataset": {"repo": "d", "revision": "r", "lang": lang},
        "pilot_records": n,
        "flag_everything": {"per_language": {lang: reference}, "pooled": reference},
        "detection_val": detection,
    }
    if offtopic:
        write_jsonl(records, folder / "ours.offtopic.cv.jsonl")
        summary["offtopic"] = {
            "systems": {"ours": {"cross_validated": by_language(records, flagged)}}
        }
    config = {"seed": 13, "context_passages": 3, "detection": "m1", "folds": 5, "k": 10}
    (folder / "config.yaml").write_text(json.dumps(config), encoding="utf-8")  # JSON is YAML
    models = {"nli": {"id": "nli"}, **{n.split("_")[0]: {"id": n} for n in zero_shot}}
    configs = {"detection": {"typed": {"scope": "all"}}}
    configs |= {n.split("_")[0]: {"max_length": 4096} for n in zero_shot}
    meta = {
        "run_id": run_id,
        "status": "completed",
        "models": models,
        "detection_configs": configs,
    }
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    write_summary(tmp_path, lang, summary)
    return summary


def write_summary(tmp_path, lang, summary):
    """As run_val_eval does: the same document in the run folder and in results/m1."""
    for path in (tmp_path / f"val_{lang}.json", tmp_path / "runs" / f"run-{lang}" / "summary.json"):
        path.write_text(json.dumps(summary), encoding="utf-8")


def edit_json(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def pool(tmp_path):
    return pv.pool(tmp_path, tmp_path / "runs")


def test_pooled_macro_and_worst_come_from_the_records(tmp_path):
    for lang, rows in DATA.items():
        make_run(tmp_path, lang, rows)
    out = pool(tmp_path)
    response = out["detection_val"]["ours"]["cross_validated"]["response"]
    assert out["languages"] == ["hi", "bn"]
    assert response["per_language"]["hi"]["f1"] == 1.0
    assert response["per_language"]["bn"]["f1"] == 0.5
    assert response["macro"]["f1"] == 0.75
    assert response["worst"]["f1"] == {"lang": "bn", "value": 0.5}
    # pooled over the 6 records: 2 hits, 1 false alarm, 1 miss; not the macro average
    assert response["pooled"]["f1"] == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))
    assert response["pooled"]["n"] == 6
    assert out["flag_everything"]["pooled"] == {"n": 6, "positives": 3, "f1": pytest.approx(2 / 3)}


def test_one_language_is_not_pooled(tmp_path):
    make_run(tmp_path, "hi", DATA["hi"])
    with pytest.raises(ValueError, match="at least two languages"):
        pool(tmp_path)


def test_entity_and_other_files_are_not_languages(tmp_path):
    for lang, rows in DATA.items():
        make_run(tmp_path, lang, rows)
    (tmp_path / "val_hi_entity.json").write_text("{}", encoding="utf-8")
    (tmp_path / "val_pooled.json").write_text("{}", encoding="utf-8")
    assert pool(tmp_path)["languages"] == ["hi", "bn"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("protocol", {"name": "m0"}),
        ("pilot", "entity"),
        ("dataset", {"repo": "d", "revision": "other", "lang": "bn"}),
    ],
)
def test_a_different_setup_stops_the_script(tmp_path, field, value):
    make_run(tmp_path, "hi", DATA["hi"])
    summary = make_run(tmp_path, "bn", DATA["bn"])
    write_summary(tmp_path, "bn", {**summary, field: value})
    with pytest.raises(ValueError, match=f"{field} differs between hi and bn"):
        pool(tmp_path)


@pytest.mark.parametrize(("field", "value"), [("context_passages", 5), ("seed", 14), ("folds", 3)])
def test_a_different_run_config_stops_the_script(tmp_path, field, value):
    for lang, rows in DATA.items():
        make_run(tmp_path, lang, rows)
    config = tmp_path / "runs" / "run-bn" / "config.yaml"
    edit_json(config, lambda c: c.update(k=20))  # retrieval depth: not pooled, may differ
    assert pool(tmp_path)["setup"]["context_passages"] == 3
    edit_json(config, lambda c: c.update({field: value}))
    with pytest.raises(ValueError, match=f"{field} differs between hi and bn"):
        pool(tmp_path)


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("models", lambda m: m["models"]["nli"].update(revision="other")),
        ("models", lambda m: m["models"].update(ner={"id": "ner"})),
        # same config name, other content: the commits may differ, the settings may not
        ("detection", lambda m: m["detection_configs"]["detection"].update(typed=None)),
    ],
)
def test_other_models_or_config_content_stop_the_script(tmp_path, field, change):
    for lang, rows in DATA.items():
        make_run(tmp_path, lang, rows)
    edit_json(tmp_path / "runs" / "run-bn" / "meta.json", change)
    with pytest.raises(ValueError, match=f"{field} differs between hi and bn"):
        pool(tmp_path)


def test_a_run_without_its_configs_is_refused(tmp_path):
    for lang, rows in DATA.items():
        make_run(tmp_path, lang, rows)
    meta = tmp_path / "runs" / "run-bn" / "meta.json"
    edit_json(meta, lambda m: m.pop("detection_configs"))
    with pytest.raises(ValueError, match="older than D-065"):
        pool(tmp_path)
    meta.unlink()
    with pytest.raises(ValueError, match="missing .*meta.json"):
        pool(tmp_path)


def test_a_baseline_with_another_threshold_or_model_is_not_pooled(tmp_path):
    summaries = {
        lang: make_run(tmp_path, lang, rows, zero_shot=("b2_lettucedetect",))
        for lang, rows in DATA.items()
    }
    out = pool(tmp_path)["detection_val"]["b2_lettucedetect"]
    assert out["settings"]["threshold"] == 0.5
    assert out["settings"]["models"] == {"b2": {"id": "b2_lettucedetect"}}

    edit_json(
        tmp_path / "runs" / "run-bn" / "meta.json",
        lambda m: m["models"]["b2"].update(revision="other"),
    )
    with pytest.raises(ValueError, match="b2_lettucedetect models differs"):
        pool(tmp_path)

    changed = summaries["bn"]
    changed["detection_val"]["b2_lettucedetect"]["zero_shot"]["threshold"] = 0.7
    write_summary(tmp_path, "bn", changed)
    edit_json(
        tmp_path / "runs" / "run-bn" / "meta.json",
        lambda m: m["models"]["b2"].pop("revision"),
    )
    with pytest.raises(ValueError, match="b2_lettucedetect threshold differs"):
        pool(tmp_path)


def test_only_m1_runs_are_pooled(tmp_path):
    for lang, rows in DATA.items():
        write_summary(
            tmp_path, lang, {**make_run(tmp_path, lang, rows), "protocol": {"name": "m0"}}
        )
    with pytest.raises(ValueError, match="only typed-pilot runs under protocol m1"):
        pool(tmp_path)


def test_the_run_folder_must_be_the_run_of_the_summary(tmp_path):
    for lang, rows in DATA.items():
        make_run(tmp_path, lang, rows)
    edit_json(tmp_path / "val_bn.json", lambda s: s.update(git_commit="1234567"))
    with pytest.raises(ValueError, match="val_bn.json is not the summary of the run"):
        pool(tmp_path)


def test_the_readme_block_must_follow_the_current_runs(tmp_path):
    for lang, rows in DATA.items():
        make_run(tmp_path, lang, rows)
    out = pool(tmp_path)
    assert mt.pooled_is_current(out, tmp_path)
    (tmp_path / "val_hi_entity.json").write_text("{}", encoding="utf-8")  # not a language
    assert mt.pooled_is_current(out, tmp_path)
    edit_json(tmp_path / "val_bn.json", lambda s: s.update(pilot_records=5))  # same run id
    assert not mt.pooled_is_current(out, tmp_path)


def test_a_removed_pooled_file_empties_the_block(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    committed = (ROOT / "README.md").read_text(encoding="utf-8")
    readme.write_text(
        mt.replace_block(committed, "old\n", mt.M1_POOLED_BEGIN, mt.M1_POOLED_END), "utf-8"
    )
    monkeypatch.setattr(mt, "README", readme)
    monkeypatch.setattr(mt, "M1_POOLED", tmp_path / "val_pooled.json")
    assert mt.main(["--check"]) == 1


def test_the_nli_device_may_differ_but_uncommitted_code_may_not(tmp_path):
    make_run(tmp_path, "hi", DATA["hi"])
    summary = make_run(tmp_path, "bn", DATA["bn"])
    cpu = {**summary, "nli": {**summary["nli"], "device": "cpu"}}
    write_summary(tmp_path, "bn", cpu)
    assert pool(tmp_path)["languages"] == ["hi", "bn"]
    write_summary(tmp_path, "bn", {**summary, "dirty": True})
    with pytest.raises(ValueError, match="uncommitted"):
        pool(tmp_path)


def test_records_that_do_not_give_the_summary_are_refused(tmp_path):
    for lang, rows in DATA.items():
        make_run(tmp_path, lang, rows)
    path = tmp_path / "runs" / "run-bn" / "ours.val.cv.jsonl"
    path.write_text(path.read_text("utf-8").replace("UNSUPPORTED", "SUPPORTED", 1), "utf-8")
    with pytest.raises(ValueError, match="does not give the numbers of val_bn.json"):
        pool(tmp_path)
    path.unlink()
    with pytest.raises(ValueError, match="missing"):
        pool(tmp_path)


def test_a_system_of_some_languages_says_so(tmp_path):
    make_run(tmp_path, "hi", DATA["hi"], zero_shot=("b2_lettucedetect",), offtopic=True)
    make_run(tmp_path, "bn", DATA["bn"])
    out = pool(tmp_path)
    b2 = out["detection_val"]["b2_lettucedetect"]
    assert b2["languages"] == ["hi"]
    assert set(b2["zero_shot"]["spans_by_type"]) == {"ALL"}  # untyped spans (D-035)
    assert out["offtopic"]["languages"] == ["hi"]
    assert out["offtopic"]["systems"]["ours"]["cross_validated"]["pooled"]["share"] == 0.5

    block = mt.render_languages(out)
    assert "| B2 LettuceDetect v2 mmBERT (zero-shot) | 1 of 2 |" in block
    assert "cannot be compared with the others" in block
    assert "Off-topic evidence was run for: hi." in block


def test_the_readme_block_shows_pooled_macro_worst_and_every_language(tmp_path):
    for lang, rows in DATA.items():
        make_run(tmp_path, lang, rows)
    block = mt.render_languages(pool(tmp_path))
    assert "| Ours (claims → NLI) | 2 of 2 | 0.667 | 0.750 | 0.500 (bn) |" in block
    assert "| Response F1 by language (val) | `hi` | `bn` |" in block
    assert "| Ours (claims → NLI) | 1.000 | 0.500 |" in block
    assert "provisional, not yet enabled (T51): bn" in block
    assert "cannot be compared" not in block and "Off-topic" not in block


def test_main_writes_then_checks(tmp_path, capsys):
    for lang, rows in DATA.items():
        make_run(tmp_path, lang, rows)
    args = ["--summaries", str(tmp_path), "--runs", str(tmp_path / "runs")]
    assert pv.main([*args, "--check"]) == 1
    assert pv.main(args) == 0
    assert pv.main([*args, "--check"]) == 0
    (tmp_path / "val_bn.json").unlink()
    assert pv.main(args) == 2
    assert "at least two languages" in capsys.readouterr().err


def test_readme_has_one_place_for_the_block():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    mt.replace_block(readme, "x\n", mt.M1_POOLED_BEGIN, mt.M1_POOLED_END)
